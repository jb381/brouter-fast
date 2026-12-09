//! Three-level customizable overlay on a directed graph of micro-tile components.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{self, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use brouter_codec::AccessType;
use brouter_core::config::{RoutingConfig, RoutingRequest};
use brouter_core::nogo::NogoArea;
use brouter_mapaccess::MapAccessError;
use brouter_util::{RawCoord, lon_lat_to_meter_scales};
use memmap2::Mmap;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::index::metric::{guide_kin_arc_cost, guide_std_arc_cost};
use crate::index::scan::{SegmentInventory, TileJob};
use crate::index::{U16Slice, U32Slice};
use crate::profile::CompiledFastProfile;
use crate::rd5::{FastRd5Store, SubTileRead};
use crate::search::kernel_kin::FastKinematicParams;
use crate::search::kernel_std::calc_cos_angle_scaled;
use crate::tile::raw::decode_raw_tile;
use crate::types::{BiWayProps, RawLink, RawNode, RawTile};

const LEVELS: usize = 3;
const TILE_SIZE: i32 = 31_250;
const WORLD: i32 = 360_000_000;
const LAT_LIMIT: i32 = 180_000_000;
const INF: u32 = u32::MAX;
const MATRIX_BUDGET: usize = 8_000_000;
const MATRIX_CELL_LIMIT: usize = 360_000;
const FORMAT: &[u8; 4] = b"MLD3";
const MMAP_FORMAT: &[u8; 4] = b"MLD4";
const DISTANCE_SCALE: u64 = 1 << 20;

type Tile = (i32, i32);
type Heap = BinaryHeap<Reverse<(u64, u32)>>;
type LocalGraph = Vec<SmallVec<[(u32, u32); 4]>>;

/// Result of a guide query for one leg. The detailed routing kernel
/// evaluates the route inside the returned corridor.
#[derive(Debug, Clone)]
pub struct MldQueryResult {
    /// Shortest cost in the directed scalar guide graph.
    pub scalar_cost: u64,
    /// Undilated tiles along the #1 scalar path (plus 3x3 endpoint dilation).
    pub r0_corridor: FxHashSet<(i32, i32)>,
    /// Tight 3x3-dilated corridor around only the #1 primary scalar path (before slack expansion).
    pub primary_corridor: FxHashSet<(i32, i32)>,
    /// Traversed 1/32° tiles (primary path plus near-optimal slack alternatives) and neighbors.
    pub corridor_cells: FxHashSet<(i32, i32)>,
    /// Consistent Lipschitz-clamped road-network potentials at 1/32° tile grid corners `(gx, gy)`
    /// for bilinear Stage-2 A* ordering (empty when active nogos dirty any corridor cell).
    pub tile_potentials: FxHashMap<(i32, i32), i32>,
    /// Settled labels in the bidirectional overlay search.
    pub mld_pops: usize,
    /// Number of leaf cells affected by active nogos.
    pub dirty_cells: usize,
}

/// Per-profile graph partition and customized shortcut costs.
#[derive(Debug, Clone)]
pub struct MldIndex {
    pub num_levels: u8,
    pub num_leaves: u32,
    pub num_cut_arcs: u32,
    /// Number of retained entries across all sparse shortcut matrices.
    pub total_matrix_entries: u64,
    vertices: Vec<Vertex>,
    forward: Graph,
    backward: Graph,
    // Both endpoints of an arc can look up the same exceptional geometry.
    arc_bounds: FxHashMap<(u32, u32), Bounds>,
    cells: [Vec<Cell>; LEVELS],
    membership: Vec<[u32; LEVELS]>,
    tiles: FxHashMap<Tile, (u32, u32)>,
    cost_per_coord: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Bounds {
    lo: RawCoord,
    hi: RawCoord,
}

impl Bounds {
    fn point(p: RawCoord) -> Self {
        Self { lo: p, hi: p }
    }

    fn tile((x, y): Tile) -> Self {
        Self {
            lo: RawCoord::new(x * TILE_SIZE, y * TILE_SIZE),
            hi: RawCoord::new((x + 1) * TILE_SIZE, (y + 1) * TILE_SIZE),
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            lo: RawCoord::new(
                self.lo.ilon.min(other.lo.ilon),
                self.lo.ilat.min(other.lo.ilat),
            ),
            hi: RawCoord::new(
                self.hi.ilon.max(other.hi.ilon),
                self.hi.ilat.max(other.hi.ilat),
            ),
        }
    }

    fn intersects(self, other: Self) -> bool {
        self.lo.ilon <= other.hi.ilon
            && self.hi.ilon >= other.lo.ilon
            && self.lo.ilat <= other.hi.ilat
            && self.hi.ilat >= other.lo.ilat
    }

    fn nogo(nogo: &NogoArea) -> Option<Self> {
        if let Some(poly) = &nogo.polygon {
            let mut points = poly.points.iter().copied().map(Self::point);
            return Some(points.next()?.union_all(points));
        }
        let radius = nogo.radius;
        if radius <= 0.0 || radius.is_nan() {
            return None;
        }
        // Use the smallest CheapRuler scale over the latitude interval. The
        // routing kernel evaluates its segment distance at the mean latitude.
        let dy = (radius / 0.11).ceil() as i32;
        let y0 = nogo.center.ilat.saturating_sub(dy).max(0);
        let y1 = nogo.center.ilat.saturating_add(dy).min(LAT_LIMIT);
        let kx = lon_lat_to_meter_scales(y0)[0].min(lon_lat_to_meter_scales(y1)[0]);
        let dx = (radius / kx).ceil() as i32;
        Some(Self {
            lo: RawCoord::new(nogo.center.ilon.saturating_sub(dx).max(0), y0),
            hi: RawCoord::new(nogo.center.ilon.saturating_add(dx).min(WORLD), y1),
        })
    }

    fn union_all(self, rest: impl IntoIterator<Item = Self>) -> Self {
        rest.into_iter().fold(self, Self::union)
    }

    fn valid(self) -> bool {
        (0..=WORLD).contains(&self.lo.ilon)
            && (self.lo.ilon..=WORLD).contains(&self.hi.ilon)
            && (0..=LAT_LIMIT).contains(&self.lo.ilat)
            && (self.lo.ilat..=LAT_LIMIT).contains(&self.hi.ilat)
    }
}

fn tile_of(p: RawCoord) -> Tile {
    (
        p.ilon.rem_euclid(WORLD) / TILE_SIZE,
        p.ilat.clamp(0, LAT_LIMIT - 1) / TILE_SIZE,
    )
}

#[derive(Debug, Clone, Copy)]
struct Vertex {
    hub: RawCoord,
    bounds: Bounds,
}

impl Vertex {
    fn new(hub: RawCoord) -> Self {
        Self {
            hub,
            bounds: Bounds::tile(tile_of(hub)),
        }
    }
}

#[derive(Clone, Copy)]
struct BuildArc {
    from: u32,
    to: u32,
    cost: u32,
    bounds: Bounds,
}

#[derive(Debug, Clone, Default)]
struct Graph {
    offsets: U32Slice,
    targets: U32Slice,
    costs: U32Slice,
}

impl Graph {
    fn new(n: usize, sorted_arcs: impl IntoIterator<Item = (u32, u32, u32)>) -> Self {
        let mut offsets = vec![0u32; n + 1];
        let mut targets = Vec::new();
        let mut costs = Vec::new();
        for (u, v, w) in sorted_arcs {
            offsets[u as usize + 1] += 1;
            targets.push(v);
            costs.push(w);
        }
        for u in 0..n {
            offsets[u + 1] += offsets[u];
        }
        Self {
            offsets: U32Slice::from_vec(offsets),
            targets: U32Slice::from_vec(targets),
            costs: U32Slice::from_vec(costs),
        }
    }

    #[inline(always)]
    fn num_arcs(&self) -> usize {
        self.targets.len()
    }

    #[inline(always)]
    fn degree(&self, u: u32) -> usize {
        let u = u as usize;
        (self.offsets.get(u + 1) - self.offsets.get(u)) as usize
    }

    #[inline(always)]
    fn visit_neighbors(&self, u: u32, mut visit: impl FnMut(u32, u32)) {
        let u = u as usize;
        let lo = self.offsets.get(u) as usize;
        let hi = self.offsets.get(u + 1) as usize;
        for i in lo..hi {
            visit(self.targets.get(i), self.costs.get(i));
        }
    }

    fn has_arc(&self, a: u32, b: u32) -> bool {
        let u = a as usize;
        let mut lo = self.offsets.get(u) as usize;
        let mut hi = self.offsets.get(u + 1) as usize;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            match self.targets.get(mid).cmp(&b) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return true,
            }
        }
        false
    }

    fn edges(&self) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
        let n = self.offsets.len().saturating_sub(1);
        (0..n).flat_map(move |u| {
            let lo = self.offsets.get(u) as usize;
            let hi = self.offsets.get(u + 1) as usize;
            (lo..hi).map(move |i| (u as u32, self.targets.get(i), self.costs.get(i)))
        })
    }

    fn reverse(&self) -> Self {
        let mut offsets = vec![0u32; self.offsets.len()];
        for i in 0..self.targets.len() {
            offsets[self.targets.get(i) as usize + 1] += 1;
        }
        for u in 1..offsets.len() {
            offsets[u] += offsets[u - 1];
        }
        let mut cursors = offsets.clone();
        let mut targets = vec![0u32; self.targets.len()];
        let mut costs = vec![0u32; self.costs.len()];
        for (u, v, w) in self.edges() {
            let cursor = &mut cursors[v as usize];
            targets[*cursor as usize] = u;
            costs[*cursor as usize] = w;
            *cursor += 1;
        }
        Self {
            offsets: U32Slice::from_vec(offsets),
            targets: U32Slice::from_vec(targets),
            costs: U32Slice::from_vec(costs),
        }
    }

    fn write_mmap_parts(&self, meta: &mut Vec<u8>, blob: &mut Vec<u8>) -> io::Result<()> {
        let (off_pos, off_len) = self.offsets.append_le_bytes(blob);
        let (tgt_pos, tgt_len) = self.targets.append_le_bytes(blob);
        let (cst_pos, _) = self.costs.append_le_bytes(blob);
        put_u64(meta, off_pos as u64)?;
        put(meta, off_len as u32)?;
        put_u64(meta, tgt_pos as u64)?;
        put(meta, tgt_len as u32)?;
        put_u64(meta, cst_pos as u64)?;
        Ok(())
    }

    fn from_mmap(
        meta: &mut &[u8],
        mmap: &Arc<Mmap>,
        blob_offset: usize,
        blob_len: usize,
        expected_nodes: usize,
    ) -> io::Result<Self> {
        let off_pos = get_u64(meta)? as usize;
        let off_len = get(meta)? as usize;
        let tgt_pos = get_u64(meta)? as usize;
        let tgt_len = get(meta)? as usize;
        let cst_pos = get_u64(meta)? as usize;
        if off_len != expected_nodes + 1
            || off_pos.saturating_add(off_len * 4) > blob_len
            || tgt_pos.saturating_add(tgt_len * 4) > blob_len
            || cst_pos.saturating_add(tgt_len * 4) > blob_len
        {
            return Err(invalid("mmap Graph out of bounds"));
        }
        let offsets = U32Slice::from_mmap(Arc::clone(mmap), blob_offset + off_pos, off_len)?;
        let targets = U32Slice::from_mmap(Arc::clone(mmap), blob_offset + tgt_pos, tgt_len)?;
        let costs = U32Slice::from_mmap(Arc::clone(mmap), blob_offset + cst_pos, tgt_len)?;
        if offsets.get(0) != 0 || offsets.get(expected_nodes) as usize != tgt_len {
            return Err(invalid("corrupt mmap Graph offsets"));
        }
        Ok(Self {
            offsets,
            targets,
            costs,
        })
    }
}

/// Memory-compact CSR for cell shortcut matrices (`u16` local portal indices + `u32` costs,
/// zero-copy `mmap`-backed on load: 0 heap bytes, demand-paged by the OS).
#[derive(Debug, Clone, Default)]
struct CompactGraph {
    offsets: U32Slice,
    targets: U16Slice,
    costs: U32Slice,
}

impl CompactGraph {
    fn from_graph(graph: &Graph) -> Self {
        let n = graph.num_arcs();
        let mut targets = Vec::with_capacity(n);
        let mut costs = Vec::with_capacity(n);
        for i in 0..n {
            let v = graph.targets.get(i);
            debug_assert!(v <= u32::from(u16::MAX));
            targets.push(v as u16);
            costs.push(graph.costs.get(i));
        }
        Self {
            offsets: graph.offsets.clone(),
            targets: U16Slice::from_vec(targets),
            costs: U32Slice::from_vec(costs),
        }
    }

    #[inline(always)]
    fn visit_neighbors(&self, u: usize, mut visit: impl FnMut(u16, u32)) {
        let lo = self.offsets.get(u) as usize;
        let hi = self.offsets.get(u + 1) as usize;
        for i in lo..hi {
            visit(self.targets.get(i), self.costs.get(i));
        }
    }

    fn reverse(&self) -> Self {
        let mut offsets = vec![0u32; self.offsets.len()];
        for i in 0..self.targets.len() {
            offsets[usize::from(self.targets.get(i)) + 1] += 1;
        }
        for u in 1..offsets.len() {
            offsets[u] += offsets[u - 1];
        }
        let mut cursors = offsets.clone();
        let mut targets = vec![0u16; self.targets.len()];
        let mut costs = vec![0u32; self.costs.len()];
        for u in 0..self.offsets.len().saturating_sub(1) {
            self.visit_neighbors(u, |v, w| {
                let cursor = &mut cursors[usize::from(v)];
                targets[*cursor as usize] = u as u16;
                costs[*cursor as usize] = w;
                *cursor += 1;
            });
        }
        Self {
            offsets: U32Slice::from_vec(offsets),
            targets: U16Slice::from_vec(targets),
            costs: U32Slice::from_vec(costs),
        }
    }

    fn len(&self) -> usize {
        self.targets.len()
    }

    fn write_mmap_parts(&self, meta: &mut Vec<u8>, blob: &mut Vec<u8>) -> io::Result<()> {
        let (off_pos, off_len) = self.offsets.append_le_bytes(blob);
        let (tgt_pos, tgt_len) = self.targets.append_le_bytes(blob);
        let (cst_pos, _) = self.costs.append_le_bytes(blob);
        put_u64(meta, off_pos as u64)?;
        put(meta, off_len as u32)?;
        put_u64(meta, tgt_pos as u64)?;
        put(meta, tgt_len as u32)?;
        put_u64(meta, cst_pos as u64)?;
        Ok(())
    }

    fn from_mmap(
        meta: &mut &[u8],
        mmap: &Arc<Mmap>,
        blob_offset: usize,
        blob_len: usize,
        expected_portals: usize,
    ) -> io::Result<Self> {
        let off_pos = get_u64(meta)? as usize;
        let off_len = get(meta)? as usize;
        let tgt_pos = get_u64(meta)? as usize;
        let tgt_len = get(meta)? as usize;
        let cst_pos = get_u64(meta)? as usize;
        if off_len != expected_portals + 1
            || off_pos.saturating_add(off_len * 4) > blob_len
            || tgt_pos.saturating_add(tgt_len * 2) > blob_len
            || cst_pos.saturating_add(tgt_len * 4) > blob_len
        {
            return Err(invalid("mmap CompactGraph out of bounds"));
        }
        let offsets = U32Slice::from_mmap(Arc::clone(mmap), blob_offset + off_pos, off_len)?;
        let targets = U16Slice::from_mmap(Arc::clone(mmap), blob_offset + tgt_pos, tgt_len)?;
        let costs = U32Slice::from_mmap(Arc::clone(mmap), blob_offset + cst_pos, tgt_len)?;
        if offsets.get(0) != 0 || offsets.get(expected_portals) as usize != tgt_len {
            return Err(invalid("corrupt mmap CompactGraph offsets"));
        }
        Ok(Self {
            offsets,
            targets,
            costs,
        })
    }
}

#[derive(Debug, Clone)]
struct Cell {
    start: u32,
    end: u32,
    bounds: Bounds,
    portals: U32Slice,
    matrix: Option<Shortcuts>,
}

#[derive(Debug, Clone)]
struct Shortcuts {
    forward: CompactGraph,
    backward: CompactGraph,
}

impl Shortcuts {
    fn new(forward: Graph) -> Self {
        let fwd = CompactGraph::from_graph(&forward);
        let bwd = fwd.reverse();
        Self {
            forward: fwd,
            backward: bwd,
        }
    }

    fn len(&self) -> usize {
        self.forward.len()
    }
}

impl Cell {
    fn contains(&self, u: u32) -> bool {
        (self.start..self.end).contains(&u)
    }
}

struct PendingLink {
    link: RawLink,
    src: RawNode,
    dst: RawCoord,
    stub: Boundary,
}

struct PendingTile {
    raw: RawTile,
    ways: Vec<BiWayProps>,
    links: Vec<PendingLink>,
}

#[derive(Clone, Copy)]
struct Boundary {
    vertex: u32,
    elevation: i16,
    from_hub: u32,
    to_hub: u32,
    node_cost_0: u32,
    node_cost_1: u32,
    first_cls: u32,
    multi_cls: bool,
}

#[derive(Default)]
struct TileScan {
    vertices: Vec<Vertex>,
    arcs: Vec<BuildArc>,
    boundary: Vec<(RawCoord, Boundary)>,
    pending: Vec<PendingTile>,
}

#[derive(Clone, Copy)]
struct Guide<'a> {
    cfg: &'a RoutingConfig,
    fkm: Option<&'a FastKinematicParams>,
}

impl Guide<'_> {
    fn costs(
        self,
        raw: &RawTile,
        link: &RawLink,
        props: BiWayProps,
        src: RawNode,
        dst: RawNode,
    ) -> [Option<u32>; 2] {
        let cost = |a: RawNode, b: RawNode, wp, reverse| {
            if let Some(fkm) = self.fkm {
                guide_kin_arc_cost(
                    raw,
                    link,
                    wp,
                    a.coord.ilon,
                    a.coord.ilat,
                    a.selev,
                    b.coord.ilon,
                    b.coord.ilat,
                    b.selev,
                    reverse,
                    fkm,
                )
            } else {
                guide_std_arc_cost(
                    raw,
                    link,
                    wp,
                    a.coord.ilon,
                    a.coord.ilat,
                    a.selev,
                    b.coord.ilon,
                    b.coord.ilat,
                    b.selev,
                    reverse,
                    self.cfg,
                )
            }
        };
        let mut costs = [
            cost(src, dst, &props.fwd, false),
            cost(dst, src, &props.rev, true),
        ];
        let turns = [props.fwd.turn_cost, props.rev.turn_cost];
        if self.fkm.is_none() && (0..2).any(|i| costs[i].is_some() && turns[i] > 0.0) {
            // At a transfer point the incoming and outgoing bearings are
            // both known. Node turns still depend on the path into the link.
            let points = raw.link_transfer_points(link);
            let mut before = src.coord;
            for (i, p) in points.iter().enumerate() {
                let current = p.coord;
                let after = points.get(i + 1).map_or(dst.coord, |p| p.coord);
                let [kx, ky] = raw.meter_scales(current.ilat);
                let delta = 1.0
                    - calc_cos_angle_scaled(
                        before.ilon,
                        before.ilat,
                        current.ilon,
                        current.ilat,
                        after.ilon,
                        after.ilat,
                        kx,
                        ky,
                    );
                for (cost, rate) in costs.iter_mut().zip(turns) {
                    if let Some(cost) = cost {
                        *cost = cost
                            .saturating_add((delta * f64::from(rate) + 0.2) as u32)
                            .min(INF - 1);
                    }
                }
                before = current;
            }
        }
        costs
    }
}

fn link_bounds(raw: &RawTile, link: &RawLink, src: RawCoord, dst: RawCoord) -> Bounds {
    Bounds::point(src).union(Bounds::point(dst)).union_all(
        raw.link_transfer_points(link)
            .iter()
            .map(|p| Bounds::point(p.coord)),
    )
}

fn scan_tiles<'a>(
    batches: impl Iterator<Item = &'a [TileJob]>,
    rd5: &FastRd5Store,
    profile: &CompiledFastProfile,
    guide: Guide<'_>,
) -> Result<TileScan, MapAccessError> {
    let mut scan = TileScan::default();
    let mut buf = Vec::with_capacity(65_536);
    let mut scratch = profile.new_scratch();
    let mut foreign = Vec::new();
    for job in batches.flatten() {
        let SubTileRead::Data {
            divisor,
            elevation_type,
            ..
        } = rd5.read_sub_tile(
            job.key.lon_degree,
            job.key.lat_degree,
            usize::from(job.key.sub_idx),
            &mut buf,
        )?
        else {
            continue;
        };
        let idx = i32::from(job.key.sub_idx);
        let raw = decode_raw_tile(
            &buf,
            job.key,
            job.key.lon_degree * divisor + idx % divisor,
            job.key.lat_degree * divisor + idx / divisor,
            divisor,
            elevation_type,
        )?;
        foreign.clear();
        let mut ways = vec![BiWayProps::default()];
        for id in 1..raw.way_tag_slices.len() {
            ways.push(profile.evaluate_way_tags(
                &mut scratch,
                raw.way_tags(id as u16),
                &mut foreign,
            ));
        }
        let mut node_costs = vec![(0u32, 0u32)];
        for id in 1..raw.node_tag_slices.len() {
            let (r0, r1) =
                profile.evaluate_node_tags_both_cached(&mut scratch, raw.node_tags(id as u16), 0);
            let to_cost = |c: f32, max_spd: f32| {
                if !c.is_finite() || c >= 999_999.0 {
                    INF
                } else {
                    let base = if c <= 0.0 {
                        0u32
                    } else {
                        (c.round() as u32).min(INF - 1)
                    };
                    let brake = if guide.fkm.is_some() && max_spd < 10.0 {
                        120u32
                    } else {
                        0u32
                    };
                    base.saturating_add(brake).min(INF - 1)
                }
            };
            node_costs.push((
                to_cost(r0.initial_cost, r0.max_speed),
                to_cost(r1.initial_cost, r1.max_speed),
            ));
        }
        scan_tile(&mut scan, raw, ways, &node_costs, guide);
    }
    Ok(scan)
}

const MAX_EXACT_PORTALS: usize = 12;

fn scan_tile(
    scan: &mut TileScan,
    raw: RawTile,
    ways: Vec<BiWayProps>,
    node_costs: &[(u32, u32)],
    guide: Guide<'_>,
) {
    let n = raw.nodes.len();
    if n == 0 {
        return;
    }
    let mut fwd = vec![SmallVec::new(); n];
    let mut rev = vec![SmallVec::new(); n];
    let mut external = vec![false; n];
    let mut node_min_cf = vec![f32::INFINITY; n];

    // Track per-node way classifiers so way initial_cost (e.g. route=ferry 10000) is charged
    // on entry transitions without double-charging consecutive mid-ferry links.
    let mut first_cls = vec![u32::MAX; n];
    let mut multi_cls = vec![false; n];
    let mut note_cls = |u: usize, cls: u32| {
        if first_cls[u] == u32::MAX {
            first_cls[u] = cls;
        } else if first_cls[u] != cls {
            multi_cls[u] = true;
        }
    };
    for &link in &raw.links {
        if link.is_reverse() {
            continue;
        }
        let props = ways[link.way_tag_id as usize];
        if props.access_type != AccessType::Normal {
            continue;
        }
        let cls = props
            .fwd
            .initial_classifier
            .max(props.rev.initial_classifier)
            .to_bits();
        note_cls(link.n1 as usize, cls);
        if !link.is_external() {
            note_cls(link.n2 as usize, cls);
        }
    }

    let node_cost_for = |u: usize, nag: bool| -> u32 {
        let tid = raw.nodes[u].node_tag_id as usize;
        if tid == 0 {
            0
        } else if nag {
            node_costs[tid].1
        } else {
            node_costs[tid].0
        }
    };

    for &link in &raw.links {
        if link.is_external() {
            // The reverse stub supplies the destination elevation and access
            // to its local component. Its owner supplies tags and geometry.
            if link.is_reverse() {
                external[link.n1 as usize] = true;
            } else {
                let props = ways[link.way_tag_id as usize];
                if props.access_type == AccessType::Normal
                    && (props.fwd.cost_factor <= 9998.0 || props.rev.cost_factor <= 9998.0)
                {
                    external[link.n1 as usize] = true;
                    let cf = if guide.fkm.is_some() {
                        let spd = props.fwd.max_speed.max(props.rev.max_speed);
                        if spd > 0.1 { 1.0 / spd } else { f32::INFINITY }
                    } else {
                        props.fwd.cost_factor.min(props.rev.cost_factor)
                    };
                    if cf < node_min_cf[link.n1 as usize] {
                        node_min_cf[link.n1 as usize] = cf;
                    }
                }
            }
            continue;
        }
        let props = ways[link.way_tag_id as usize];
        if link.is_reverse() || props.access_type != AccessType::Normal {
            continue;
        }
        let a = raw.nodes[link.n1 as usize];
        let b = raw.nodes[link.n2 as usize];
        let costs = guide.costs(&raw, &link, props, a, b);
        for (u, v, cost, wp) in [
            (link.n1, link.n2, costs[0], &props.fwd),
            (link.n2, link.n1, costs[1], &props.rev),
        ] {
            if let Some(mut w) = cost {
                // Kinematic kernel (`kernel_kin.rs`) always evaluates node costs with
                // `node_access_granted = false`; only StdModel forwards way `nodeaccessgranted`.
                let nc = node_cost_for(v as usize, guide.fkm.is_none() && wp.node_access_granted());
                if nc == INF {
                    continue;
                }
                w = w.saturating_add(nc).min(INF - 1);
                if wp.initial_cost > 0.0 && multi_cls[u as usize] {
                    w = w
                        .saturating_add(wp.initial_cost.round() as u32)
                        .min(INF - 1);
                }
                fwd[u as usize].push((v, w));
                rev[v as usize].push((u, w));
                let cf = if guide.fkm.is_some() {
                    if wp.max_speed > 0.1 {
                        1.0 / wp.max_speed
                    } else {
                        f32::INFINITY
                    }
                } else {
                    wp.cost_factor
                };
                if cf < node_min_cf[u as usize] {
                    node_min_cf[u as usize] = cf;
                }
                if cf < node_min_cf[v as usize] {
                    node_min_cf[v as usize] = cf;
                }
            }
        }
    }

    let ext_nodes: Vec<u32> = external
        .iter()
        .enumerate()
        .filter_map(|(u, &is_ext)| is_ext.then_some(u as u32))
        .collect();
    if ext_nodes.is_empty() {
        return;
    }

    let mut rep_of = vec![INF; n];
    let mut reps: Vec<u32> = Vec::new();
    let mut from_rep = vec![INF; n];
    let mut to_rep = vec![INF; n];
    let mut heap = Heap::new();

    if ext_nodes.len() <= MAX_EXACT_PORTALS {
        // Exact tile-portal mode (rural, Alpine, river valley, motorway):
        // every cross-tile boundary node is its own portal vertex with zero hub detour.
        reps.reserve(ext_nodes.len());
        for &u in &ext_nodes {
            let idx = reps.len() as u32;
            reps.push(u);
            rep_of[u as usize] = idx;
            from_rep[u as usize] = 0;
            to_rep[u as usize] = 0;
        }
    } else {
        // Dense urban tile: preserve directionality via whole-tile SCCs and bucket nearby
        // boundary nodes within each SCC into 2x2 perimeter quadrants. For sparse kinematic
        // road graphs (cars), separate high-speed roads from slow residential streets by a
        // 1-bit speed tier so motorways are never collapsed onto village hubs; for dense bike
        // graphs, keep 2x2 quadrants so all 3 MLD levels stay comfortably under MATRIX_BUDGET.
        let whole_tile = vec![(0i32, 0i32); n];
        let (component, _) = strongly_connected(&fwd, &rev, &whole_tile);
        let split_tier = guide.fkm.is_some();
        let tile_min_cf = if split_tier {
            ext_nodes
                .iter()
                .map(|&u| node_min_cf[u as usize])
                .fold(f32::INFINITY, f32::min)
        } else {
            f32::INFINITY
        };
        let mut buckets: FxHashMap<(u32, i32, i32, u8), Vec<u32>> = FxHashMap::default();
        let bsize = TILE_SIZE / 2;
        for &u in &ext_nodes {
            let p = raw.nodes[u as usize].coord;
            let tier = if split_tier {
                u8::from(tile_min_cf.is_finite() && node_min_cf[u as usize] > tile_min_cf * 1.45)
            } else {
                0
            };
            let key = (
                component[u as usize],
                p.ilon.div_euclid(bsize),
                p.ilat.div_euclid(bsize),
                tier,
            );
            buckets.entry(key).or_default().push(u);
        }
        let mut sorted_keys: Vec<_> = buckets.keys().copied().collect();
        sorted_keys.sort_unstable();
        reps.reserve(sorted_keys.len());
        for key in sorted_keys {
            let members = &buckets[&key];
            let rep_idx = reps.len() as u32;
            let r = if members.len() == 1 {
                members[0]
            } else {
                let mut sum_lon = 0i64;
                let mut sum_lat = 0i64;
                let mut min_cf = f32::INFINITY;
                for &u in members {
                    let p = raw.nodes[u as usize].coord;
                    sum_lon += i64::from(p.ilon);
                    sum_lat += i64::from(p.ilat);
                    if node_min_cf[u as usize] < min_cf {
                        min_cf = node_min_cf[u as usize];
                    }
                }
                let cx = sum_lon / members.len() as i64;
                let cy = sum_lat / members.len() as i64;
                *members
                    .iter()
                    .min_by_key(|&&u| {
                        let p = raw.nodes[u as usize].coord;
                        let dx = i64::from(p.ilon) - cx;
                        let dy = i64::from(p.ilat) - cy;
                        let tier =
                            u8::from(min_cf.is_finite() && node_min_cf[u as usize] > min_cf * 1.25);
                        (tier, dx * dx + dy * dy, u)
                    })
                    .unwrap()
            };
            reps.push(r);
            for &u in members {
                rep_of[u as usize] = rep_idx;
            }
            if members.len() == 1 {
                from_rep[r as usize] = 0;
                to_rep[r as usize] = 0;
            } else {
                // Compute reverse distance from each cluster member to `r` within its SCC.
                // Forward distances `from_rep` are computed in the portal Dijkstra pass below.
                hub_distances(&rev, &component, r, &mut to_rep, &mut heap);
            }
        }
    }

    let tile_bounds = Bounds::tile(tile_of(raw.nodes[reps[0] as usize].coord));
    let mut rep_vertex = Vec::with_capacity(reps.len());
    let mut is_rep = vec![INF; n];
    for (rep_idx, &r) in reps.iter().enumerate() {
        let vid = scan.vertices.len() as u32;
        rep_vertex.push(vid);
        scan.vertices.push(Vertex::new(raw.nodes[r as usize].coord));
        is_rep[r as usize] = rep_idx as u32;
    }

    // Exact intra-tile shortest paths between all portal representatives with via-portal
    // witness pruning (zero hub detour error on rural/Alpine/valley/motorway tiles).
    let mut dist = vec![INF; n];
    let mut via = vec![false; n];
    let mut reached: Vec<u32> = Vec::with_capacity(256);
    for (rep_idx, &src_node) in reps.iter().enumerate() {
        let src_vid = rep_vertex[rep_idx];
        dist[src_node as usize] = 0;
        reached.push(src_node);
        heap.push(Reverse((0, src_node)));
        while let Some(Reverse((d, u))) = heap.pop() {
            let ui = u as usize;
            if d != u64::from(dist[ui]) {
                continue;
            }
            if rep_of[ui] == rep_idx as u32 && from_rep[ui] > d as u32 {
                from_rep[ui] = d as u32;
            }
            let via_other = via[ui] || (u != src_node && is_rep[ui] != INF);
            for &(v, w) in &fwd[ui] {
                let vi = v as usize;
                let nd = (d as u32).saturating_add(w);
                if nd < dist[vi] {
                    if dist[vi] == INF {
                        reached.push(v);
                    }
                    dist[vi] = nd;
                    via[vi] = via_other;
                    heap.push(Reverse((u64::from(nd), v)));
                } else if nd == dist[vi] {
                    via[vi] |= via_other;
                }
            }
        }
        for (dst_idx, &dst_node) in reps.iter().enumerate() {
            if dst_idx == rep_idx {
                continue;
            }
            let di = dst_node as usize;
            let d = dist[di];
            if d < INF && !via[di] {
                scan.arcs.push(BuildArc {
                    from: src_vid,
                    to: rep_vertex[dst_idx],
                    cost: d.max(1),
                    bounds: tile_bounds,
                });
            }
        }
        for v in reached.drain(..) {
            dist[v as usize] = INF;
            via[v as usize] = false;
        }
    }

    let boundary = |u: u32| {
        let ui = u as usize;
        let tid = raw.nodes[ui].node_tag_id as usize;
        let (nc0, nc1) = if tid == 0 { (0, 0) } else { node_costs[tid] };
        Boundary {
            vertex: rep_vertex[rep_of[ui] as usize],
            elevation: raw.nodes[ui].selev,
            from_hub: from_rep[ui],
            to_hub: to_rep[ui],
            node_cost_0: nc0,
            node_cost_1: nc1,
            first_cls: first_cls[ui],
            multi_cls: multi_cls[ui],
        }
    };
    for &u in &ext_nodes {
        scan.boundary
            .push((raw.nodes[u as usize].coord, boundary(u)));
    }
    let mut geometry = Vec::new();
    let mut pending = Vec::new();
    // Retain only external owner geometry until the other endpoints are known.
    for &link in &raw.links {
        if !link.is_external() || link.is_reverse() {
            continue;
        }
        let props = ways[link.way_tag_id as usize];
        if props.access_type != AccessType::Normal
            || (props.fwd.cost_factor > 9998.0 && props.rev.cost_factor > 9998.0)
        {
            continue;
        }
        let geom_start = geometry.len() as u32;
        geometry.extend_from_slice(raw.link_transfer_points(&link));
        pending.push(PendingLink {
            link: RawLink { geom_start, ..link },
            src: raw.nodes[link.n1 as usize],
            dst: raw.ext_coords[link.n2 as usize],
            stub: boundary(link.n1),
        });
    }
    if !pending.is_empty() {
        scan.pending.push(PendingTile {
            raw: RawTile {
                morton_ids: Box::default(),
                nodes: Box::default(),
                links: Box::default(),
                ext_coords: Box::default(),
                transfer_points: geometry.into_boxed_slice(),
                way_tag_pairs: Box::default(),
                way_tag_slices: Box::default(),
                node_tag_pairs: Box::default(),
                node_tag_slices: Box::default(),
                restrictions: Box::default(),
                ..raw
            },
            ways,
            links: pending,
        });
    }
}

fn strongly_connected(fwd: &LocalGraph, rev: &LocalGraph, tile: &[Tile]) -> (Vec<u32>, usize) {
    let n = fwd.len();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut dfs = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        dfs.push((start, 0));
        while let Some((u, next)) = dfs.last_mut() {
            if let Some(&(v, _)) = fwd[*u].get(*next) {
                *next += 1;
                let v = v as usize;
                if !visited[v] && tile[*u] == tile[v] {
                    visited[v] = true;
                    dfs.push((v, 0));
                }
            } else {
                order.push(*u);
                dfs.pop();
            }
        }
    }

    let mut group = vec![INF; n];
    let mut stack = Vec::new();
    let mut count = 0;
    for start in order.into_iter().rev() {
        if group[start] != INF {
            continue;
        }
        group[start] = count;
        stack.push(start);
        while let Some(u) = stack.pop() {
            for &(v, _) in &rev[u] {
                let v = v as usize;
                if group[v] == INF && tile[u] == tile[v] {
                    group[v] = count;
                    stack.push(v);
                }
            }
        }
        count += 1;
    }
    (group, count as usize)
}

fn hub_distances(
    graph: &LocalGraph,
    component: &[u32],
    hub: u32,
    dist: &mut [u32],
    heap: &mut Heap,
) {
    dist[hub as usize] = 0;
    heap.push(Reverse((0, hub)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if d != u64::from(dist[u as usize]) {
            continue;
        }
        for &(v, w) in &graph[u as usize] {
            if component[v as usize] != component[u as usize] {
                continue;
            }
            let nd = (d as u32).saturating_add(w);
            if nd < dist[v as usize] {
                dist[v as usize] = nd;
                heap.push(Reverse((u64::from(nd), v)));
            }
        }
    }
}

fn add_arcs(
    arcs: &mut Vec<BuildArc>,
    src: Boundary,
    dst: Boundary,
    costs: [Option<u32>; 2],
    bounds: Bounds,
) {
    for (a, b, cost) in [(src, dst, costs[0]), (dst, src, costs[1])] {
        if let Some(cost) = cost
            .and_then(|w| w.checked_add(a.from_hub))
            .and_then(|w| w.checked_add(b.to_hub))
            .filter(|&w| w < INF && a.vertex != b.vertex)
        {
            arcs.push(BuildArc {
                from: a.vertex,
                to: b.vertex,
                cost,
                bounds,
            });
        }
    }
}

fn resolve_external(
    scan: TileScan,
    boundary: &FxHashMap<RawCoord, Boundary>,
    base: u32,
    guide: Guide<'_>,
) -> Vec<BuildArc> {
    let mut arcs = scan.arcs;
    for arc in &mut arcs {
        arc.from += base;
        arc.to += base;
    }
    for tile in scan.pending {
        for p in tile.links {
            let Some(&target) = boundary.get(&p.dst) else {
                continue;
            };
            let source = Boundary {
                vertex: p.stub.vertex + base,
                ..p.stub
            };
            let dst = RawNode {
                coord: p.dst,
                selev: target.elevation,
                ..p.src
            };
            let props = tile.ways[p.link.way_tag_id as usize];
            let mut costs = guide.costs(&tile.raw, &p.link, props, p.src, dst);
            // Apply target node costs / hard barriers and way initial_cost on cross-tile arcs
            // in BOTH directions (including ferries / car-trains whose destination stub only saw
            // the local road classifier when scanning the destination tile).
            for (idx, src_stub, dst_stub, wp) in [
                (0usize, source, target, &props.fwd),
                (1usize, target, source, &props.rev),
            ] {
                if let Some(w) = costs[idx] {
                    let nc = if guide.fkm.is_none() && wp.node_access_granted() {
                        dst_stub.node_cost_1
                    } else {
                        dst_stub.node_cost_0
                    };
                    if nc == INF {
                        costs[idx] = None;
                    } else {
                        let mut total = w.saturating_add(nc);
                        let cls = wp.initial_classifier.to_bits();
                        let changes_cls = src_stub.multi_cls
                            || (src_stub.first_cls != u32::MAX && src_stub.first_cls != cls);
                        if wp.initial_cost > 0.0 && changes_cls {
                            total = total.saturating_add(wp.initial_cost.round() as u32);
                        }
                        costs[idx] = Some(total.min(INF - 1));
                    }
                }
            }
            add_arcs(
                &mut arcs,
                source,
                target,
                costs,
                link_bounds(&tile.raw, &p.link, p.src.coord, p.dst),
            );
        }
    }
    arcs
}

struct Partition {
    coords: Vec<Tile>,
    nearby: Vec<Vec<u32>>,
    rank: Vec<usize>,
    ends: [Vec<u32>; LEVELS],
    order: Vec<u32>,
}

impl Partition {
    fn build(vertices: &[Vertex], arcs: &[BuildArc], splits: [usize; LEVELS]) -> Self {
        let mut order: Vec<_> = (0..vertices.len() as u32).collect();
        order.sort_unstable_by_key(|&u| (tile_of(vertices[u as usize].hub), u));
        let mut coords = Vec::new();
        let mut groups = Vec::new();
        let mut tile_id = vec![0; vertices.len()];
        for group in order.chunk_by(|&a, &b| {
            tile_of(vertices[a as usize].hub) == tile_of(vertices[b as usize].hub)
        }) {
            coords.push(tile_of(vertices[group[0] as usize].hub));
            for &u in group {
                tile_id[u as usize] = groups.len() as u32;
            }
            groups.push(group);
        }
        let mut nearby = vec![Vec::new(); groups.len()];
        for arc in arcs {
            let a = tile_id[arc.from as usize] as usize;
            let b = tile_id[arc.to as usize] as usize;
            if a != b {
                nearby[a].push(b as u32);
                nearby[b].push(a as u32);
            }
        }
        for ns in &mut nearby {
            ns.sort_unstable();
            ns.dedup();
        }
        let n = groups.len();
        let mut this = Self {
            coords,
            nearby,
            rank: vec![usize::MAX; n],
            ends: Default::default(),
            order: Vec::with_capacity(vertices.len()),
        };
        let mut tiles: Vec<_> = (0..n as u32).collect();
        if n > 0 {
            this.divide(&mut tiles, LEVELS - 1, splits[LEVELS - 1], &groups, splits);
        }
        this
    }

    fn divide(
        &mut self,
        tiles: &mut [u32],
        level: usize,
        bits: usize,
        groups: &[&[u32]],
        splits: [usize; LEVELS],
    ) {
        if bits > 0 && tiles.len() > 1 {
            let cut = self.cut(tiles);
            let (left, right) = tiles.split_at_mut(cut);
            self.divide(left, level, bits - 1, groups, splits);
            self.divide(right, level, bits - 1, groups, splits);
        } else if level == 0 {
            for &t in tiles.iter() {
                self.order.extend_from_slice(groups[t as usize]);
            }
            self.ends[0].push(self.order.len() as u32);
        } else {
            self.divide(tiles, level - 1, splits[level - 1], groups, splits);
            self.ends[level].push(self.order.len() as u32);
        }
    }

    fn cut(&mut self, tiles: &mut [u32]) -> usize {
        let bounds = tiles.iter().map(|&t| Bounds::tile(self.coords[t as usize]));
        let first = Bounds::tile(self.coords[tiles[0] as usize]);
        let bounds = first.union_all(bounds);
        let kx = lon_lat_to_meter_scales((bounds.lo.ilat + bounds.hi.ilat) / 2)[0] / 0.111;
        let horizontal = f64::from(bounds.hi.ilon - bounds.lo.ilon) * kx
            >= f64::from(bounds.hi.ilat - bounds.lo.ilat);
        tiles.sort_unstable_by_key(|&t| {
            let (x, y) = self.coords[t as usize];
            if horizontal { (x, y) } else { (y, x) }
        });
        let mut crossing = vec![0i32; tiles.len()];
        for (i, &t) in tiles.iter().enumerate() {
            self.rank[t as usize] = i;
        }
        for (i, &t) in tiles.iter().enumerate() {
            for &v in &self.nearby[t as usize] {
                let j = self.rank[v as usize];
                if i < j && j < tiles.len() {
                    crossing[i] += 1;
                    crossing[j] -= 1;
                }
            }
        }
        for &t in tiles.iter() {
            self.rank[t as usize] = usize::MAX;
        }
        let mid = tiles.len() / 2;
        let margin = tiles.len() / 10;
        let mut links = 0;
        let mut best = (i32::MAX, usize::MAX);
        let mut cut = mid;
        for (i, delta) in crossing.into_iter().enumerate() {
            let pos = i + 1;
            links += delta;
            if pos.abs_diff(mid) <= margin {
                let score = (links, pos.abs_diff(mid));
                if score < best {
                    best = score;
                    cut = pos;
                }
            }
        }
        cut
    }
}

impl MldIndex {
    pub fn build(
        inventory: &SegmentInventory,
        rd5: &FastRd5Store,
        profile: &CompiledFastProfile,
        fkm: Option<&FastKinematicParams>,
        workers: usize,
    ) -> Result<Self, MapAccessError> {
        let cfg =
            RoutingConfig::from_profile(profile.source_profile(), &RoutingRequest::new(Vec::new()));
        let guide = Guide { cfg: &cfg, fkm };
        let workers = workers.clamp(1, inventory.tiles.len().max(1));
        let batches: Vec<_> = inventory.tiles.chunks(64).collect();
        let scans = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    let batches = &batches;
                    s.spawn(move || {
                        // Static interleaving keeps vertex order deterministic and
                        // spreads dense regions across the workers.
                        scan_tiles(
                            batches.iter().skip(worker).step_by(workers).copied(),
                            rd5,
                            profile,
                            guide,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("MLD scan worker panicked"))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut boundary = FxHashMap::default();
        let mut vertices = Vec::new();
        let mut work = Vec::new();
        for mut scan in scans {
            let base = vertices.len() as u32;
            vertices.append(&mut scan.vertices);
            for (p, mut stub) in scan.boundary.drain(..) {
                stub.vertex += base;
                boundary.insert(p, stub);
            }
            work.push((base, scan));
        }
        let mut arcs = std::thread::scope(|s| {
            let handles: Vec<_> = work
                .into_iter()
                .map(|(base, scan)| {
                    let boundary = &boundary;
                    s.spawn(move || resolve_external(scan, boundary, base, guide))
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("MLD boundary worker panicked"))
                .collect::<Vec<_>>()
        });
        drop(boundary);

        arcs.sort_unstable_by_key(|a| (a.from, a.to, a.cost, a.bounds.lo, a.bounds.hi));
        arcs.dedup_by_key(|a| (a.from, a.to));
        prune_local_dead_ends(&mut vertices, &mut arcs);
        contract_local_chains(&mut vertices, &mut arcs);

        let leaf_bits = inventory
            .tiles
            .len()
            .div_ceil(125)
            .max(1)
            .next_power_of_two()
            .ilog2() as usize;
        let leaf_splits = leaf_bits.min(3);
        let middle_splits = (leaf_bits - leaf_splits).min(3);
        let top_splits = (leaf_bits - leaf_splits - middle_splits).min(4);
        Ok(Self::from_graph(
            &vertices,
            arcs,
            [leaf_splits, middle_splits, top_splits],
            workers,
        ))
    }

    fn from_graph(
        vertices: &[Vertex],
        mut arcs: Vec<BuildArc>,
        splits: [usize; LEVELS],
        workers: usize,
    ) -> Self {
        let Partition { order, ends, .. } = Partition::build(vertices, &arcs, splits);
        let mut ids = vec![0; vertices.len()];
        for (i, &u) in order.iter().enumerate() {
            ids[u as usize] = i as u32;
        }
        let vertices: Vec<_> = order.into_iter().map(|u| vertices[u as usize]).collect();
        for arc in &mut arcs {
            arc.from = ids[arc.from as usize];
            arc.to = ids[arc.to as usize];
        }
        arcs.sort_unstable_by_key(|a| (a.from, a.to, a.cost, a.bounds.lo, a.bounds.hi));
        arcs.dedup_by_key(|a| (a.from, a.to));
        let mut arc_bounds = FxHashMap::default();
        for arc in &arcs {
            let ordinary = vertices[arc.from as usize]
                .bounds
                .union(vertices[arc.to as usize].bounds);
            if ordinary.union(arc.bounds) != ordinary {
                arc_bounds.insert((arc.from, arc.to), ordinary.union(arc.bounds));
            }
        }
        let forward = Graph::new(
            vertices.len(),
            arcs.into_iter().map(|a| (a.from, a.to, a.cost)),
        );
        let mut this = Self::layout(vertices, forward, arc_bounds, ends);
        this.customize(workers);
        this
    }

    fn layout(
        vertices: Vec<Vertex>,
        forward: Graph,
        arc_bounds: FxHashMap<(u32, u32), Bounds>,
        ends: [Vec<u32>; LEVELS],
    ) -> Self {
        let mut membership = vec![[0; LEVELS]; vertices.len()];
        let mut tiles = FxHashMap::default();
        for (u, v) in vertices.iter().enumerate() {
            tiles
                .entry(tile_of(v.hub))
                .and_modify(|range: &mut (u32, u32)| range.1 = u as u32 + 1)
                .or_insert((u as u32, u as u32 + 1));
        }
        let mut portal_vecs: [Vec<Vec<u32>>; LEVELS] =
            std::array::from_fn(|l| vec![Vec::new(); ends[l].len()]);
        let mut cells = ends.map(|ends| {
            let mut start = 0;
            ends.into_iter()
                .map(|end| {
                    let cell = Cell {
                        start,
                        end,
                        bounds: vertices[start as usize].bounds.union_all(
                            vertices[start as usize + 1..end as usize]
                                .iter()
                                .map(|v| v.bounds),
                        ),
                        portals: U32Slice::default(),
                        matrix: None,
                    };
                    start = end;
                    cell
                })
                .collect::<Vec<_>>()
        });
        for (level, cells) in cells.iter().enumerate() {
            for (i, cell) in cells.iter().enumerate() {
                for entry in &mut membership[cell.start as usize..cell.end as usize] {
                    entry[level] = i as u32;
                }
            }
        }
        let mut num_cut_arcs = 0;
        let mut cost_per_coord = u64::MAX;
        let mut mask = vec![0u8; vertices.len()];
        for (a, b, cost) in forward.edges() {
            let span = coord_span(vertices[a as usize].hub, vertices[b as usize].hub);
            if let Some(scale) = (u64::from(cost) * DISTANCE_SCALE).checked_div(span) {
                cost_per_coord = cost_per_coord.min(scale).min(DISTANCE_SCALE * 1024);
            }
            let ca = membership[a as usize];
            let cb = membership[b as usize];
            num_cut_arcs += u32::from(ca[0] != cb[0]);
            let bounds = arc_bounds.get(&(a, b));
            for level in 0..LEVELS {
                if ca[level] != cb[level] {
                    mask[a as usize] |= 1 << level;
                    mask[b as usize] |= 1 << level;
                } else if let Some(&bounds) = bounds {
                    let cell = &mut cells[level][ca[level] as usize];
                    cell.bounds = cell.bounds.union(bounds);
                }
            }
        }
        for (u, mask) in mask.into_iter().enumerate() {
            for level in 0..LEVELS {
                if mask & (1 << level) != 0 {
                    portal_vecs[level][membership[u][level] as usize].push(u as u32);
                }
            }
        }
        for (level, level_cells) in cells.iter_mut().enumerate() {
            for (cell, pv) in level_cells.iter_mut().zip(portal_vecs[level].drain(..)) {
                cell.portals = U32Slice::from_vec(pv);
            }
        }
        let mut vertices = vertices;
        vertices.shrink_to_fit();
        let mut arc_bounds = arc_bounds;
        arc_bounds.shrink_to_fit();
        membership.shrink_to_fit();
        tiles.shrink_to_fit();
        Self {
            num_levels: if vertices.is_empty() { 0 } else { LEVELS as u8 },
            num_leaves: cells[0].len() as u32,
            num_cut_arcs,
            total_matrix_entries: 0,
            vertices,
            backward: forward.reverse(),
            forward,
            arc_bounds,
            cells,
            membership,
            tiles,
            cost_per_coord: if cost_per_coord == u64::MAX {
                0
            } else {
                cost_per_coord
            },
        }
    }

    fn customize(&mut self, workers: usize) {
        let mut remaining = MATRIX_BUDGET;
        for level in 0..LEVELS {
            let eligible: Vec<_> = (0..self.cells[level].len())
                .filter(|&id| self.children_customized(level, &self.cells[level][id]))
                .collect();
            let next = AtomicUsize::new(0);
            let index = &*self;
            let mut matrices = std::thread::scope(|s| {
                let handles: Vec<_> = (0..workers.min(eligible.len()))
                    .map(|_| {
                        let next = &next;
                        let eligible = &eligible;
                        s.spawn(move || {
                            let mut matrices = Vec::new();
                            while let Some(&id) = eligible.get(next.fetch_add(1, Ordering::Relaxed))
                            {
                                let cell = &index.cells[level][id];
                                matrices.push((id, index.customize_cell(level, cell)));
                            }
                            matrices
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("MLD customization worker panicked"))
                    .collect::<Vec<_>>()
            });
            matrices.sort_unstable_by_key(|&(id, _)| id);
            for (id, matrix) in matrices {
                if let Some(matrix) = matrix.filter(|m| m.len() <= remaining) {
                    self.total_matrix_entries += matrix.len() as u64;
                    remaining -= matrix.len();
                    self.cells[level][id].matrix = Some(matrix);
                }
            }
        }
    }

    fn children_customized(&self, level: usize, cell: &Cell) -> bool {
        if level == 0 {
            return true;
        }
        let a = self.membership[cell.start as usize][level - 1] as usize;
        let b = self.membership[cell.end as usize - 1][level - 1] as usize;
        self.cells[level - 1][a..=b]
            .iter()
            .all(|child| child.matrix.is_some())
    }

    fn customize_cell(&self, level: usize, cell: &Cell) -> Option<Shortcuts> {
        if cell.portals.len() > usize::from(u16::MAX) {
            return None;
        }
        let n = (cell.end - cell.start) as usize;
        let mut arcs = Vec::new();
        let mut heap = Heap::new();
        let mut dist = vec![u64::MAX; n];
        let mut via = vec![false; n];
        let mut is_portal = vec![false; n];
        let mut reached = Vec::new();
        let n_portals = cell.portals.len();
        for i in 0..n_portals {
            let u = cell.portals.get(i);
            is_portal[(u - cell.start) as usize] = true;
        }
        for row in 0..n_portals {
            let src = cell.portals.get(row);
            dist[(src - cell.start) as usize] = 0;
            reached.push(src);
            heap.push(Reverse((0, src)));
            while let Some(Reverse((d, u))) = heap.pop() {
                let local = (u - cell.start) as usize;
                if d != dist[local] {
                    continue;
                }
                // Omit shortcuts whose shortest distance can be represented
                // by smaller shortcuts through another portal of this cell.
                let via_portal = via[local] || (u != src && is_portal[local]);
                self.cell_neighbors(level, cell, u, |v, w, _| {
                    let vlocal = (v - cell.start) as usize;
                    let nd = d + u64::from(w);
                    if nd < dist[vlocal] {
                        if dist[vlocal] == u64::MAX {
                            reached.push(v);
                        }
                        dist[vlocal] = nd;
                        via[vlocal] = via_portal;
                        heap.push(Reverse((nd, v)));
                    } else if nd == dist[vlocal] {
                        // Positive weights guarantee all tied predecessors
                        // have been processed before this vertex is popped.
                        via[vlocal] |= via_portal;
                    }
                });
            }
            for column in 0..n_portals {
                let v = cell.portals.get(column);
                let local = (v - cell.start) as usize;
                let d = dist[local];
                if v == src || d == u64::MAX || via[local] {
                    continue;
                }
                if d >= u64::from(INF) || arcs.len() >= MATRIX_CELL_LIMIT {
                    return None;
                }
                arcs.push((row as u32, column as u32, d as u32));
            }
            for u in reached.drain(..) {
                let local = (u - cell.start) as usize;
                dist[local] = u64::MAX;
                via[local] = false;
            }
        }
        Some(Shortcuts::new(Graph::new(n_portals, arcs)))
    }

    // Within a leaf use base arcs. In a parent, replace the interior of
    // each child with its matrix, retaining links that cross child boundaries.
    fn cell_neighbors(
        &self,
        level: usize,
        cell: &Cell,
        u: u32,
        mut visit: impl FnMut(u32, u32, usize),
    ) {
        let child = level.checked_sub(1).map(|l| self.membership[u as usize][l]);
        self.forward.visit_neighbors(u, |v, w| {
            if cell.contains(v)
                && child.is_none_or(|id| id != self.membership[v as usize][level - 1])
            {
                visit(v, w, 0);
            }
        });
        if let Some(child) = child {
            self.matrix_neighbors(level - 1, child, u, false, |v, w| visit(v, w, level));
        }
    }

    fn matrix_neighbors(
        &self,
        level: usize,
        id: u32,
        u: u32,
        reverse: bool,
        mut visit: impl FnMut(u32, u32),
    ) {
        let cell = &self.cells[level][id as usize];
        let Some(matrix) = &cell.matrix else { return };
        let Ok(i) = cell.portals.binary_search(u) else {
            return;
        };
        let graph = if reverse {
            &matrix.backward
        } else {
            &matrix.forward
        };
        graph.visit_neighbors(i, |j, w| {
            visit(cell.portals.get(usize::from(j)), w);
        });
    }

    /// Finds a guide corridor. The routing kernel still evaluates the detailed path.
    pub fn query_corridor(
        &self,
        start_nodes: [RawCoord; 2],
        end_nodes: [RawCoord; 2],
        active_nogos: &[NogoArea],
        inverse_direction: bool,
    ) -> Option<MldQueryResult> {
        self.query_corridor_for_model(
            start_nodes,
            end_nodes,
            active_nogos,
            inverse_direction,
            false,
        )
    }

    /// Finds a guide corridor tuned for `StdModel` (`is_kinematic = false`) or `KinematicModel`
    /// (`is_kinematic = true`, which uses tighter motorway slack).
    pub fn query_corridor_for_model(
        &self,
        start_nodes: [RawCoord; 2],
        end_nodes: [RawCoord; 2],
        active_nogos: &[NogoArea],
        inverse_direction: bool,
        is_kinematic: bool,
    ) -> Option<MldQueryResult> {
        let max_slope = if is_kinematic { 1.12 } else { 1.22 };
        self.query_corridor_configured(
            start_nodes,
            end_nodes,
            active_nogos,
            inverse_direction,
            is_kinematic,
            max_slope,
        )
    }

    pub fn query_corridor_configured(
        &self,
        start_nodes: [RawCoord; 2],
        end_nodes: [RawCoord; 2],
        active_nogos: &[NogoArea],
        inverse_direction: bool,
        is_kinematic: bool,
        max_slope: f64,
    ) -> Option<MldQueryResult> {
        if inverse_direction || self.vertices.is_empty() {
            return None;
        }
        let nogos: Vec<_> = active_nogos
            .iter()
            .filter_map(|n| Some((Bounds::nogo(n)?, n)))
            .collect();
        let mut open: [Vec<bool>; LEVELS] = self.cells.each_ref().map(|cells| {
            cells
                .iter()
                .map(|cell| {
                    nogos
                        .iter()
                        .any(|(bounds, _)| cell.bounds.intersects(*bounds))
                })
                .collect()
        });
        let dirty_cells = open[0].iter().filter(|&&dirty| dirty).count();
        if dirty_cells * 2 > self.num_leaves as usize {
            return None;
        }
        let allowed = |u: u32| {
            !nogos.iter().any(|&(bounds, nogo)| {
                nogo.is_hard() && self.vertices[u as usize].bounds.intersects(bounds)
            })
        };
        let starts = self.collect_seeds(start_nodes, false, &allowed);
        let ends = self.collect_seeds(end_nodes, true, &allowed);
        if starts.is_empty() || ends.is_empty() {
            return None;
        }
        for &(u, _) in starts.iter().chain(&ends) {
            for (level, cells) in open.iter_mut().enumerate() {
                cells[self.membership[u as usize][level] as usize] = true;
            }
        }
        let view = QueryView {
            index: self,
            open,
            nogos,
        };
        let potential = Potential {
            index: self,
            from: start_nodes,
            to: end_nodes,
        };
        let from_offset = starts.iter().map(|&(u, _)| potential.at(u)).min()?;
        let to_offset = ends.iter().map(|&(u, _)| potential.at(u)).max()?;
        let fwd_seeds: SmallVec<[(u32, u64); 16]> = starts
            .iter()
            .map(|&(u, s)| (u, 2 * s + (potential.at(u) - from_offset) as u64))
            .collect();
        let rev_seeds: SmallVec<[(u32, u64); 16]> = ends
            .iter()
            .map(|&(u, s)| (u, 2 * s + (to_offset - potential.at(u)) as u64))
            .collect();
        let mut fwd = Search::new(fwd_seeds.iter().copied());
        let mut rev = Search::new(rev_seeds.iter().copied());
        let mut best = (u64::MAX, 0);
        let mut pops = 0;
        while let (Some(df), Some(dr)) = (fwd.min(), rev.min()) {
            if df + dr >= best.0 {
                break;
            }
            let reverse = df > dr;
            let (own, other) = if reverse {
                (&mut rev, &fwd)
            } else {
                (&mut fwd, &rev)
            };
            let Reverse((d, u)) = own.heap.pop()?;
            pops += 1;
            if let Some(label) = other.labels.get(&u) {
                best = best.min((d + label.dist, u));
            }
            let from_potential = potential.at(u);
            view.neighbors(u, reverse, |v, w, level| {
                let diff = potential.at(v) - from_potential;
                let shift = if reverse { -diff } else { diff };
                let nd = d
                    + (2 * w)
                        .checked_add_signed(shift)
                        .expect("consistent MLD potential");
                if own.relax(v, nd, u, level)
                    && let Some(label) = other.labels.get(&v)
                {
                    best = best.min((nd + label.dist, v));
                }
            });
        }
        let (reduced_cost, meet) = best;
        if reduced_cost == u64::MAX {
            return None;
        }
        let scalar_cost = reduced_cost.checked_add_signed(from_offset - to_offset)? / 2;

        let mut corridor = FxHashSet::default();
        let mut r0_corridor = FxHashSet::default();
        for coord in start_nodes.into_iter().chain(end_nodes) {
            let t = tile_of(coord);
            dilate(&mut corridor, t);
            dilate(&mut r0_corridor, t);
        }
        let meet_tile = tile_of(self.vertices[meet as usize].hub);
        dilate(&mut corridor, meet_tile);
        r0_corridor.insert(meet_tile);
        let mut unpack = Unpack::default();
        let mut walked_fwd = FxHashSet::default();
        let mut walked_rev = FxHashSet::default();
        let mut primary_l1: SmallVec<[u32; 16]> = SmallVec::new();
        for (search, reverse, walked) in [
            (&fwd, false, &mut walked_fwd),
            (&rev, true, &mut walked_rev),
        ] {
            let mut u = meet;
            while walked.insert(u)
                && let Some((v, level)) = search.labels.get(&u)?.prev
            {
                let (a, b) = if reverse { (u, v) } else { (v, u) };
                unpack.pending.push((a, b, level));
                let l1 = self.membership[v as usize][1];
                if !primary_l1.contains(&l1) {
                    primary_l1.push(l1);
                }
                u = v;
            }
        }
        unpack.collect(
            self,
            &mut corridor,
            true,
            Some(&mut r0_corridor),
            Some(&mut primary_l1),
        )?;
        let primary_corridor = corridor.clone();

        // Phase 2: near-optimal corridor expansion to cover competing valleys/passes/motorways
        // within a bounded slack of the scalar optimum. Because Stage 2 now runs a fast Phase-2a
        // witness pass on `r0_corridor` first and seeds Phase 2b with `initial_upper_bound = U`,
        // we can afford generous slack across both kinematic and long StdModel routes without
        // blowing up Stage-2 pops.
        if scalar_cost >= 15_000 {
            let primary_tiles = corridor.len();
            let (slack_pct, max_corridor_tiles) = if is_kinematic {
                (8u64, (primary_tiles * 2 + 100).min(600))
            } else if primary_tiles <= 75 {
                (14u64, primary_tiles + 80)
            } else if primary_tiles <= 220 {
                (12u64, (primary_tiles * 5 / 2).min(480))
            } else if primary_tiles <= 350 {
                (10u64, (primary_tiles * 2 + 120).min(640))
            } else {
                (6u64, (primary_tiles + 160).min(800))
            };
            let slack = 2 * (scalar_cost * slack_pct / 100);
            let limit = reduced_cost.saturating_add(slack);
            if !is_kinematic && primary_tiles <= 220 && primary_l1.len() <= 6 {
                let mut view2 = view;
                for &l1 in &primary_l1 {
                    view2.open[1][l1 as usize] = true;
                    let u0 = self.cells[1][l1 as usize].start;
                    let l2 = self.membership[u0 as usize][2];
                    view2.open[2][l2 as usize] = true;
                }
                let mut fwd2 = Search::new(fwd_seeds.iter().copied());
                let mut rev2 = Search::new(rev_seeds.iter().copied());
                let max_extra_pops = 20_000usize;
                let mut extra_pops = 0usize;
                while extra_pops < max_extra_pops {
                    let (Some(df), Some(dr)) = (fwd2.min(), rev2.min()) else {
                        break;
                    };
                    if df + dr > limit {
                        break;
                    }
                    let reverse = df > dr;
                    let own = if reverse { &mut rev2 } else { &mut fwd2 };
                    let Some(Reverse((d, u))) = own.heap.pop() else {
                        break;
                    };
                    pops += 1;
                    extra_pops += 1;
                    let from_potential = potential.at(u);
                    view2.neighbors(u, reverse, |v, w, level| {
                        let diff = potential.at(v) - from_potential;
                        let shift = if reverse { -diff } else { diff };
                        let nd = d
                            + (2 * w)
                                .checked_add_signed(shift)
                                .expect("consistent MLD potential");
                        own.relax(v, nd, u, level);
                    });
                }
                let mut wf2 = FxHashSet::default();
                let mut wr2 = FxHashSet::default();
                let (smaller, larger) = if fwd2.labels.len() <= rev2.labels.len() {
                    (&fwd2.labels, &rev2.labels)
                } else {
                    (&rev2.labels, &fwd2.labels)
                };
                let mut near_meets: Vec<(u64, u32)> = smaller
                    .iter()
                    .filter_map(|(&u, l1)| {
                        let l2 = larger.get(&u)?;
                        let total = l1.dist.saturating_add(l2.dist);
                        (total <= limit).then_some((total, u))
                    })
                    .collect();
                near_meets.sort_unstable();
                for (_, m) in near_meets {
                    if corridor.len() >= max_corridor_tiles {
                        break;
                    }
                    if wf2.contains(&m) && wr2.contains(&m) {
                        continue;
                    }
                    dilate_cross(&mut corridor, tile_of(self.vertices[m as usize].hub));
                    for (search, reverse, walked) in
                        [(&fwd2, false, &mut wf2), (&rev2, true, &mut wr2)]
                    {
                        let mut u = m;
                        while walked.insert(u)
                            && let Some(label) = search.labels.get(&u)
                            && let Some((v, level)) = label.prev
                        {
                            let (a, b) = if reverse { (u, v) } else { (v, u) };
                            unpack.pending.push((a, b, level));
                            u = v;
                        }
                    }
                    let _ = unpack.collect(self, &mut corridor, false, None, None);
                }
            } else {
                let max_extra_pops = (pops * 3).clamp(3_000, 15_000);
                let mut extra_pops = 0usize;
                while extra_pops < max_extra_pops {
                    let (Some(df), Some(dr)) = (fwd.min(), rev.min()) else {
                        break;
                    };
                    if df + dr > limit {
                        break;
                    }
                    let reverse = df > dr;
                    let own = if reverse { &mut rev } else { &mut fwd };
                    let Some(Reverse((d, u))) = own.heap.pop() else {
                        break;
                    };
                    pops += 1;
                    extra_pops += 1;
                    let from_potential = potential.at(u);
                    view.neighbors(u, reverse, |v, w, level| {
                        let diff = potential.at(v) - from_potential;
                        let shift = if reverse { -diff } else { diff };
                        let nd = d
                            + (2 * w)
                                .checked_add_signed(shift)
                                .expect("consistent MLD potential");
                        own.relax(v, nd, u, level);
                    });
                }
                let (smaller, larger) = if fwd.labels.len() <= rev.labels.len() {
                    (&fwd.labels, &rev.labels)
                } else {
                    (&rev.labels, &fwd.labels)
                };
                let mut near_meets: Vec<(u64, u32)> = smaller
                    .iter()
                    .filter_map(|(&u, l1)| {
                        if u == meet {
                            return None;
                        }
                        let l2 = larger.get(&u)?;
                        let total = l1.dist.saturating_add(l2.dist);
                        (total <= limit).then_some((total, u))
                    })
                    .collect();
                near_meets.sort_unstable();
                for (_, m) in near_meets {
                    if corridor.len() >= max_corridor_tiles {
                        break;
                    }
                    if walked_fwd.contains(&m) && walked_rev.contains(&m) {
                        continue;
                    }
                    dilate_cross(&mut corridor, tile_of(self.vertices[m as usize].hub));
                    for (search, reverse, walked) in [
                        (&fwd, false, &mut walked_fwd),
                        (&rev, true, &mut walked_rev),
                    ] {
                        let mut u = m;
                        while walked.insert(u)
                            && let Some(label) = search.labels.get(&u)
                            && let Some((v, level)) = label.prev
                        {
                            let (a, b) = if reverse { (u, v) } else { (v, u) };
                            unpack.pending.push((a, b, level));
                            u = v;
                        }
                    }
                    let _ = unpack.collect(self, &mut corridor, false, None, None);
                }
            }
        }

        let tile_potentials = if dirty_cells == 0 && scalar_cost >= 15_000 {
            self.compute_corridor_tile_potentials(
                &fwd_seeds,
                &rev_seeds,
                &corridor,
                scalar_cost,
                max_slope,
            )
        } else {
            FxHashMap::default()
        };

        Some(MldQueryResult {
            scalar_cost,
            r0_corridor,
            primary_corridor,
            corridor_cells: corridor,
            tile_potentials,
            mld_pops: pops,
            dirty_cells,
        })
    }

    /// Computes the exact maximal `max_slope`-Lipschitz bilinear potential grid at 1/32° tile
    /// corners `(gx, gy)` touching `corridor` (~0.6 ms):
    /// 1. Two corridor-restricted base-graph Dijkstras give exact MLD `fwd`/`bwd` costs per vertex.
    /// 2. Each corner `(gx, gy)` takes the minimum `fwd`/`bwd` over adjacent corridor tiles.
    /// 3. A multi-source Dijkstra Lipschitz lower-envelope pass enforces
    ///    `|f(u) - f(v)| <= max_slope * dist_m(u, v)` across all 8-neighbor corner edges,
    ///    guaranteeing C⁰ continuity across every tile boundary and consistent reduced costs
    ///    for Stage-2 real-kernel Bidirectional A*.
    fn compute_corridor_tile_potentials(
        &self,
        fwd_seeds: &[(u32, u64)],
        rev_seeds: &[(u32, u64)],
        corridor: &FxHashSet<Tile>,
        scalar_cost: u64,
        max_slope: f64,
    ) -> FxHashMap<Tile, i32> {
        let cap = scalar_cost.saturating_mul(2).max(20_000);
        // Collect all 1/32° grid corners touching any tile in `corridor`.
        let mut corners: FxHashSet<Tile> =
            FxHashSet::with_capacity_and_hasher(corridor.len() * 2, Default::default());
        let mut sum_lat: i64 = 0;
        for &(tx, ty) in corridor {
            sum_lat += i64::from(ty) * i64::from(TILE_SIZE) + i64::from(TILE_SIZE / 2);
            corners.insert((tx, ty));
            corners.insert((tx + 1, ty));
            corners.insert((tx, ty + 1));
            corners.insert((tx + 1, ty + 1));
        }
        if corners.is_empty() {
            return FxHashMap::default();
        }
        let mean_lat = (sum_lat / corridor.len().max(1) as i64) as i32;
        let [kx, ky] = lon_lat_to_meter_scales(mean_lat);
        let dx_m = f64::from(TILE_SIZE) * kx;
        let dy_m = f64::from(TILE_SIZE) * ky;
        let diag_m = (dx_m * dx_m + dy_m * dy_m).sqrt();
        let w_x = (max_slope * dx_m).floor().max(1.0) as u64;
        let w_y = (max_slope * dy_m).floor().max(1.0) as u64;
        let w_d = (max_slope * diag_m).floor().max(1.0) as u64;

        let run_dir = |graph: &Graph, seeds: &[(u32, u64)]| -> FxHashMap<Tile, u64> {
            let mut dist: FxHashMap<u32, u64> = FxHashMap::default();
            let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
            for &(u, d) in seeds {
                if d <= cap {
                    let e = dist.entry(u).or_insert(u64::MAX);
                    if d < *e {
                        *e = d;
                        heap.push(Reverse((d, u)));
                    }
                }
            }
            while let Some(Reverse((d, u))) = heap.pop() {
                if dist.get(&u).copied().unwrap_or(u64::MAX) < d {
                    continue;
                }
                graph.visit_neighbors(u, |v, w| {
                    if !corridor.contains(&tile_of(self.vertices[v as usize].hub)) {
                        return;
                    }
                    let nd = d.saturating_add(u64::from(w));
                    if nd > cap {
                        return;
                    }
                    let e = dist.entry(v).or_insert(u64::MAX);
                    if nd < *e {
                        *e = nd;
                        heap.push(Reverse((nd, v)));
                    }
                });
            }
            // Seed each grid corner from the nearest MLD vertex values in adjacent tiles,
            // then run the exact multi-source Lipschitz lower-envelope Dijkstra on 8-neighbors.
            let mut corner_d: FxHashMap<Tile, u64> =
                FxHashMap::with_capacity_and_hasher(corners.len(), Default::default());
            for (u, d) in dist {
                let p = self.vertices[u as usize].hub;
                let tx = p.ilon.rem_euclid(WORLD) / TILE_SIZE;
                let ty = p.ilat.clamp(0, LAT_LIMIT - 1) / TILE_SIZE;
                // Round to nearest corner of tile (tx, ty) for sub-tile alignment.
                let cx = tx + i32::from((p.ilon.rem_euclid(WORLD) % TILE_SIZE) >= TILE_SIZE / 2);
                let cy =
                    ty + i32::from((p.ilat.clamp(0, LAT_LIMIT - 1) % TILE_SIZE) >= TILE_SIZE / 2);
                let e = corner_d.entry((cx, cy)).or_insert(u64::MAX);
                if d < *e {
                    *e = d;
                }
            }
            let mut c_heap: BinaryHeap<Reverse<(u64, Tile)>> =
                BinaryHeap::with_capacity(corner_d.len());
            for (&c, &d) in &corner_d {
                c_heap.push(Reverse((d, c)));
            }
            const DIRS: [(i32, i32, u8); 8] = [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 1),
                (0, 1, 1),
                (-1, -1, 2),
                (1, -1, 2),
                (-1, 1, 2),
                (1, 1, 2),
            ];
            while let Some(Reverse((d, (gx, gy)))) = c_heap.pop() {
                if corner_d.get(&(gx, gy)).copied().unwrap_or(u64::MAX) < d {
                    continue;
                }
                for (dx, dy, kind) in DIRS {
                    let nb = (gx + dx, gy + dy);
                    if !corners.contains(&nb) {
                        continue;
                    }
                    let step = match kind {
                        0 => w_x,
                        1 => w_y,
                        _ => w_d,
                    };
                    let nd = d.saturating_add(step);
                    let e = corner_d.entry(nb).or_insert(u64::MAX);
                    if nd < *e {
                        *e = nd;
                        c_heap.push(Reverse((nd, nb)));
                    }
                }
            }
            corner_d
        };

        let c_fwd = run_dir(&self.forward, fwd_seeds);
        let c_bwd = run_dir(&self.backward, rev_seeds);
        let mut out = FxHashMap::with_capacity_and_hasher(corners.len(), Default::default());
        for &c in &corners {
            if let (Some(&f), Some(&b)) = (c_fwd.get(&c), c_bwd.get(&c)) {
                let p = (0.5 * (b as f64 - f as f64)).round();
                if p.is_finite() {
                    out.insert(
                        c,
                        p.clamp(f64::from(-i32::MAX + 1), f64::from(i32::MAX - 1)) as i32,
                    );
                }
            }
        }
        out
    }

    // Collect deduplicated seed vertices with their initial access cost.
    // Exact hub matches seed only that vertex (preserving exact graph queries), while
    // real OSM road nodes seed all allowed connected vertices in the tile (or neighboring
    // tiles if empty) so an endpoint never gets trapped on an isolated one-way component.
    fn collect_seeds(
        &self,
        coords: [RawCoord; 2],
        reverse: bool,
        allowed: &impl Fn(u32) -> bool,
    ) -> SmallVec<[(u32, u64); 16]> {
        let mut out: SmallVec<[(u32, u64); 16]> = SmallVec::new();
        let mut push = |u: u32, cost: u64| {
            if let Some(existing) = out.iter_mut().find(|(id, _)| *id == u) {
                if cost < existing.1 {
                    existing.1 = cost;
                }
            } else {
                out.push((u, cost));
            }
        };
        let has_edge = |u: u32| {
            if reverse {
                self.backward.degree(u) > 0
            } else {
                self.forward.degree(u) > 0
            }
        };
        for coord in coords {
            let tile = tile_of(coord);
            if let Some(&(a, b)) = self.tiles.get(&tile) {
                if let Some(exact) = (a..b).find(|&u| self.vertices[u as usize].hub == coord) {
                    if allowed(exact) {
                        push(exact, 0);
                    }
                    continue;
                }
                let mut added = false;
                for u in a..b {
                    if allowed(u) && has_edge(u) {
                        let span = coord_span(coord, self.vertices[u as usize].hub);
                        let cost = span * self.cost_per_coord / DISTANCE_SCALE;
                        push(u, cost);
                        added = true;
                    }
                }
                if added {
                    continue;
                }
            }
            // Fallback: check the 8 neighboring tiles if this tile has no usable MLD vertex.
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let ny = tile.1 + dy;
                    if !(0..LAT_LIMIT / TILE_SIZE).contains(&ny) {
                        continue;
                    }
                    let nt = ((tile.0 + dx).rem_euclid(WORLD / TILE_SIZE), ny);
                    if let Some(&(a, b)) = self.tiles.get(&nt) {
                        for u in a..b {
                            if allowed(u) && has_edge(u) {
                                let span = coord_span(coord, self.vertices[u as usize].hub);
                                let cost = span * self.cost_per_coord / DISTANCE_SCALE;
                                push(u, cost);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(FORMAT)?;
        put(w, self.vertices.len() as u32)?;
        let mut previous = RawCoord::default();
        for v in &self.vertices {
            put_var(w, encode_delta(v.hub.ilon - previous.ilon))?;
            put_var(w, encode_delta(v.hub.ilat - previous.ilat))?;
            previous = v.hub;
        }
        let specialized = self
            .vertices
            .iter()
            .enumerate()
            .filter(|(_, v)| v.bounds != Bounds::tile(tile_of(v.hub)));
        put(w, specialized.clone().count() as u32)?;
        for (u, v) in specialized {
            put(w, u as u32)?;
            put_bounds(w, v.bounds)?;
        }
        write_graph(w, &self.forward)?;
        let mut arcs: Vec<_> = self.arc_bounds.iter().collect();
        arcs.sort_unstable_by_key(|&(&id, _)| id);
        put(w, arcs.len() as u32)?;
        for (&(a, b), &bounds) in arcs {
            put(w, a)?;
            put(w, b)?;
            put_bounds(w, bounds)?;
        }
        for cells in &self.cells {
            put(w, cells.len() as u32)?;
            for cell in cells {
                put(w, cell.end)?;
            }
        }
        for cells in &self.cells {
            for cell in cells {
                w.write_all(&[u8::from(cell.matrix.is_some())])?;
                if let Some(matrix) = &cell.matrix {
                    write_compact_graph(w, &matrix.forward)?;
                }
            }
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut magic = [0; 4];
        r.read_exact(&mut magic)?;
        if &magic != FORMAT {
            // Previous releases could serialize an empty placeholder.
            if magic == [0; 4] {
                let mut rest = [0; 13];
                r.read_exact(&mut rest)?;
                if rest == [0; 13] {
                    return Ok(Self::layout(
                        Vec::new(),
                        Graph::new(0, []),
                        FxHashMap::default(),
                        Default::default(),
                    ));
                }
            }
            return Err(invalid("unsupported MLD format"));
        }
        let n = get(r)?;
        let mut vertices = Vec::new();
        let mut previous = RawCoord::default();
        for _ in 0..n {
            let x = decode_delta(r, previous.ilon)?;
            let y = decode_delta(r, previous.ilat)?;
            let hub = RawCoord::new(x, y);
            previous = hub;
            if !Bounds::point(hub).valid() {
                return Err(invalid("invalid vertex coordinate"));
            }
            vertices.push(Vertex::new(hub));
        }
        let specialized = get(r)?;
        if specialized > n {
            return Err(invalid("too many vertex bounds"));
        }
        for _ in 0..specialized {
            let u = get(r)? as usize;
            let bounds = get_bounds(r)?;
            let v = vertices
                .get_mut(u)
                .ok_or_else(|| invalid("invalid vertex ID"))?;
            let ordinary = Bounds::tile(tile_of(v.hub));
            if v.bounds != ordinary || bounds.union(ordinary) != bounds {
                return Err(invalid("invalid vertex bounds"));
            }
            v.bounds = bounds;
        }
        let forward = read_graph(r, n, u32::MAX as usize)?;
        let mut arc_bounds = FxHashMap::default();
        let exceptional = get(r)?;
        if exceptional as usize > forward.num_arcs() {
            return Err(invalid("too many arc bounds"));
        }
        for _ in 0..exceptional {
            let a = get(r)?;
            let b = get(r)?;
            let bounds = get_bounds(r)?;
            if a >= n
                || !forward.has_arc(a, b)
                || arc_bounds.insert((a, b), bounds).is_some()
                || bounds
                    .union(vertices[a as usize].bounds)
                    .union(vertices[b as usize].bounds)
                    != bounds
            {
                return Err(invalid("invalid arc bounds"));
            }
        }
        let mut ends: [Vec<u32>; LEVELS] = Default::default();
        for level in 0..LEVELS {
            let count = get(r)?;
            if count > n {
                return Err(invalid("too many cells"));
            }
            let mut prev = 0;
            for _ in 0..count {
                let end = get(r)?;
                if end <= prev
                    || end > n
                    || (level > 0 && ends[level - 1].binary_search(&end).is_err())
                {
                    return Err(invalid("invalid partition"));
                }
                ends[level].push(end);
                prev = end;
            }
            if prev != n {
                return Err(invalid("incomplete partition"));
            }
        }
        for &end in ends[0].iter().take(ends[0].len().saturating_sub(1)) {
            let end = end as usize;
            if tile_of(vertices[end - 1].hub) == tile_of(vertices[end].hub) {
                return Err(invalid("partition splits a tile"));
            }
        }
        let mut seen = FxHashSet::default();
        for group in vertices.chunk_by(|a, b| tile_of(a.hub) == tile_of(b.hub)) {
            if !seen.insert(tile_of(group[0].hub)) {
                return Err(invalid("noncontiguous tile vertices"));
            }
        }
        let mut this = Self::layout(vertices, forward, arc_bounds, ends);
        for level in 0..LEVELS {
            for id in 0..this.cells[level].len() {
                let cell = &this.cells[level][id];
                let mut tag = [0; 1];
                r.read_exact(&mut tag)?;
                if tag == [0] {
                    continue;
                }
                if tag != [1]
                    || !this.children_customized(level, cell)
                    || cell.portals.len() > usize::from(u16::MAX)
                {
                    return Err(invalid("invalid matrix or uncustomized children"));
                }
                let remaining = MATRIX_BUDGET - this.total_matrix_entries as usize;
                let graph = read_graph(
                    r,
                    cell.portals.len() as u32,
                    remaining.min(MATRIX_CELL_LIMIT),
                )?;
                if graph.edges().any(|(u, v, w)| {
                    let p = this.vertices[cell.portals.get(u as usize) as usize].hub;
                    let q = this.vertices[cell.portals.get(v as usize) as usize].hub;
                    coord_span(p, q) * this.cost_per_coord > u64::from(w) * DISTANCE_SCALE
                }) {
                    return Err(invalid("invalid shortcut geometry bound"));
                }
                this.total_matrix_entries += graph.num_arcs() as u64;
                this.cells[level][id].matrix = Some(Shortcuts::new(graph));
            }
        }
        Ok(this)
    }

    /// Serializes compact metadata into `meta` and zero-copy flat little-endian arrays
    /// (base forward/backward CSR, cell portals, and forward/backward shortcut matrices)
    /// into `blob` for `BFIDX002` `mmap` demand paging.
    pub fn write_mmap_parts(&self, meta: &mut Vec<u8>, blob: &mut Vec<u8>) -> io::Result<()> {
        meta.write_all(MMAP_FORMAT)?;
        put(meta, self.vertices.len() as u32)?;
        put(meta, self.num_cut_arcs)?;
        put_u64(meta, self.total_matrix_entries)?;
        put_u64(meta, self.cost_per_coord)?;

        let mut previous = RawCoord::default();
        for v in &self.vertices {
            put_var(meta, encode_delta(v.hub.ilon - previous.ilon))?;
            put_var(meta, encode_delta(v.hub.ilat - previous.ilat))?;
            previous = v.hub;
        }
        let specialized: Vec<(u32, Bounds)> = self
            .vertices
            .iter()
            .enumerate()
            .filter_map(|(u, v)| {
                (v.bounds != Bounds::tile(tile_of(v.hub))).then_some((u as u32, v.bounds))
            })
            .collect();
        put(meta, specialized.len() as u32)?;
        for (u, bounds) in specialized {
            put(meta, u)?;
            put_bounds(meta, bounds)?;
        }

        self.forward.write_mmap_parts(meta, blob)?;
        self.backward.write_mmap_parts(meta, blob)?;

        let mut arcs: Vec<_> = self.arc_bounds.iter().collect();
        arcs.sort_unstable_by_key(|&(&id, _)| id);
        put(meta, arcs.len() as u32)?;
        for (&(a, b), &bounds) in arcs {
            put(meta, a)?;
            put(meta, b)?;
            put_bounds(meta, bounds)?;
        }

        for cells in &self.cells {
            put(meta, cells.len() as u32)?;
            for cell in cells {
                put(meta, cell.start)?;
                put(meta, cell.end)?;
                put_bounds(meta, cell.bounds)?;
                let (p_pos, p_len) = cell.portals.append_le_bytes(blob);
                put_u64(meta, p_pos as u64)?;
                put(meta, p_len as u32)?;
                meta.write_all(&[u8::from(cell.matrix.is_some())])?;
                if let Some(matrix) = &cell.matrix {
                    matrix.forward.write_mmap_parts(meta, blob)?;
                    matrix.backward.write_mmap_parts(meta, blob)?;
                }
            }
        }
        Ok(())
    }

    /// Loads an `MLD4` index from `meta` with zero-copy `Arc<Mmap>` slices into `blob`.
    /// Validates all slice bounds, partition ranges, and CSR offsets without heap-decoding
    /// the ~50–60 MiB of base arcs, portals, or shortcut matrices.
    pub fn from_mmap(
        meta: &mut &[u8],
        mmap: Arc<Mmap>,
        blob_offset: usize,
        blob_len: usize,
    ) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        meta.read_exact(&mut magic)?;
        if &magic != MMAP_FORMAT {
            return Err(invalid("unsupported MLD mmap format"));
        }
        let n = get(meta)?;
        let num_cut_arcs = get(meta)?;
        let total_matrix_entries = get_u64(meta)?;
        let cost_per_coord = get_u64(meta)?;

        let mut vertices = Vec::with_capacity(n as usize);
        let mut previous = RawCoord::default();
        for _ in 0..n {
            let x = decode_delta(meta, previous.ilon)?;
            let y = decode_delta(meta, previous.ilat)?;
            let hub = RawCoord::new(x, y);
            previous = hub;
            if !Bounds::point(hub).valid() {
                return Err(invalid("invalid vertex coordinate"));
            }
            vertices.push(Vertex::new(hub));
        }
        let specialized = get(meta)?;
        if specialized > n {
            return Err(invalid("too many vertex bounds"));
        }
        for _ in 0..specialized {
            let u = get(meta)? as usize;
            let bounds = get_bounds(meta)?;
            let v = vertices
                .get_mut(u)
                .ok_or_else(|| invalid("invalid vertex ID"))?;
            v.bounds = bounds;
        }

        let forward = Graph::from_mmap(meta, &mmap, blob_offset, blob_len, n as usize)?;
        let backward = Graph::from_mmap(meta, &mmap, blob_offset, blob_len, n as usize)?;

        let exceptional = get(meta)?;
        if exceptional as usize > forward.num_arcs() {
            return Err(invalid("too many arc bounds"));
        }
        let mut arc_bounds =
            FxHashMap::with_capacity_and_hasher(exceptional as usize, Default::default());
        for _ in 0..exceptional {
            let a = get(meta)?;
            let b = get(meta)?;
            let bounds = get_bounds(meta)?;
            if a >= n || b >= n {
                return Err(invalid("invalid arc bounds vertex"));
            }
            arc_bounds.insert((a, b), bounds);
        }

        let mut cells: [Vec<Cell>; LEVELS] = Default::default();
        for level_cells in &mut cells {
            let count = get(meta)?;
            if count > n {
                return Err(invalid("too many cells"));
            }
            level_cells.reserve(count as usize);
            let mut prev = 0u32;
            for _ in 0..count {
                let start = get(meta)?;
                let end = get(meta)?;
                if start != prev || end <= start || end > n {
                    return Err(invalid("invalid mmap cell range"));
                }
                prev = end;
                let bounds = get_bounds(meta)?;
                let p_pos = get_u64(meta)? as usize;
                let p_len = get(meta)? as usize;
                if p_pos.saturating_add(p_len * 4) > blob_len {
                    return Err(invalid("mmap cell portals out of bounds"));
                }
                let portals = U32Slice::from_mmap(Arc::clone(&mmap), blob_offset + p_pos, p_len)?;
                let mut tag = [0u8; 1];
                meta.read_exact(&mut tag)?;
                let matrix = match tag[0] {
                    0 => None,
                    1 => {
                        let fwd =
                            CompactGraph::from_mmap(meta, &mmap, blob_offset, blob_len, p_len)?;
                        let bwd =
                            CompactGraph::from_mmap(meta, &mmap, blob_offset, blob_len, p_len)?;
                        Some(Shortcuts {
                            forward: fwd,
                            backward: bwd,
                        })
                    }
                    _ => return Err(invalid("invalid mmap matrix tag")),
                };
                level_cells.push(Cell {
                    start,
                    end,
                    bounds,
                    portals,
                    matrix,
                });
            }
            if prev != n {
                return Err(invalid("incomplete mmap partition"));
            }
        }

        let mut membership = vec![[0u32; LEVELS]; n as usize];
        for (level, level_cells) in cells.iter().enumerate() {
            for (i, cell) in level_cells.iter().enumerate() {
                for entry in &mut membership[cell.start as usize..cell.end as usize] {
                    entry[level] = i as u32;
                }
            }
        }
        let mut tiles = FxHashMap::default();
        for (u, v) in vertices.iter().enumerate() {
            tiles
                .entry(tile_of(v.hub))
                .and_modify(|range: &mut (u32, u32)| range.1 = u as u32 + 1)
                .or_insert((u as u32, u as u32 + 1));
        }
        let num_leaves = cells[0].len() as u32;
        Ok(Self {
            num_levels: LEVELS as u8,
            num_leaves,
            num_cut_arcs,
            total_matrix_entries,
            vertices,
            forward,
            backward,
            arc_bounds,
            cells,
            membership,
            tiles,
            cost_per_coord,
        })
    }
}

// Each directed base arc costs at least its Chebyshev span times the
// global scale, so the endpoint distances are consistent on shortcuts too.
// The difference of the two bounds is a balanced bidirectional potential.
struct Potential<'a> {
    index: &'a MldIndex,
    from: [RawCoord; 2],
    to: [RawCoord; 2],
}

impl Potential<'_> {
    fn at(&self, u: u32) -> i64 {
        let p = self.index.vertices[u as usize].hub;
        let distance = |ends: &[RawCoord; 2]| {
            let span = coord_span(p, ends[0]).min(coord_span(p, ends[1]));
            (span * self.index.cost_per_coord / DISTANCE_SCALE) as i64
        };
        distance(&self.to) - distance(&self.from)
    }
}

fn coord_span(a: RawCoord, b: RawCoord) -> u64 {
    u64::from(a.ilon.abs_diff(b.ilon).max(a.ilat.abs_diff(b.ilat)))
}

struct QueryView<'a> {
    index: &'a MldIndex,
    open: [Vec<bool>; LEVELS],
    nogos: Vec<(Bounds, &'a NogoArea)>,
}

impl QueryView<'_> {
    fn closed_cell(&self, u: u32) -> Option<(usize, u32)> {
        let ids = self.index.membership[u as usize];
        (0..LEVELS).rev().find_map(|level| {
            let id = ids[level];
            (!self.open[level][id as usize]
                && self.index.cells[level][id as usize].matrix.is_some())
            .then_some((level, id))
        })
    }

    fn neighbors(&self, u: u32, reverse: bool, mut visit: impl FnMut(u32, u64, usize)) {
        let closed = self.closed_cell(u);
        let adj = if reverse {
            &self.index.backward
        } else {
            &self.index.forward
        };
        adj.visit_neighbors(u, |v, w| {
            if closed.is_some_and(|(level, id)| self.index.membership[v as usize][level] == id) {
                return;
            }
            if let Some(cost) = self.arc_cost(u, v, w, reverse) {
                visit(v, cost, 0);
            }
        });
        if let Some((level, id)) = closed {
            self.index.matrix_neighbors(level, id, u, reverse, |v, w| {
                visit(v, u64::from(w), level + 1)
            });
        }
    }

    fn arc_cost(&self, u: u32, v: u32, w: u32, reverse: bool) -> Option<u64> {
        if self.nogos.is_empty() {
            return Some(u64::from(w));
        }
        let a = self.index.vertices[u as usize];
        let b = self.index.vertices[v as usize];
        let key = if reverse { (v, u) } else { (u, v) };
        let bounds = self
            .index
            .arc_bounds
            .get(&key)
            .copied()
            .unwrap_or_else(|| a.bounds.union(b.bounds));
        let mut cost = u64::from(w);
        for &(nogo_bounds, nogo) in &self.nogos {
            if bounds.intersects(nogo_bounds) {
                let weight = nogo.weight?;
                let penalty = if nogo.polygon.as_ref().is_some_and(|p| !p.closed) {
                    weight
                } else {
                    let [kx, ky] = lon_lat_to_meter_scales((a.hub.ilat + b.hub.ilat) / 2);
                    let dx = nogo_bounds.hi.ilon.min(bounds.hi.ilon)
                        - nogo_bounds.lo.ilon.max(bounds.lo.ilon);
                    let dy = nogo_bounds.hi.ilat.min(bounds.hi.ilat)
                        - nogo_bounds.lo.ilat.max(bounds.lo.ilat);
                    let meters = (f64::from(dx) * kx).hypot(f64::from(dy) * ky).max(1.0);
                    weight * meters
                };
                cost += penalty.ceil().clamp(0.0, f64::from(INF)) as u64;
            }
        }
        Some(cost)
    }
}

fn dilate(corridor: &mut FxHashSet<Tile>, (x, y): Tile) {
    for dy in -1..=1 {
        for dx in -1..=1 {
            let ny = y + dy;
            if (0..LAT_LIMIT / TILE_SIZE).contains(&ny) {
                corridor.insert(((x + dx).rem_euclid(WORLD / TILE_SIZE), ny));
            }
        }
    }
}

fn dilate_cross(corridor: &mut FxHashSet<Tile>, (x, y): Tile) {
    for (dx, dy) in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] {
        let ny = y + dy;
        if (0..LAT_LIMIT / TILE_SIZE).contains(&ny) {
            corridor.insert(((x + dx).rem_euclid(WORLD / TILE_SIZE), ny));
        }
    }
}

#[derive(Default)]
struct Unpack {
    pending: Vec<(u32, u32, usize)>,
    expanded: FxHashSet<(u32, u32, usize)>,
    labels: Vec<Label>,
    heap: Heap,
    reached: Vec<usize>,
}

impl Unpack {
    fn collect(
        &mut self,
        index: &MldIndex,
        corridor: &mut FxHashSet<Tile>,
        full_dilate: bool,
        mut r0: Option<&mut FxHashSet<Tile>>,
        mut record_l1: Option<&mut SmallVec<[u32; 16]>>,
    ) -> Option<()> {
        while let Some((from, to, level)) = self.pending.pop() {
            if !self.expanded.insert((from, to, level)) {
                continue;
            }
            if level == 0 {
                if let Some(l1s) = record_l1.as_deref_mut() {
                    for u in [from, to] {
                        let l1 = index.membership[u as usize][1];
                        if !l1s.contains(&l1) {
                            l1s.push(l1);
                        }
                    }
                }
                let t0 = tile_of(index.vertices[from as usize].hub);
                let t1 = tile_of(index.vertices[to as usize].hub);
                if let Some(r0_set) = r0.as_deref_mut() {
                    r0_set.insert(t0);
                    r0_set.insert(t1);
                }
                if full_dilate {
                    dilate(corridor, t0);
                    dilate(corridor, t1);
                } else {
                    dilate_cross(corridor, t0);
                    dilate_cross(corridor, t1);
                }
                if let Some(&bounds) = index.arc_bounds.get(&(from, to)) {
                    let (x0, y0) = tile_of(bounds.lo);
                    let (x1, y1) = tile_of(bounds.hi);
                    if x1 >= x0 && y1 >= y0 && (x1 - x0) <= 8 && (y1 - y0) <= 8 {
                        for ty in y0..=y1 {
                            for tx in x0..=x1 {
                                corridor.insert((tx, ty));
                                if let Some(r0_set) = r0.as_deref_mut() {
                                    r0_set.insert((tx, ty));
                                }
                            }
                        }
                    }
                }
            } else {
                self.expand(index, from, to, level - 1)?;
            }
        }
        Some(())
    }

    fn expand(&mut self, index: &MldIndex, from: u32, to: u32, level: usize) -> Option<()> {
        let id = index.membership[from as usize][level];
        let cell = &index.cells[level][id as usize];
        let local = |u| (u - cell.start) as usize;
        let size = (cell.end - cell.start) as usize;
        if self.labels.len() < size {
            self.labels.resize(size, Label::UNREACHED);
        }
        self.labels[local(from)] = Label {
            dist: 0,
            prev: None,
        };
        self.reached.push(local(from));
        self.heap.push(Reverse((0, from)));
        while let Some(Reverse((d, u))) = self.heap.pop() {
            if d != self.labels[local(u)].dist {
                continue;
            }
            if u == to {
                let mut v = to;
                while let Some((p, child)) = self.labels[local(v)].prev {
                    self.pending.push((p, v, child));
                    v = p;
                }
                self.heap.clear();
                for v in self.reached.drain(..) {
                    self.labels[v] = Label::UNREACHED;
                }
                return Some(());
            }
            index.cell_neighbors(level, cell, u, |v, w, l| {
                let label = &mut self.labels[local(v)];
                let nd = d + u64::from(w);
                if nd < label.dist {
                    if label.dist == u64::MAX {
                        self.reached.push(local(v));
                    }
                    *label = Label {
                        dist: nd,
                        prev: Some((u, l)),
                    };
                    self.heap.push(Reverse((nd, v)));
                }
            });
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Label {
    dist: u64,
    prev: Option<(u32, usize)>,
}

impl Label {
    const UNREACHED: Self = Self {
        dist: u64::MAX,
        prev: None,
    };
}

struct Search {
    labels: FxHashMap<u32, Label>,
    heap: Heap,
}

impl Search {
    fn new(seeds: impl IntoIterator<Item = (u32, u64)>) -> Self {
        let mut labels = FxHashMap::default();
        let mut heap = Heap::new();
        for (u, dist) in seeds {
            if labels.insert(u, Label { dist, prev: None }).is_none() {
                heap.push(Reverse((dist, u)));
            }
        }
        Self { labels, heap }
    }

    fn min(&mut self) -> Option<u64> {
        while let Some(&Reverse((d, u))) = self.heap.peek() {
            if d == self.labels[&u].dist {
                return Some(d);
            }
            self.heap.pop();
        }
        None
    }

    fn relax(&mut self, u: u32, d: u64, parent: u32, level: usize) -> bool {
        let label = self.labels.entry(u).or_insert(Label::UNREACHED);
        if d >= label.dist {
            return false;
        }
        *label = Label {
            dist: d,
            prev: Some((parent, level)),
        };
        self.heap.push(Reverse((d, u)));
        true
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn get(r: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    r.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn put(w: &mut impl Write, n: u32) -> io::Result<()> {
    w.write_all(&n.to_le_bytes())
}

fn get_coord(r: &mut impl Read) -> io::Result<RawCoord> {
    Ok(RawCoord::new(get(r)? as i32, get(r)? as i32))
}

fn put_coord(w: &mut impl Write, p: RawCoord) -> io::Result<()> {
    put(w, p.ilon as u32)?;
    put(w, p.ilat as u32)
}

fn get_bounds(r: &mut impl Read) -> io::Result<Bounds> {
    let bounds = Bounds {
        lo: get_coord(r)?,
        hi: get_coord(r)?,
    };
    if bounds.valid() {
        Ok(bounds)
    } else {
        Err(invalid("invalid geographic bounds"))
    }
}

fn put_bounds(w: &mut impl Write, bounds: Bounds) -> io::Result<()> {
    put_coord(w, bounds.lo)?;
    put_coord(w, bounds.hi)
}

fn prune_local_dead_ends(vertices: &mut Vec<Vertex>, arcs: &mut Vec<BuildArc>) {
    let n = vertices.len();
    let mut cross = vec![false; n];
    let mut out = vec![0u32; n];
    let mut incoming = vec![0u32; n];
    let mut next_out = vec![INF; n];
    let mut next_in = vec![INF; n];
    let mut links = Vec::with_capacity(arcs.len());
    for (i, a) in arcs.iter().enumerate() {
        let u = a.from as usize;
        let v = a.to as usize;
        if tile_of(vertices[u].hub) != tile_of(vertices[v].hub) {
            cross[u] = true;
            cross[v] = true;
        }
        out[u] += 1;
        incoming[v] += 1;
        links.push((next_out[u], next_in[v]));
        next_out[u] = i as u32;
        next_in[v] = i as u32;
    }
    let mut removed = vec![false; n];
    let mut dead: Vec<_> = (0..n)
        .filter(|&u| !cross[u] && (out[u] == 0 || incoming[u] == 0))
        .collect();
    while let Some(u) = dead.pop() {
        if removed[u] {
            continue;
        }
        removed[u] = true;
        let mut i = next_out[u];
        while i != INF {
            let v = arcs[i as usize].to as usize;
            incoming[v] -= 1;
            if incoming[v] == 0 && !cross[v] && !removed[v] {
                dead.push(v);
            }
            i = links[i as usize].0;
        }
        let mut i = next_in[u];
        while i != INF {
            let v = arcs[i as usize].from as usize;
            out[v] -= 1;
            if out[v] == 0 && !cross[v] && !removed[v] {
                dead.push(v);
            }
            i = links[i as usize].1;
        }
    }
    let ids = compact_vertices(vertices, &removed);
    arcs.retain_mut(|a| {
        let u = ids[a.from as usize];
        let v = ids[a.to as usize];
        a.from = u;
        a.to = v;
        u != INF && v != INF
    });
}

// A degree-one connector within a tile has no routing choices. Fold its
// incident arcs together without removing any inter-tile portal.
fn contract_local_chains(vertices: &mut Vec<Vertex>, arcs: &mut Vec<BuildArc>) {
    let n = vertices.len();
    let mut id = vec![INF; n];
    let mut incoming = vec![0u32; n];
    let mut outgoing = vec![0u32; n];
    let mut anchored = vec![false; n];
    for (i, a) in arcs.iter().enumerate() {
        let u = a.from as usize;
        let v = a.to as usize;
        if tile_of(vertices[u].hub) != tile_of(vertices[v].hub) {
            anchored[u] = true;
            anchored[v] = true;
        }
        outgoing[u] += 1;
        incoming[v] += 1;
        id[u] = i as u32;
    }
    let mut removable: Vec<_> = (0..n)
        .map(|u| !anchored[u] && incoming[u] == 1 && outgoing[u] == 1)
        .collect();
    let mut consumed = vec![false; arcs.len()];
    let mut result = Vec::new();
    for (i, &first) in arcs.iter().enumerate() {
        if removable[first.from as usize] || consumed[i] {
            continue;
        }
        let mut a = first;
        while removable[a.to as usize] {
            let connector = a.to as usize;
            let next_id = id[connector] as usize;
            let next = arcs[next_id];
            consumed[next_id] = true;
            if let Some(cost) = a.cost.checked_add(next.cost).filter(|&w| w < INF) {
                a.to = next.to;
                a.cost = cost;
                a.bounds = a
                    .bounds
                    .union(next.bounds)
                    .union(vertices[connector].bounds);
            } else {
                // Keep this connector when its merged cost cannot fit.
                removable[connector] = false;
                result.push(a);
                a = next;
            }
        }
        if a.from != a.to {
            result.push(a);
        }
    }
    let ids = compact_vertices(vertices, &removable);
    for a in &mut result {
        a.from = ids[a.from as usize];
        a.to = ids[a.to as usize];
    }
    *arcs = result;
}

fn compact_vertices(vertices: &mut Vec<Vertex>, removed: &[bool]) -> Vec<u32> {
    let mut ids = vec![INF; vertices.len()];
    let mut original = 0;
    let mut id = 0;
    vertices.retain(|_| {
        let keep = !removed[original];
        if keep {
            ids[original] = id;
            id += 1;
        }
        original += 1;
        keep
    });
    ids
}

fn encode_delta(delta: i32) -> u32 {
    ((delta << 1) ^ (delta >> 31)) as u32
}

fn decode_delta(r: &mut impl Read, previous: i32) -> io::Result<i32> {
    let n = get_var(r)?;
    let delta = (n >> 1) as i32 ^ -(n as i32 & 1);
    previous
        .checked_add(delta)
        .ok_or_else(|| invalid("invalid coordinate delta"))
}

fn write_graph(w: &mut impl Write, graph: &Graph) -> io::Result<()> {
    for u in 0..graph.offsets.len().saturating_sub(1) as u32 {
        let deg = graph.degree(u);
        put_var(w, deg as u32)?;
        let mut previous = 0;
        let lo = graph.offsets.get(u as usize) as usize;
        let hi = graph.offsets.get(u as usize + 1) as usize;
        for i in lo..hi {
            let v = graph.targets.get(i);
            let cost = graph.costs.get(i);
            put_var(w, v - previous)?;
            put_var(w, cost)?;
            previous = v;
        }
    }
    Ok(())
}

fn write_compact_graph(w: &mut impl Write, graph: &CompactGraph) -> io::Result<()> {
    for u in 0..graph.offsets.len().saturating_sub(1) {
        let lo = graph.offsets.get(u) as usize;
        let hi = graph.offsets.get(u + 1) as usize;
        put_var(w, (hi - lo) as u32)?;
        let mut previous = 0u32;
        for i in lo..hi {
            let v = u32::from(graph.targets.get(i));
            let cost = graph.costs.get(i);
            put_var(w, v - previous)?;
            put_var(w, cost)?;
            previous = v;
        }
    }
    Ok(())
}

fn read_graph(r: &mut impl Read, n: u32, limit: usize) -> io::Result<Graph> {
    let mut offsets = Vec::with_capacity(n as usize + 1);
    offsets.push(0);
    let mut targets = Vec::new();
    let mut costs = Vec::new();
    for u in 0..n {
        let degree = get_var(r)?;
        if degree >= n || degree as usize > limit - targets.len() {
            return Err(invalid("invalid vertex degree"));
        }
        let mut v = 0u32;
        for i in 0..degree {
            let delta = get_var(r)?;
            v = v
                .checked_add(delta)
                .ok_or_else(|| invalid("invalid arc target"))?;
            let cost = get_var(r)?;
            if v >= n || v == u || (i != 0 && delta == 0) || !(1..INF).contains(&cost) {
                return Err(invalid("invalid directed arc"));
            }
            targets.push(v);
            costs.push(cost);
        }
        offsets.push(targets.len() as u32);
    }
    Ok(Graph {
        offsets: U32Slice::from_vec(offsets),
        targets: U32Slice::from_vec(targets),
        costs: U32Slice::from_vec(costs),
    })
}

fn put_u64(w: &mut impl Write, value: u64) -> io::Result<()> {
    w.write_all(&value.to_le_bytes())
}

fn get_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0u8; 8];
    r.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn put_var(w: &mut impl Write, mut n: u32) -> io::Result<()> {
    let mut bytes = [0; 5];
    let mut len = 0;
    while n >= 128 {
        bytes[len] = n as u8 | 128;
        n >>= 7;
        len += 1;
    }
    bytes[len] = n as u8;
    w.write_all(&bytes[..=len])
}

fn get_var(r: &mut impl Read) -> io::Result<u32> {
    let mut value = 0;
    let mut byte = [0];
    for shift in (0..=28).step_by(7) {
        r.read_exact(&mut byte)?;
        if shift == 28 && byte[0] > 15 {
            return Err(invalid("invalid MLD integer"));
        }
        value |= u32::from(byte[0] & 127) << shift;
        if byte[0] < 128 {
            return Ok(value);
        }
    }
    Err(invalid("invalid MLD integer"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coord(x: i32, y: i32) -> RawCoord {
        RawCoord::new(
            192_000_000 + x * TILE_SIZE + TILE_SIZE / 2,
            138_000_000 + y * TILE_SIZE + TILE_SIZE / 2,
        )
    }

    fn arc(vertices: &[Vertex], from: u32, to: u32, cost: u32) -> BuildArc {
        BuildArc {
            from,
            to,
            cost,
            bounds: Bounds::point(vertices[from as usize].hub)
                .union(Bounds::point(vertices[to as usize].hub)),
        }
    }

    fn grid() -> (Vec<Vertex>, Vec<BuildArc>) {
        const W: u32 = 48;
        const H: u32 = 12;
        let mut vertices: Vec<_> = (0..H)
            .flat_map(|y| (0..W).map(move |x| Vertex::new(coord(x as i32, y as i32))))
            .collect();
        let other = vertices.len() as u32;
        let hub = coord(5, 5);
        // Separate one-way branch in a tile already occupied by the grid.
        vertices.push(Vertex::new(RawCoord::new(hub.ilon + 400, hub.ilat)));
        vertices.push(Vertex::new(coord(5, 12)));
        let mut arcs = vec![arc(&vertices, other, other + 1, 50)];
        for y in 0..H {
            for x in 0..W {
                let u = y * W + x;
                if x + 1 < W {
                    arcs.push(arc(&vertices, u, u + 1, 2 + y));
                    if y.is_multiple_of(3) {
                        arcs.push(arc(&vertices, u + 1, u, 5));
                    }
                }
                if y + 1 < H {
                    arcs.push(arc(&vertices, u, u + W, 3));
                    if x.is_multiple_of(2) {
                        arcs.push(arc(&vertices, u + W, u, 6));
                    }
                }
            }
        }
        (vertices, arcs)
    }

    fn flat(vertices: &[Vertex], arcs: &[BuildArc], from: u32, to: u32) -> Option<u64> {
        let mut graph = vec![Vec::new(); vertices.len()];
        for a in arcs {
            graph[a.from as usize].push((a.to, a.cost));
        }
        let mut dist = vec![u64::MAX; vertices.len()];
        let mut heap = Heap::from([Reverse((0, from))]);
        dist[from as usize] = 0;
        while let Some(Reverse((d, u))) = heap.pop() {
            if u == to {
                return Some(d);
            }
            if d != dist[u as usize] {
                continue;
            }
            for &(v, w) in &graph[u as usize] {
                let nd = d + u64::from(w);
                if nd < dist[v as usize] {
                    dist[v as usize] = nd;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
        None
    }

    #[test]
    fn hierarchical_query_matches_flat_dijkstra() {
        let (vertices, arcs) = grid();
        let index = MldIndex::from_graph(&vertices, arcs.clone(), [2, 2, 2], 3);
        assert_eq!(index.num_levels, 3);
        assert!(index.num_cut_arcs > 0);
        for cells in &index.cells {
            assert!(cells.len() > 1);
            assert!(
                cells
                    .iter()
                    .any(|c| c.matrix.as_ref().is_some_and(|m| m.len() > 0))
            );
        }
        for u in [0, 5, 175, 361, 552, 576, 577] {
            for v in [0, 47, 150, 372, 574, 576, 577] {
                let from = vertices[u as usize].hub;
                let to = vertices[v as usize].hub;
                let query = index.query_corridor([from; 2], [to; 2], &[], false);
                assert_eq!(
                    query.as_ref().map(|r| r.scalar_cost),
                    flat(&vertices, &arcs, u, v),
                    "{u} to {v}"
                );
                if let Some(result) = query {
                    assert!(result.corridor_cells.contains(&tile_of(from)));
                    assert!(result.corridor_cells.contains(&tile_of(to)));
                }
            }
        }
        let query = index
            .query_corridor([coord(0, 0); 2], [coord(47, 0); 2], &[], false)
            .unwrap();
        assert_eq!(query.scalar_cost, 94);
        let multi = index
            .query_corridor(
                [coord(0, 0), coord(1, 0)],
                [coord(46, 0), coord(47, 0)],
                &[],
                false,
            )
            .unwrap();
        assert_eq!(multi.scalar_cost, 90);
        for x in 0..48 {
            assert!(query.corridor_cells.contains(&tile_of(coord(x, 0))));
        }
        assert!(!query.corridor_cells.contains(&tile_of(coord(20, 2))));
    }

    #[test]
    fn binary_roundtrip_and_truncation() {
        let (vertices, arcs) = grid();
        let index = MldIndex::from_graph(&vertices, arcs, [2, 2, 2], 2);
        let mut bytes = Vec::new();
        index.write_to(&mut bytes).unwrap();
        let reloaded = MldIndex::read_from(&mut bytes.as_slice()).unwrap();
        let mut saved_again = Vec::new();
        reloaded.write_to(&mut saved_again).unwrap();
        assert_eq!(bytes, saved_again);
        assert_eq!(index.num_cut_arcs, reloaded.num_cut_arcs);
        assert_eq!(index.total_matrix_entries, reloaded.total_matrix_entries);
        let query = |index: &MldIndex| {
            index
                .query_corridor([coord(0, 0); 2], [coord(47, 11); 2], &[], false)
                .unwrap()
        };
        let original = query(&index);
        let restored = query(&reloaded);
        assert_eq!(original.scalar_cost, restored.scalar_cost);
        assert_eq!(original.corridor_cells, restored.corridor_cells);
        assert!(MldIndex::read_from(&mut &bytes[..bytes.len() - 1]).is_err());
        assert_eq!(
            MldIndex::read_from(&mut [0u8; 17].as_slice())
                .unwrap()
                .num_levels,
            0
        );
    }

    #[test]
    fn bfidx_v2_mmap_roundtrip_and_corruption() {
        use crate::index::{IndexFingerprint, RoutingIndex};
        let (vertices, arcs) = grid();
        let index = MldIndex::from_graph(&vertices, arcs, [2, 2, 2], 2);
        let fp = IndexFingerprint {
            schema_version: 2,
            segments_hash: 0x1234_5678,
            profile_hash: 0x9abc_def0,
            lookup_version: 1,
        };
        let dir = std::env::temp_dir().join(format!("bfidx_v2_test_{}", std::process::id()));
        let path = dir.join("test.bfidx");
        let combined = RoutingIndex::new(fp.clone(), None, Some(Arc::new(index.clone())));
        combined.save(&path).unwrap();

        let loaded = RoutingIndex::load(&path).unwrap();
        assert!(loaded.matches(&fp));
        let mapped = loaded.mld.as_deref().unwrap();
        assert_eq!(index.num_cut_arcs, mapped.num_cut_arcs);
        assert_eq!(index.total_matrix_entries, mapped.total_matrix_entries);
        let a = index
            .query_corridor([coord(0, 0); 2], [coord(47, 11); 2], &[], false)
            .unwrap();
        let b = mapped
            .query_corridor([coord(0, 0); 2], [coord(47, 11); 2], &[], false)
            .unwrap();
        assert_eq!(a.scalar_cost, b.scalar_cost);
        assert_eq!(a.corridor_cells, b.corridor_cells);
        assert_eq!(a.tile_potentials, b.tile_potentials);

        // Verify truncation and metadata CRC corruption are both rejected.
        let mut raw = std::fs::read(&path).unwrap();
        let trunc_path = dir.join("trunc.bfidx");
        std::fs::write(&trunc_path, &raw[..raw.len() - 1]).unwrap();
        assert!(RoutingIndex::load(&trunc_path).is_err());

        raw[44] ^= 0xff;
        let corrupt_path = dir.join("corrupt.bfidx");
        std::fs::write(&corrupt_path, &raw).unwrap();
        assert!(RoutingIndex::load(&corrupt_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dirty_cells_bypass_shortcuts_and_route_around_nogos() {
        let (vertices, arcs) = grid();
        let index = MldIndex::from_graph(&vertices, arcs, [2, 2, 2], 2);
        let start = [coord(0, 0); 2];
        let end = [coord(47, 0); 2];
        let clean = index.query_corridor(start, end, &[], false).unwrap();
        let obstacle = NogoArea::circle("hard", coord(22, 0), 40.0, None);
        let hard = index
            .query_corridor(start, end, &[obstacle], false)
            .unwrap();
        assert!(hard.dirty_cells > 0);
        assert!(hard.scalar_cost > clean.scalar_cost);
        assert!(hard.corridor_cells.contains(&tile_of(coord(22, 2))));
        assert!(!clean.corridor_cells.contains(&tile_of(coord(22, 2))));

        let point = coord(22, 0);
        let polyline = vec![
            RawCoord::new(point.ilon, point.ilat - 15),
            RawCoord::new(point.ilon, point.ilat + 15),
        ];
        let soft = NogoArea::polygon("soft", polyline, false, Some(99.0));
        let penalized = index.query_corridor(start, end, &[soft], false).unwrap();
        assert_eq!(penalized.scalar_cost, hard.scalar_cost);
        assert_eq!(penalized.dirty_cells, hard.dirty_cells);

        let large = NogoArea::circle("region", point, 1_000_000.0, None);
        assert!(index.query_corridor(start, end, &[large], false).is_none());
        assert!(index.query_corridor(start, end, &[], true).is_none());
    }

    #[test]
    fn local_reduction_keeps_directed_paths_and_geometry_between_tiles() {
        let middle = coord(1, 0);
        let mut vertices: Vec<_> = [
            coord(0, 0),
            middle,
            RawCoord::new(middle.ilon + 1, middle.ilat),
            RawCoord::new(middle.ilon + 2, middle.ilat),
            coord(2, 0),
        ]
        .into_iter()
        .map(Vertex::new)
        .collect();
        let mut arcs = vec![
            arc(&vertices, 0, 1, 3),
            arc(&vertices, 1, 2, 4),
            arc(&vertices, 2, 4, 5),
            arc(&vertices, 1, 3, 10),
        ];
        prune_local_dead_ends(&mut vertices, &mut arcs);
        assert_eq!(vertices.len(), 4);
        // Vertex 2 must remain because it is a cross-tile endpoint.
        contract_local_chains(&mut vertices, &mut arcs);
        assert_eq!(vertices.len(), 4);
        assert_eq!(flat(&vertices, &arcs, 0, 3), Some(12));
        assert_eq!(flat(&vertices, &arcs, 3, 0), None);

        vertices.insert(2, Vertex::new(RawCoord::new(middle.ilon + 3, middle.ilat)));
        arcs = vec![
            arc(&vertices, 0, 1, 3),
            arc(&vertices, 1, 2, 1),
            arc(&vertices, 2, 3, 3),
            arc(&vertices, 3, 4, 5),
        ];
        contract_local_chains(&mut vertices, &mut arcs);
        assert_eq!(vertices.len(), 4);
        assert_eq!(flat(&vertices, &arcs, 0, 3), Some(12));
        assert_eq!(arcs[1].bounds, Bounds::tile(tile_of(middle)));
    }

    #[test]
    fn tile_components_do_not_invent_reverse_paths() {
        let mut fwd = LocalGraph::from(vec![SmallVec::new(); 5]);
        let mut rev = fwd.clone();
        let tiles = [(1, 1), (1, 1), (1, 1), (1, 1), (2, 1)];
        for (u, v, w) in [(0, 1, 3), (1, 0, 7), (1, 2, 11), (0, 4, 17), (4, 0, 19)] {
            fwd[u].push((v as u32, w));
            rev[v].push((u as u32, w));
        }
        let (groups, count) = strongly_connected(&fwd, &rev, &tiles);
        assert_eq!(count, 4);
        assert_eq!(groups[0], groups[1]);
        assert_ne!(groups[1], groups[2]);
        assert_ne!(groups[1], groups[3]);
        assert_ne!(groups[1], groups[4]);
        let mut f = vec![INF; 5];
        let mut r = f.clone();
        hub_distances(&fwd, &groups, 0, &mut f, &mut Heap::new());
        hub_distances(&rev, &groups, 0, &mut r, &mut Heap::new());
        assert_eq!(f, [0, 3, INF, INF, INF]);
        assert_eq!(r, [0, 7, INF, INF, INF]);
    }
}
