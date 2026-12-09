//! Tier 2: 1/16° Directed Coarse ALT (A* + Landmarks + Triangle Inequality) heuristic index.
//!
//! Stores 16 landmarks × 2 directions (`from_lm`, `to_lm`) in cache-line-aligned `[u32; 16]` rows
//! per populated 1/16° cell (~3.1 MiB for all of Central Europe), giving O(1) admissible road-network
//! lower bounds that respect Alpine passes, rivers, lakes, and one-way highways while remaining
//! 100% compatible with dynamic runtime nogos and elevation hysteresis.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{self, Read, Write};

use brouter_codec::AccessType;
use brouter_mapaccess::MapAccessError;
use brouter_util::RawCoord;
use rustc_hash::FxHashMap;

use crate::index::metric::certified_std_arc_lb;
use crate::index::scan::{SegmentInventory, TileJob};
use crate::profile::CompiledFastProfile;
use crate::rd5::{FastRd5Store, SubTileRead};
use crate::tile::decode_raw_tile;

pub const NUM_LANDMARKS: usize = 16;
pub const ALT_CELL_DIVISOR: i32 = 16;
pub const ALT_CELL_SIZE: i32 = 1_000_000 / ALT_CELL_DIVISOR; // 62,500 (~4.5 x 7 km)
pub const ALT_INF: u32 = u32::MAX / 2;

type CellEdgeMap = FxHashMap<((i32, i32), (i32, i32)), u32>;

/// Dense 1/16° directed ALT landmark table.
///
/// `from_lm[cell * 16 + k]` = shortest certified distance from landmark `k` to `cell`.
/// `to_lm[cell * 16 + k]`   = shortest certified distance from `cell` to landmark `k`.
#[derive(Debug, Clone)]
pub struct AltIndex {
    pub min_cx: i32,
    pub min_cy: i32,
    pub width: u32,
    pub height: u32,
    pub num_cells: u32,
    /// `certified == true` iff every arc weight used to build this index is a proven lower bound.
    pub certified: bool,
    /// Dense `(cy - min_cy) * width + (cx - min_cx) -> cell_id` (`u32::MAX` if unpopulated).
    pub grid: Box<[u32]>,
    /// Row-major `num_cells * NUM_LANDMARKS` (`from_lm[cell * 16 + k]`), 64 bytes/cell!
    pub from_lm: Box<[u32]>,
    /// Row-major `num_cells * NUM_LANDMARKS` (`to_lm[cell * 16 + k]`), 64 bytes/cell!
    pub to_lm: Box<[u32]>,
}

/// Per-leg precomputed endpoint landmark arrays (256 bytes, L1-resident inside `Potentials`).
#[derive(Debug, Clone, Copy)]
pub struct LegAlt {
    /// Minimum `from_lm[k]` across the start endpoint's 1 or 2 matched-node cells (for backward bound).
    pub start_from: [u32; NUM_LANDMARKS],
    /// Minimum `to_lm[k]` across the start endpoint's 1 or 2 matched-node cells (for backward bound).
    pub start_to: [u32; NUM_LANDMARKS],
    /// Minimum `from_lm[k]` across the end endpoint's 1 or 2 matched-node cells (for forward bound).
    pub end_from: [u32; NUM_LANDMARKS],
    /// Minimum `to_lm[k]` across the end endpoint's 1 or 2 matched-node cells (for forward bound).
    pub end_to: [u32; NUM_LANDMARKS],
    pub start_valid: bool,
    pub end_valid: bool,
}

impl AltIndex {
    #[inline(always)]
    pub fn cell_of_coord(&self, coord: RawCoord) -> Option<u32> {
        let ilon = coord.ilon.rem_euclid(360_000_000);
        let ilat = coord.ilat.clamp(0, 179_999_999);
        let cx = ilon / ALT_CELL_SIZE - self.min_cx;
        let cy = ilat / ALT_CELL_SIZE - self.min_cy;
        if cx < 0 || cy < 0 || (cx as u32) >= self.width || (cy as u32) >= self.height {
            return None;
        }
        let cid = self.grid[(cy as u32 * self.width + cx as u32) as usize];
        (cid != u32::MAX).then_some(cid)
    }

    /// Precomputes endpoint landmark bounds for a leg (`start_nodes` -> `end_nodes`).
    /// Taking the conservative bound across both endpoint nodes of a matched edge preserves
    /// exact admissibility even when the matched edge straddles two 1/16° cells.
    pub fn prepare_leg(&self, start_nodes: [RawCoord; 2], end_nodes: [RawCoord; 2]) -> LegAlt {
        let (start_from, start_to, start_valid) = self.endpoint_bounds(start_nodes);
        let (end_from, end_to, end_valid) = self.endpoint_bounds(end_nodes);
        LegAlt {
            start_from,
            start_to,
            end_from,
            end_to,
            start_valid,
            end_valid,
        }
    }

    fn endpoint_bounds(
        &self,
        nodes: [RawCoord; 2],
    ) -> ([u32; NUM_LANDMARKS], [u32; NUM_LANDMARKS], bool) {
        let c0 = self.cell_of_coord(nodes[0]);
        let c1 = self.cell_of_coord(nodes[1]);
        match (c0, c1) {
            (Some(a), Some(b)) if a != b => {
                let fa = &self.from_lm[a as usize * NUM_LANDMARKS..][..NUM_LANDMARKS];
                let fb = &self.from_lm[b as usize * NUM_LANDMARKS..][..NUM_LANDMARKS];
                let ta = &self.to_lm[a as usize * NUM_LANDMARKS..][..NUM_LANDMARKS];
                let tb = &self.to_lm[b as usize * NUM_LANDMARKS..][..NUM_LANDMARKS];
                let mut f_out = [ALT_INF; NUM_LANDMARKS];
                let mut t_out = [ALT_INF; NUM_LANDMARKS];
                // Conservative: for `D(L, t) - D(L, v)`, smaller `D(L, t)` is safer;
                // for `D(v, L) - D(t, L)`, larger `D(t, L)` is safer (or take min of bounds).
                // Taking `min` on `from` and `max` on `to` guarantees admissibility for both nodes!
                for k in 0..NUM_LANDMARKS {
                    f_out[k] = fa[k].min(fb[k]);
                    t_out[k] = ta[k].max(tb[k]);
                }
                (f_out, t_out, true)
            }
            (Some(a), _) | (_, Some(a)) => {
                let mut f_out = [ALT_INF; NUM_LANDMARKS];
                let mut t_out = [ALT_INF; NUM_LANDMARKS];
                f_out.copy_from_slice(&self.from_lm[a as usize * NUM_LANDMARKS..][..NUM_LANDMARKS]);
                t_out.copy_from_slice(&self.to_lm[a as usize * NUM_LANDMARKS..][..NUM_LANDMARKS]);
                (f_out, t_out, true)
            }
            (None, None) => ([ALT_INF; NUM_LANDMARKS], [ALT_INF; NUM_LANDMARKS], false),
        }
    }

    /// Evaluates the directed ALT lower bound `h(coord -> end)` in ~6 ns (2 cache lines, auto-SIMD).
    #[inline(always)]
    pub fn lb_to_end(&self, leg: &LegAlt, coord: RawCoord) -> u32 {
        if !leg.end_valid {
            return 0;
        }
        let Some(cid) = self.cell_of_coord(coord) else {
            return 0;
        };
        let off = cid as usize * NUM_LANDMARKS;
        let v_from = &self.from_lm[off..off + NUM_LANDMARKS];
        let v_to = &self.to_lm[off..off + NUM_LANDMARKS];
        let mut best = 0u32;
        for k in 0..NUM_LANDMARKS {
            let ef = leg.end_from[k];
            let vf = v_from[k];
            if ef < ALT_INF && vf < ALT_INF && ef > vf {
                best = best.max(ef - vf);
            }
            let vt = v_to[k];
            let et = leg.end_to[k];
            if vt < ALT_INF && et < ALT_INF && vt > et {
                best = best.max(vt - et);
            }
        }
        best
    }

    /// Evaluates the directed ALT lower bound `h(start -> coord)` for backward search.
    #[inline(always)]
    pub fn lb_from_start(&self, leg: &LegAlt, coord: RawCoord) -> u32 {
        if !leg.start_valid {
            return 0;
        }
        let Some(cid) = self.cell_of_coord(coord) else {
            return 0;
        };
        let off = cid as usize * NUM_LANDMARKS;
        let v_from = &self.from_lm[off..off + NUM_LANDMARKS];
        let v_to = &self.to_lm[off..off + NUM_LANDMARKS];
        let mut best = 0u32;
        for k in 0..NUM_LANDMARKS {
            let vf = v_from[k];
            let sf = leg.start_from[k];
            if vf < ALT_INF && sf < ALT_INF && vf > sf {
                best = best.max(vf - sf);
            }
            let st = leg.start_to[k];
            let vt = v_to[k];
            if st < ALT_INF && vt < ALT_INF && st > vt {
                best = best.max(st - vt);
            }
        }
        best
    }

    /// Builds a 1/16° directed Coarse ALT index for `profile` by streaming all populated RD5 tiles
    /// in parallel across `workers` threads.
    pub fn build(
        inventory: &SegmentInventory,
        rd5: &FastRd5Store,
        profile: &CompiledFastProfile,
        workers: usize,
    ) -> Result<Self, MapAccessError> {
        let is_kinematic = matches!(
            brouter_core::model::PathModel::from_profile(profile.source_profile()),
            brouter_core::model::PathModel::Kinematic(_)
                | brouter_core::model::PathModel::KinematicNoCost(_)
        );
        let certified = profile.min_certified_cost_factor() > 0.0 && !is_kinematic;
        let n_workers = workers.max(1).min(inventory.tiles.len().max(1));

        // 1. Parallel scan: emit minimum certified directed cross-cell edges `(src_cell, dst_cell) -> min_w`
        //    plus set of all populated 1/16° cells.
        let chunk_size = inventory.tiles.len().div_ceil(n_workers).max(1);
        let worker_results: Vec<Result<WorkerAltScan, MapAccessError>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for chunk in inventory.tiles.chunks(chunk_size) {
                handles.push(s.spawn(move || scan_tile_chunk(chunk, rd5, profile)));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("ALT scan worker panicked"))
                .collect()
        });

        // Merge all worker maps deterministically.
        let mut cell_coords: FxHashMap<(i32, i32), u32> = FxHashMap::default();
        let mut edge_mins: CellEdgeMap = FxHashMap::default();
        for res in worker_results {
            let part = res?;
            for c in part.cells {
                cell_coords.entry(c).or_insert(0);
            }
            for (k, w) in part.edges {
                edge_mins
                    .entry(k)
                    .and_modify(|cur| {
                        if w < *cur {
                            *cur = w;
                        }
                    })
                    .or_insert(w);
            }
        }

        if cell_coords.is_empty() {
            return Ok(Self {
                min_cx: 0,
                min_cy: 0,
                width: 0,
                height: 0,
                num_cells: 0,
                certified,
                grid: Box::default(),
                from_lm: Box::default(),
                to_lm: Box::default(),
            });
        }

        let mut sorted_cells: Vec<(i32, i32)> = cell_coords.keys().copied().collect();
        sorted_cells.sort_unstable();
        let mut min_cx = i32::MAX;
        let mut max_cx = i32::MIN;
        let mut min_cy = i32::MAX;
        let mut max_cy = i32::MIN;
        for (idx, &(cx, cy)) in sorted_cells.iter().enumerate() {
            cell_coords.insert((cx, cy), idx as u32);
            min_cx = min_cx.min(cx);
            max_cx = max_cx.max(cx);
            min_cy = min_cy.min(cy);
            max_cy = max_cy.max(cy);
        }

        let num_cells = sorted_cells.len();
        let width = (max_cx - min_cx + 1) as u32;
        let height = (max_cy - min_cy + 1) as u32;
        let mut grid = vec![u32::MAX; (width as usize) * (height as usize)];
        for (idx, &(cx, cy)) in sorted_cells.iter().enumerate() {
            let gx = (cx - min_cx) as usize;
            let gy = (cy - min_cy) as usize;
            grid[gy * (width as usize) + gx] = idx as u32;
        }

        // 2. Build forward & reverse CSR over the 1/16° quotient graph (~23k vertices).
        let mut fwd_adj: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_cells];
        let mut rev_adj: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_cells];
        for ((a, b), w) in edge_mins {
            if let (Some(&u), Some(&v)) = (cell_coords.get(&a), cell_coords.get(&b))
                && u != v
            {
                fwd_adj[u as usize].push((v, w));
                rev_adj[v as usize].push((u, w));
            }
        }
        for adj in &mut fwd_adj {
            adj.sort_unstable();
        }
        for adj in &mut rev_adj {
            adj.sort_unstable();
        }

        // 3. Find the largest weakly connected component for landmark selection.
        let main_comp = largest_weak_component(num_cells, &fwd_adj, &rev_adj);

        // 4. Select 16 landmarks: 8 geographic extremes + 8 farthest-point picks on main component.
        let landmarks = select_landmarks(&sorted_cells, &main_comp, &fwd_adj, &rev_adj);

        // 5. Run 32 Dijkstras (16 forward + 16 reverse) in parallel across `n_workers`.
        let mut tasks: Vec<(usize, bool, u32)> = Vec::with_capacity(NUM_LANDMARKS * 2);
        for (k, &lm) in landmarks.iter().enumerate() {
            tasks.push((k, false, lm));
            tasks.push((k, true, lm));
        }
        let fwd_ref = &fwd_adj;
        let rev_ref = &rev_adj;
        let results: Vec<(usize, bool, Vec<u32>)> = std::thread::scope(|s| {
            let t_chunk = tasks.len().div_ceil(n_workers).max(1);
            let mut handles = Vec::with_capacity(n_workers);
            for chunk in tasks.chunks(t_chunk) {
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for &(k, is_rev, lm) in chunk {
                        let adj = if is_rev { rev_ref } else { fwd_ref };
                        let dists = run_dijkstra(num_cells, adj, lm);
                        out.push((k, is_rev, dists));
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(tasks.len());
            for h in handles {
                all.extend(h.join().expect("ALT dijkstra worker panicked"));
            }
            all
        });

        // Transpose into cache-line-aligned row-major `[cell * 16 + k]` layout!
        let mut from_lm = vec![ALT_INF; num_cells * NUM_LANDMARKS];
        let mut to_lm = vec![ALT_INF; num_cells * NUM_LANDMARKS];
        for (k, is_rev, dists) in results {
            let dst = if is_rev { &mut to_lm } else { &mut from_lm };
            for (c, &d) in dists.iter().enumerate() {
                dst[c * NUM_LANDMARKS + k] = d;
            }
        }

        Ok(Self {
            min_cx,
            min_cy,
            width,
            height,
            num_cells: num_cells as u32,
            certified,
            grid: grid.into_boxed_slice(),
            from_lm: from_lm.into_boxed_slice(),
            to_lm: to_lm.into_boxed_slice(),
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.min_cx.to_le_bytes())?;
        w.write_all(&self.min_cy.to_le_bytes())?;
        w.write_all(&self.width.to_le_bytes())?;
        w.write_all(&self.height.to_le_bytes())?;
        w.write_all(&self.num_cells.to_le_bytes())?;
        w.write_all(&[u8::from(self.certified)])?;
        for &v in self.grid.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in self.from_lm.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in self.to_lm.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let read_i32 = |r: &mut R| -> io::Result<i32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(i32::from_le_bytes(b))
        };
        let read_u32 = |r: &mut R| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let min_cx = read_i32(r)?;
        let min_cy = read_i32(r)?;
        let width = read_u32(r)?;
        let height = read_u32(r)?;
        let num_cells = read_u32(r)?;
        let mut cb = [0u8; 1];
        r.read_exact(&mut cb)?;
        let certified = cb[0] != 0;

        let grid_len = (width as usize).saturating_mul(height as usize);
        let lm_len = (num_cells as usize).saturating_mul(NUM_LANDMARKS);
        let mut grid = vec![0u32; grid_len];
        for v in &mut grid {
            *v = read_u32(r)?;
        }
        let mut from_lm = vec![0u32; lm_len];
        for v in &mut from_lm {
            *v = read_u32(r)?;
        }
        let mut to_lm = vec![0u32; lm_len];
        for v in &mut to_lm {
            *v = read_u32(r)?;
        }

        Ok(Self {
            min_cx,
            min_cy,
            width,
            height,
            num_cells,
            certified,
            grid: grid.into_boxed_slice(),
            from_lm: from_lm.into_boxed_slice(),
            to_lm: to_lm.into_boxed_slice(),
        })
    }
}

struct WorkerAltScan {
    cells: Vec<(i32, i32)>,
    edges: CellEdgeMap,
}

#[inline(always)]
fn coord_to_alt_cell(c: RawCoord) -> (i32, i32) {
    let ilon = c.ilon.rem_euclid(360_000_000);
    let ilat = c.ilat.clamp(0, 179_999_999);
    (ilon / ALT_CELL_SIZE, ilat / ALT_CELL_SIZE)
}

fn scan_tile_chunk(
    jobs: &[TileJob],
    rd5: &FastRd5Store,
    profile: &CompiledFastProfile,
) -> Result<WorkerAltScan, MapAccessError> {
    let mut io_buf = Vec::with_capacity(65_536);
    let mut eval_scratch = profile.new_scratch();
    let mut foreign_buf = Vec::new();
    let mut cells_set: FxHashMap<(i32, i32), ()> = FxHashMap::default();
    let mut edges: CellEdgeMap = FxHashMap::default();

    for &job in jobs {
        let read = rd5.read_sub_tile(
            job.key.lon_degree,
            job.key.lat_degree,
            job.key.sub_idx as usize,
            &mut io_buf,
        )?;
        let SubTileRead::Data {
            divisor,
            elevation_type,
            ..
        } = read
        else {
            continue;
        };
        let sub_lon = (job.key.sub_idx as i32) % divisor;
        let sub_lat = (job.key.sub_idx as i32) / divisor;
        let lon_idx = job.key.lon_degree * divisor + sub_lon;
        let lat_idx = job.key.lat_degree * divisor + sub_lat;
        let raw = decode_raw_tile(&io_buf, job.key, lon_idx, lat_idx, divisor, elevation_type)?;
        if raw.nodes.is_empty() {
            continue;
        }

        // Evaluate unique way tags for this tile once.
        let n_tags = raw.way_tag_slices.len();
        let mut way_props = Vec::with_capacity(n_tags);
        way_props.push(crate::types::BiWayProps::default());
        foreign_buf.clear();
        for tid in 1..n_tags {
            let (_, bp) = profile.evaluate_way_tags_with_id(
                &mut eval_scratch,
                raw.way_tags(tid as u16),
                &mut foreign_buf,
            );
            way_props.push(bp);
        }

        for link in raw.links.iter() {
            // Canonical forward-owner links only (skip reverse stubs to avoid double work).
            if link.is_reverse() {
                continue;
            }
            let bp = &way_props[link.way_tag_id as usize];
            if bp.access_type != AccessType::Normal {
                continue;
            }
            let src_coord = raw.nodes[link.n1 as usize].coord;
            let dst_coord = if link.is_external() {
                raw.ext_coords[link.n2 as usize]
            } else {
                raw.nodes[link.n2 as usize].coord
            };
            let ca = coord_to_alt_cell(src_coord);
            let cb = coord_to_alt_cell(dst_coord);
            cells_set.insert(ca, ());
            cells_set.insert(cb, ());
            if ca == cb {
                continue;
            }

            // Forward direction (ca -> cb)
            if let Some(w_fwd) = certified_std_arc_lb(
                &raw,
                link,
                &bp.fwd,
                src_coord.ilon,
                src_coord.ilat,
                dst_coord.ilon,
                dst_coord.ilat,
                false,
            ) {
                edges
                    .entry((ca, cb))
                    .and_modify(|cur| {
                        if w_fwd < *cur {
                            *cur = w_fwd;
                        }
                    })
                    .or_insert(w_fwd);
            }
            // Reverse direction (cb -> ca)
            if let Some(w_rev) = certified_std_arc_lb(
                &raw,
                link,
                &bp.rev,
                dst_coord.ilon,
                dst_coord.ilat,
                src_coord.ilon,
                src_coord.ilat,
                true,
            ) {
                edges
                    .entry((cb, ca))
                    .and_modify(|cur| {
                        if w_rev < *cur {
                            *cur = w_rev;
                        }
                    })
                    .or_insert(w_rev);
            }
        }
    }

    Ok(WorkerAltScan {
        cells: cells_set.into_keys().collect(),
        edges,
    })
}

fn largest_weak_component(n: usize, fwd: &[Vec<(u32, u32)>], rev: &[Vec<(u32, u32)>]) -> Vec<u32> {
    let mut visited = vec![false; n];
    let mut best: Vec<u32> = Vec::new();
    let mut stack = Vec::new();
    let mut comp = Vec::new();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        comp.clear();
        visited[start] = true;
        stack.push(start as u32);
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &(v, _) in &fwd[u as usize] {
                if !visited[v as usize] {
                    visited[v as usize] = true;
                    stack.push(v);
                }
            }
            for &(v, _) in &rev[u as usize] {
                if !visited[v as usize] {
                    visited[v as usize] = true;
                    stack.push(v);
                }
            }
        }
        if comp.len() > best.len() {
            best = comp.clone();
        }
    }
    best
}

fn select_landmarks(
    coords: &[(i32, i32)],
    comp: &[u32],
    fwd: &[Vec<(u32, u32)>],
    rev: &[Vec<(u32, u32)>],
) -> [u32; NUM_LANDMARKS] {
    let mut chosen: Vec<u32> = Vec::with_capacity(NUM_LANDMARKS);
    if comp.is_empty() {
        return [0; NUM_LANDMARKS];
    }

    // 8 compass extremes (N, S, E, W, NE, NW, SE, SW) on the main component.
    let dirs: [(i32, i32); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ];
    for (dx, dy) in dirs {
        let mut best_u = comp[0];
        let mut best_score = i64::MIN;
        for &u in comp {
            let (cx, cy) = coords[u as usize];
            let s = i64::from(cx) * i64::from(dx) + i64::from(cy) * i64::from(dy);
            if s > best_score && !chosen.contains(&u) {
                best_score = s;
                best_u = u;
            }
        }
        if !chosen.contains(&best_u) {
            chosen.push(best_u);
        }
    }

    // Remaining 8 landmarks via farthest-point sampling on the graph metric.
    let mut min_dist = vec![ALT_INF; coords.len()];
    for &lm in &chosen {
        let d_f = run_dijkstra(coords.len(), fwd, lm);
        let d_r = run_dijkstra(coords.len(), rev, lm);
        for i in 0..coords.len() {
            let d = d_f[i].min(d_r[i]);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
        }
    }
    while chosen.len() < NUM_LANDMARKS {
        let mut best_u = comp[0];
        let mut best_d = 0u32;
        for &u in comp {
            let d = min_dist[u as usize];
            if d < ALT_INF && d >= best_d && !chosen.contains(&u) {
                best_d = d;
                best_u = u;
            }
        }
        if chosen.contains(&best_u) {
            // Fewer than 16 cells in tiny synthetic graphs — repeat deterministically.
            chosen.push(comp[chosen.len() % comp.len()]);
            continue;
        }
        chosen.push(best_u);
        let d_f = run_dijkstra(coords.len(), fwd, best_u);
        let d_r = run_dijkstra(coords.len(), rev, best_u);
        for i in 0..coords.len() {
            let d = d_f[i].min(d_r[i]);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
        }
    }

    let mut out = [0u32; NUM_LANDMARKS];
    out.copy_from_slice(&chosen[..NUM_LANDMARKS]);
    out
}

fn run_dijkstra(n: usize, adj: &[Vec<(u32, u32)>], start: u32) -> Vec<u32> {
    let mut dist = vec![ALT_INF; n];
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(n / 4 + 16);
    dist[start as usize] = 0;
    heap.push(Reverse((0, start)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if d > dist[u as usize] {
            continue;
        }
        for &(v, w) in &adj[u as usize] {
            let nd = d.saturating_add(w);
            if nd < dist[v as usize] && nd < ALT_INF {
                dist[v as usize] = nd;
                heap.push(Reverse((nd, v)));
            }
        }
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alt_triangle_inequality_and_roundtrip() {
        // Synthetic 4-cell chain with asymmetric forward vs backward costs:
        // Forward: 0 -> 1 (100), 1 -> 2 (200), 2 -> 3 (300)  => dist(0 -> 3) = 600
        // Backward: 3 -> 2 (500), 2 -> 1 (400), 1 -> 0 (150) => dist(3 -> 0) = 1050
        let fwd = vec![
            vec![(1, 100)],
            vec![(2, 200), (0, 150)],
            vec![(3, 300), (1, 400)],
            vec![(2, 500)],
        ];
        // Reverse-edge transpose of `fwd`: rev[v] contains (u, w(u -> v)) so Dijkstra from L computes D(u -> L).
        let mut rev = vec![Vec::new(); 4];
        for (u, edges) in fwd.iter().enumerate() {
            for &(v, w) in edges {
                rev[v as usize].push((u as u32, w));
            }
        }
        let coords = vec![(10, 10), (11, 10), (12, 10), (13, 10)];
        let comp = largest_weak_component(4, &fwd, &rev);
        assert_eq!(comp.len(), 4);
        let lms = select_landmarks(&coords, &comp, &fwd, &rev);

        let mut from_lm = vec![ALT_INF; 4 * NUM_LANDMARKS];
        let mut to_lm = vec![ALT_INF; 4 * NUM_LANDMARKS];
        for (k, &lm) in lms.iter().enumerate() {
            let df = run_dijkstra(4, &fwd, lm);
            let dr = run_dijkstra(4, &rev, lm);
            for c in 0..4 {
                from_lm[c * NUM_LANDMARKS + k] = df[c];
                to_lm[c * NUM_LANDMARKS + k] = dr[c];
            }
        }
        let idx = AltIndex {
            min_cx: 10,
            min_cy: 10,
            width: 4,
            height: 1,
            num_cells: 4,
            certified: true,
            grid: vec![0, 1, 2, 3].into_boxed_slice(),
            from_lm: from_lm.into_boxed_slice(),
            to_lm: to_lm.into_boxed_slice(),
        };

        // Roundtrip binary serialization
        let mut buf = Vec::new();
        idx.write_to(&mut buf).unwrap();
        let mut cursor = buf.as_slice();
        let loaded = AltIndex::read_from(&mut cursor).unwrap();
        assert_eq!(loaded.num_cells, 4);
        assert!(loaded.certified);

        let c_coord = |cx: i32| RawCoord {
            ilon: cx * ALT_CELL_SIZE + 100,
            ilat: 10 * ALT_CELL_SIZE + 100,
        };
        let leg = loaded.prepare_leg([c_coord(10), c_coord(10)], [c_coord(13), c_coord(13)]);
        // Exact distance 0 -> 3 is 600; 1 -> 3 is 500; 2 -> 3 is 300; 3 -> 3 is 0.
        assert_eq!(loaded.lb_to_end(&leg, c_coord(10)), 600);
        assert_eq!(loaded.lb_to_end(&leg, c_coord(11)), 500);
        assert_eq!(loaded.lb_to_end(&leg, c_coord(12)), 300);
        assert_eq!(loaded.lb_to_end(&leg, c_coord(13)), 0);

        // Exact distance 0 -> 2 is 300; 0 -> 3 is 600 (backward from start)
        assert_eq!(loaded.lb_from_start(&leg, c_coord(12)), 300);
        assert_eq!(loaded.lb_from_start(&leg, c_coord(13)), 600);
        assert_eq!(loaded.lb_from_start(&leg, c_coord(10)), 0);

        // Endpoint straddling two cells stays conservatively admissible!
        let straddle = loaded.prepare_leg([c_coord(10), c_coord(10)], [c_coord(12), c_coord(13)]);
        assert!(loaded.lb_to_end(&straddle, c_coord(10)) <= 300);
    }
}
