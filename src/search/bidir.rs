//! Bidirectional A* over directed arcs, with forward validation of meeting paths.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use brouter_core::config::{SearchContext, SegmentTarget};
use brouter_core::error::{Result, RoutingError};
use brouter_core::model::PrePath;
use brouter_core::track::OsmTrack;
use brouter_mapaccess::{MatchedWaypoint, NodePairSet};
use brouter_util::RawCoord;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::index::{AltIndex, LegAlt};
use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::search::astar::{
    AstarOutcome, GuidePath, GuideStep, MAX_NODES_ISLAND_CHECK, run_astar_kin, run_astar_std,
};
use crate::search::graph::QueryGraph;
use crate::search::kernel_kin::{FastKinematicParams, advance_kin, build_kin_prepaths};
use crate::search::kernel_std::advance_std;
use crate::search::scratch::{
    CAN_LEAVE_DESTINATION_BIT, FAST_DOM_FALLBACK, KinLabel, NO_HOLDER, NO_PARENT, PackNode,
    SearchScratch, StdLabel, pack_fast_dom,
};
use crate::tile::{ADJ_FLAG_TARGET_PASS_THROUGH, ADJ_FLAG_TARGET_PURE_DEG2};

const MEETING_LIMIT: usize = 32;
type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Optional Stage-1 fast-lane way filter: outside `exempt_radius_m` of both `start` and `end`,
/// skips slow/minor ways in O(1) directly from L1-resident `unique_way_props`.
#[derive(Clone, Copy, Default)]
pub struct FastLane {
    /// For `StdModel`: skip edges whose `cost_factor > max_cost_factor` (disabled when `<= 0.0`).
    pub max_cost_factor: f32,
    /// For `KinematicModel`: skip edges whose `max_speed < min_speed_kmh` (disabled when `<= 0.0`).
    pub min_speed_kmh: f32,
    /// Radius in meters around `start` and `end` where all roads remain open.
    pub exempt_radius_m: f32,
}

impl FastLane {
    #[inline(always)]
    pub const fn is_active(self) -> bool {
        self.max_cost_factor > 0.0 || self.min_speed_kmh > 0.0
    }

    #[inline(always)]
    fn rejects(self, wp: &crate::types::DirWayProps) -> bool {
        (self.max_cost_factor > 0.0 && wp.cost_factor > self.max_cost_factor)
            || (self.min_speed_kmh > 0.0 && wp.max_speed < self.min_speed_kmh)
    }
}

/// Tuning & corridor-restriction options for bidirectional A*.
#[derive(Clone, Copy)]
pub struct BidirConfig<'a> {
    pub h_scale: f64,
    /// When true, uses direct goal-directed priority `g + h_scale * d(v, goal)` and stops
    /// shortly after the first validated meeting (fast Stage-1 guide pass).
    pub greedy_guide: bool,
    /// Stopping threshold permille (`1000` = exact `f_min + b_min > ub + slack`, `< 1000` e.g.
    /// `965` stops Stage 1 once proven within 3.5% of the weighted-metric optimum).
    pub stop_ratio_permille: u32,
    /// Optional known upper bound on total route cost (activates enqueue pruning from pop #1).
    pub initial_upper_bound: Option<i32>,
    /// Optional corridor tile set `(lon_idx, lat_idx)` restricting cross-tile expansion & loading.
    pub allowed_tiles: Option<&'a FxHashSet<(i32, i32)>>,
    /// Optional Stage-1 fast-lane filter (automatically falls back to unfiltered on `NotFound`).
    pub fast_lane: FastLane,
    /// True when all tiles in `allowed_tiles` are already attached in `QueryGraph` (skips per-pop
    /// boundary tile loading and enables lock-free 2-thread parallel Stage-2 waves).
    pub corridor_preloaded: bool,
    /// True to run Stage-2 forward & backward frontiers concurrently across 2 threads.
    pub parallel_stage2: bool,
    /// Optional Tier-2 Coarse ALT landmark index for tighter road-network lower bounds.
    pub alt: Option<&'a AltIndex>,
    /// Optional Tier-3 MLD per-tile road-network potentials `(tx, ty) -> 0.42*(bwd - fwd)`
    /// for corridor-preloaded Stage-2 search.
    pub mld_tile_potentials: Option<&'a FxHashMap<(i32, i32), i32>>,
}

impl<'a> BidirConfig<'a> {
    #[inline]
    pub const fn exact(h_scale: f64) -> Self {
        Self {
            h_scale,
            greedy_guide: false,
            stop_ratio_permille: 1_000,
            initial_upper_bound: None,
            allowed_tiles: None,
            fast_lane: FastLane {
                max_cost_factor: 0.0,
                min_speed_kmh: 0.0,
                exempt_radius_m: 0.0,
            },
            corridor_preloaded: false,
            parallel_stage2: false,
            alt: None,
            mld_tile_potentials: None,
        }
    }
}

/// Searches with the standard model and returns a forward-priced guide.
#[allow(clippy::too_many_arguments)]
pub fn run_bidir_astar_std(
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    h_scale: f64,
    ref_track: Option<&OsmTrack>,
    ctx: &mut SearchContext,
    graph: &mut QueryGraph<'_>,
    profile: &CompiledFastProfile,
    fwd_scratch: &mut SearchScratch,
    bwd_scratch: &mut SearchScratch,
    eval_scratch: &mut EvalScratch,
    island_pairs: &mut NodePairSet,
    cancel: &Arc<AtomicBool>,
    now_ms: Option<&Clock>,
) -> Result<AstarOutcome> {
    run_bidir_astar_std_configured(
        start_wp,
        end_wp,
        BidirConfig::exact(h_scale),
        ref_track,
        ctx,
        graph,
        profile,
        fwd_scratch,
        bwd_scratch,
        eval_scratch,
        island_pairs,
        cancel,
        now_ms,
    )
}

/// Configured standard-model bidirectional A* (supports greedy Stage-1 guide & Stage-2 corridor).
#[allow(clippy::too_many_arguments)]
pub fn run_bidir_astar_std_configured(
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    cfg: BidirConfig<'_>,
    ref_track: Option<&OsmTrack>,
    ctx: &mut SearchContext,
    graph: &mut QueryGraph<'_>,
    profile: &CompiledFastProfile,
    fwd_scratch: &mut SearchScratch,
    bwd_scratch: &mut SearchScratch,
    eval_scratch: &mut EvalScratch,
    island_pairs: &mut NodePairSet,
    cancel: &Arc<AtomicBool>,
    now_ms: Option<&Clock>,
) -> Result<AstarOutcome> {
    run(
        Std,
        start_wp,
        end_wp,
        cfg,
        ref_track,
        ctx,
        graph,
        profile,
        fwd_scratch,
        bwd_scratch,
        eval_scratch,
        island_pairs,
        cancel,
        now_ms,
    )
}

/// Searches with the kinematic model and returns a forward-priced guide.
#[allow(clippy::too_many_arguments)]
pub fn run_bidir_astar_kin(
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    h_scale: f64,
    ref_track: Option<&OsmTrack>,
    fkm: &FastKinematicParams,
    ctx: &mut SearchContext,
    graph: &mut QueryGraph<'_>,
    profile: &CompiledFastProfile,
    fwd_scratch: &mut SearchScratch,
    bwd_scratch: &mut SearchScratch,
    eval_scratch: &mut EvalScratch,
    island_pairs: &mut NodePairSet,
    cancel: &Arc<AtomicBool>,
    now_ms: Option<&Clock>,
) -> Result<AstarOutcome> {
    run_bidir_astar_kin_configured(
        start_wp,
        end_wp,
        BidirConfig::exact(h_scale),
        ref_track,
        fkm,
        ctx,
        graph,
        profile,
        fwd_scratch,
        bwd_scratch,
        eval_scratch,
        island_pairs,
        cancel,
        now_ms,
    )
}

/// Configured kinematic-model bidirectional A* (supports greedy Stage-1 guide & Stage-2 corridor).
#[allow(clippy::too_many_arguments)]
pub fn run_bidir_astar_kin_configured(
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    cfg: BidirConfig<'_>,
    ref_track: Option<&OsmTrack>,
    fkm: &FastKinematicParams,
    ctx: &mut SearchContext,
    graph: &mut QueryGraph<'_>,
    profile: &CompiledFastProfile,
    fwd_scratch: &mut SearchScratch,
    bwd_scratch: &mut SearchScratch,
    eval_scratch: &mut EvalScratch,
    island_pairs: &mut NodePairSet,
    cancel: &Arc<AtomicBool>,
    now_ms: Option<&Clock>,
) -> Result<AstarOutcome> {
    run(
        fkm,
        start_wp,
        end_wp,
        cfg,
        ref_track,
        ctx,
        graph,
        profile,
        fwd_scratch,
        bwd_scratch,
        eval_scratch,
        island_pairs,
        cancel,
        now_ms,
    )
}

#[derive(Clone, Copy)]
struct ArcStep {
    target: PackNode,
    id: u32,
    owner: u16,
    raw_link: u32,
    prop: Option<u16>,
    has_geom: bool,
    reverse: bool,
    fast_dist_m: u8,
}

impl ArcStep {
    fn resolve(graph: &QueryGraph<'_>, source: PackNode, id: u32) -> Option<Self> {
        let arc = graph.resolve_arc(source, id)?;
        Some(Self {
            target: arc.target,
            id,
            owner: arc.owner_tile,
            raw_link: arc.raw_link_idx,
            prop: None,
            has_geom: true,
            reverse: arc.is_reverse,
            fast_dist_m: 0,
        })
    }
}

/// Iterate the two adjacency representations directly, keeping internal property indices.
fn arcs<'a>(graph: &'a QueryGraph<'_>, source: PackNode) -> impl Iterator<Item = ArcStep> + 'a {
    let slot = source.tile_slot();
    let tile = &graph.tiles[slot];
    let local = source.local_idx();
    let external = if tile.overlay.node_has_ext_links(local) {
        graph.ext_adj_for(source)
    } else {
        &[]
    };
    tile.overlay
        .internal_adj(local)
        .iter()
        .map(move |entry| ArcStep {
            target: PackNode::new(slot as u16, entry.target_local),
            id: tile.base_dir_arc + (entry.edge_id << 1) + u32::from(entry.is_reverse()),
            owner: slot as u16,
            raw_link: entry.raw_link_idx,
            prop: Some(entry.prop_idx),
            has_geom: entry.has_geom(),
            reverse: entry.is_reverse(),
            fast_dist_m: entry.fast_dist_m,
        })
        .chain(external.iter().filter_map(move |&idx| {
            let edge = graph.ext_edges[idx as usize];
            edge.is_complete().then(|| ArcStep {
                target: edge.target(source),
                id: edge.dir_arc(source),
                owner: edge.owner_tile,
                raw_link: edge.owner_raw_link,
                prop: None,
                has_geom: true,
                reverse: edge.is_reverse(source),
                fast_dist_m: 0,
            })
        }))
}

trait Label: Copy + Send + Sync {
    fn seed(node: PackNode, elevation: i16) -> Self;
    fn step(self) -> GuideStep;
    fn parent(self) -> u32;
    fn set_parent(&mut self, parent: u32);
    fn snapped(self) -> bool;
    fn entered_destination(self) -> bool;
    fn can_leave_destination(self) -> bool;
    fn worse_than(self, other: Self) -> bool;
    fn fast_dom_key(self) -> i32;
}

macro_rules! impl_label {
    ($label:ty, $fast_dom:expr) => {
        impl Label for $label {
            fn seed(node: PackNode, elevation: i16) -> Self {
                Self::seed(node, elevation)
            }

            fn step(self) -> GuideStep {
                GuideStep {
                    source: self.source_node,
                    target: self.target_node,
                    dir_arc: self.dir_arc,
                    cost: self.cost,
                }
            }

            fn parent(self) -> u32 {
                self.parent_idx
            }

            fn set_parent(&mut self, parent: u32) {
                self.parent_idx = parent;
            }

            fn snapped(self) -> bool {
                self.snapped_endpoint()
            }

            fn entered_destination(self) -> bool {
                self.did_enter_destination_area()
            }

            fn can_leave_destination(self) -> bool {
                self.get_bit(CAN_LEAVE_DESTINATION_BIT)
            }

            fn worse_than(self, other: Self) -> bool {
                self.can_leave_destination() == other.can_leave_destination()
                    && self.definitely_worse_than(other)
            }

            #[inline(always)]
            fn fast_dom_key(self) -> i32 {
                let f: fn($label) -> i32 = $fast_dom;
                f(self)
            }
        }
    };
}

impl_label!(StdLabel, |s: StdLabel| {
    if (s.ehbd == 0 || s.downhill_cost_div <= 0) && (s.ehbu == 0 || s.uphill_cost_div <= 0) {
        pack_fast_dom(s.cost, s.can_leave_destination())
    } else {
        FAST_DOM_FALLBACK
    }
});
impl_label!(KinLabel, |k: KinLabel| {
    pack_fast_dom(k.cost.saturating_add(100), k.can_leave_destination())
});

#[derive(Clone, Copy)]
struct Transition<'a> {
    graph: &'a QueryGraph<'a>,
    profile: &'a CompiledFastProfile,
    ref_track: Option<&'a OsmTrack>,
}

trait Model: Copy + Sync {
    type Label: Label;
    /// Bitmask in `InternalAdjEntry::flags` allowing exact degree-2 chain fast-forwarding.
    const PASS_THROUGH_FLAG: u8;

    fn labels(scratch: &SearchScratch) -> &[Self::Label];
    fn labels_mut(scratch: &mut SearchScratch) -> &mut Vec<Self::Label>;

    fn advance(
        self,
        label: &Self::Label,
        arc: ArcStep,
        pre_paths: &[PrePath],
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) -> Option<Self::Label>;

    fn prepare(
        self,
        _label: Self::Label,
        _inverse: bool,
        _graph: &QueryGraph<'_>,
        _pre_paths: &mut Vec<PrePath>,
    ) {
    }

    fn meeting_slack(self, ctx: &SearchContext, profile: &CompiledFastProfile) -> i64;

    #[allow(clippy::too_many_arguments)]
    fn fallback(
        self,
        start: &MatchedWaypoint,
        end: &MatchedWaypoint,
        h_scale: f64,
        node_limit: Option<usize>,
        profile: &CompiledFastProfile,
        ref_track: Option<&OsmTrack>,
        ctx: &mut SearchContext,
        graph: &mut QueryGraph<'_>,
        scratch: &mut SearchScratch,
        eval: &mut EvalScratch,
        pairs: &mut NodePairSet,
        cancel: &Arc<AtomicBool>,
        clock: Option<&Clock>,
    ) -> Result<AstarOutcome>;
}

#[derive(Clone, Copy)]
struct Std;

impl Model for Std {
    type Label = StdLabel;
    const PASS_THROUGH_FLAG: u8 = ADJ_FLAG_TARGET_PASS_THROUGH;

    fn labels(scratch: &SearchScratch) -> &[StdLabel] {
        &scratch.std_labels
    }

    fn labels_mut(scratch: &mut SearchScratch) -> &mut Vec<StdLabel> {
        &mut scratch.std_labels
    }

    #[inline]
    fn advance(
        self,
        label: &StdLabel,
        arc: ArcStep,
        _: &[PrePath],
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) -> Option<StdLabel> {
        advance_std(
            label,
            arc.target,
            arc.id,
            arc.owner,
            arc.raw_link,
            arc.prop,
            arc.has_geom,
            arc.reverse,
            arc.fast_dist_m,
            env.graph,
            env.profile,
            ctx,
            env.ref_track,
            eval,
        )
    }

    fn meeting_slack(self, ctx: &SearchContext, profile: &CompiledFastProfile) -> i64 {
        // Budget 60 cost units per metre of elevation buffer, in micrometres.
        // Non-certified StdModel profiles (e.g. mtb.brf with 15 initial classifiers and
        // 30-1000 initialcost transitions) need extra slack for boundary classifier asymmetry.
        let base = (i64::from(ctx.config.elevation_max_buffer) * 60 / 1_000_000).clamp(0, 10_000);
        if profile.min_certified_cost_factor() <= 0.0 {
            base + 2_500
        } else {
            base + 32
        }
    }

    fn fallback(
        self,
        start: &MatchedWaypoint,
        end: &MatchedWaypoint,
        h_scale: f64,
        node_limit: Option<usize>,
        profile: &CompiledFastProfile,
        ref_track: Option<&OsmTrack>,
        ctx: &mut SearchContext,
        graph: &mut QueryGraph<'_>,
        scratch: &mut SearchScratch,
        eval: &mut EvalScratch,
        pairs: &mut NodePairSet,
        cancel: &Arc<AtomicBool>,
        clock: Option<&Clock>,
    ) -> Result<AstarOutcome> {
        run_astar_std(
            start, end, h_scale, false, None, ref_track, node_limit, ctx, graph, profile, scratch,
            eval, pairs, cancel, clock,
        )
    }
}

impl Model for &FastKinematicParams {
    type Label = KinLabel;
    const PASS_THROUGH_FLAG: u8 = ADJ_FLAG_TARGET_PURE_DEG2;

    fn labels(scratch: &SearchScratch) -> &[KinLabel] {
        &scratch.kin_labels
    }

    fn labels_mut(scratch: &mut SearchScratch) -> &mut Vec<KinLabel> {
        &mut scratch.kin_labels
    }

    #[inline]
    fn advance(
        self,
        label: &KinLabel,
        arc: ArcStep,
        pre_paths: &[PrePath],
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) -> Option<KinLabel> {
        advance_kin(
            label,
            arc.target,
            arc.id,
            arc.owner,
            arc.raw_link,
            arc.prop,
            arc.has_geom,
            arc.reverse,
            arc.fast_dist_m,
            self,
            pre_paths,
            env.graph,
            env.profile,
            ctx,
            env.ref_track,
            eval,
        )
    }

    fn prepare(
        self,
        label: KinLabel,
        inverse: bool,
        graph: &QueryGraph<'_>,
        pre_paths: &mut Vec<PrePath>,
    ) {
        build_kin_prepaths(
            label.target_node,
            label.source_node,
            label.origin_lon,
            label.origin_lat,
            inverse,
            graph,
            pre_paths,
        );
    }

    fn meeting_slack(self, _: &SearchContext, _: &CompiledFastProfile) -> i64 {
        // Allow for speed recovery, kinematic forward/reverse asymmetry, and angular decay.
        let energy_cost = self.half_weight * self.inner.vmax.powi(2) * self.inv_cost0;
        let turn_time = 40.0 + 4.0 * self.inner.turn_angle_decay_time;
        let floor = if self.no_cost { 3_000.0 } else { 100.0 };
        (energy_cost + turn_time * self.pw_over_cost0)
            .ceil()
            .clamp(floor, 10_000.0) as i64
    }

    fn fallback(
        self,
        start: &MatchedWaypoint,
        end: &MatchedWaypoint,
        h_scale: f64,
        node_limit: Option<usize>,
        profile: &CompiledFastProfile,
        ref_track: Option<&OsmTrack>,
        ctx: &mut SearchContext,
        graph: &mut QueryGraph<'_>,
        scratch: &mut SearchScratch,
        eval: &mut EvalScratch,
        pairs: &mut NodePairSet,
        cancel: &Arc<AtomicBool>,
        clock: Option<&Clock>,
    ) -> Result<AstarOutcome> {
        run_astar_kin(
            start, end, h_scale, false, None, ref_track, node_limit, self, ctx, graph, profile,
            scratch, eval, pairs, cancel, clock,
        )
    }
}

#[derive(Clone, Copy)]
struct Endpoint {
    nodes: [PackNode; 2],
    crosspoint: RawCoord,
}

impl Endpoint {
    fn contains_arc(self, source: PackNode, target: PackNode) -> bool {
        self.nodes == [source, target] || self.nodes == [target, source]
    }
}

fn matched_nodes(wp: &MatchedWaypoint) -> Result<[RawCoord; 2]> {
    match (wp.node1, wp.node2) {
        (Some(a), Some(b)) => Ok([a, b]),
        _ => Err(RoutingError::WaypointNotMapped(wp.name.clone())),
    }
}

fn load_endpoint(
    nodes: [RawCoord; 2],
    crosspoint: RawCoord,
    graph: &mut QueryGraph<'_>,
    scratch: &mut SearchScratch,
    eval: &mut EvalScratch,
) -> Result<Option<Endpoint>> {
    let [a, b] = nodes;
    let Some(a) = graph.get_start_node(a, &mut scratch.io_buf, eval)? else {
        return Ok(None);
    };
    let Some(b) = graph.get_start_node(b, &mut scratch.io_buf, eval)? else {
        return Ok(None);
    };
    Ok(Some(Endpoint {
        nodes: [a, b],
        crosspoint,
    }))
}

#[derive(Clone, Copy)]
struct TilePot {
    x0: i32,
    y0: i32,
    v00: f32,
    v10: f32,
    v01: f32,
    v11: f32,
    valid: bool,
}

#[derive(Clone, Copy)]
struct Potentials<'a> {
    start_lon: i32,
    start_lat: i32,
    end_lon: i32,
    end_lat: i32,
    lat_mid: i32,
    kx0: f32,
    kx1: f32,
    kx2: f32,
    ky: f32,
    scale: f32,
    lb_scale: f32,
    greedy: bool,
    alt: Option<(&'a AltIndex, LegAlt)>,
    tile_pots: Option<&'a [TilePot]>,
}

impl<'a> Potentials<'a> {
    fn new(
        start: RawCoord,
        end: RawCoord,
        scale: f64,
        greedy: bool,
        stop_ratio_permille: u32,
        alt: Option<(&'a AltIndex, LegAlt)>,
    ) -> Self {
        fn calc_kx_ky(ilat: i32) -> [f64; 2] {
            let lat = (std::f64::consts::PI / 180.0) * (f64::from(ilat) * 1e-6 - 90.0);
            let cos = lat.cos();
            let cos2 = 2.0 * cos * cos - 1.0;
            let cos3 = 2.0 * cos * cos2 - cos;
            let cos4 = 2.0 * cos * cos3 - cos2;
            let cos5 = 2.0 * cos * cos4 - cos3;
            let kx = (111.41513 * cos - 0.09455 * cos3 + 0.00012 * cos5) * 1e-3;
            let ky = (111.13209 - 0.56605 * cos2 + 0.0012 * cos4) * 1e-3;
            [kx, ky]
        }

        let lat_mid = ((start.ilat + end.ilat) >> 1).clamp(1_000_000, 178_999_999);
        let [kx0, ky] = calc_kx_ky(lat_mid);
        let [kx_hi, _] = calc_kx_ky(lat_mid + 1_000_000);
        let [kx_lo, _] = calc_kx_ky(lat_mid - 1_000_000);
        let kx1 = (kx_hi - kx_lo) * 0.5e-6;
        let kx2 = (kx_hi + kx_lo - 2.0 * kx0) * 0.5e-12;

        Self {
            start_lon: start.ilon,
            start_lat: start.ilat,
            end_lon: end.ilon,
            end_lat: end.ilat,
            lat_mid,
            kx0: kx0 as f32,
            kx1: kx1 as f32,
            kx2: kx2 as f32,
            ky: ky as f32,
            scale: scale as f32,
            lb_scale: if greedy {
                0.999
            } else if stop_ratio_permille < 1_000 {
                // Stage-1 guide pass: tighten upper-bound pruning to match the Stage-1 scale.
                ((scale * 0.90).max(scale.min(1.12)) * 0.999) as f32
            } else {
                (scale.min(1.12) * 0.999) as f32
            },
            greedy,
            alt,
            tile_pots: None,
        }
    }

    #[inline(always)]
    fn fast_dist(self, lon: i32, lat: i32, tlon: i32, tlat: i32) -> f32 {
        let d = (((lat + tlat) >> 1) - self.lat_mid) as f32;
        let kx = self.kx0 + d * (self.kx1 + d * self.kx2);
        let dx = (lon - tlon) as f32 * kx;
        let dy = (lat - tlat) as f32 * self.ky;
        (dx * dx + dy * dy).sqrt()
    }

    #[inline]
    fn key(self, cost: i32, tile_slot: usize, coord: RawCoord, backward: bool) -> i32 {
        self.key_and_bound(cost, tile_slot, coord, backward).0
    }

    /// Returns `(heap_key, lower_bound_total_cost)` with zero `LazyLock`/div, `f32::sqrt`,
    /// optional Tier-2 Coarse ALT lower bounds, and optional Tier-3 MLD tile potentials.
    #[inline(always)]
    fn key_and_bound(
        self,
        cost: i32,
        tile_slot: usize,
        coord: RawCoord,
        backward: bool,
    ) -> (i32, i64) {
        if self.scale == 0.0 && self.alt.is_none() && self.tile_pots.is_none() {
            return (cost, i64::from(cost));
        }
        if self.greedy {
            let rem = if backward {
                self.fast_dist(coord.ilon, coord.ilat, self.start_lon, self.start_lat)
            } else {
                self.fast_dist(coord.ilon, coord.ilat, self.end_lon, self.end_lat)
            };
            let alt_rem = match self.alt {
                Some((alt, ref leg)) => {
                    if backward {
                        alt.lb_from_start(leg, coord) as f32
                    } else {
                        alt.lb_to_end(leg, coord) as f32
                    }
                }
                None => 0.0,
            };
            let h_key = (self.scale * rem).max(alt_rem);
            let h_lb = (self.lb_scale * rem).max(alt_rem);
            let key = cost.saturating_add(h_key.round() as i32);
            let lb = i64::from(cost) + h_lb as i64;
            return (key, lb);
        }
        let d_end = self.fast_dist(coord.ilon, coord.ilat, self.end_lon, self.end_lat);
        let d_start = self.fast_dist(coord.ilon, coord.ilat, self.start_lon, self.start_lat);
        let (alt_end, alt_start) = match self.alt {
            Some((alt, ref leg)) => (
                alt.lb_to_end(leg, coord) as f32,
                alt.lb_from_start(leg, coord) as f32,
            ),
            None => (0.0, 0.0),
        };
        let forward = if let Some(pots) = self.tile_pots
            && let Some(tp) = pots.get(tile_slot)
            && tp.valid
        {
            const INV_TILE_SIZE: f32 = 1.0 / (1_000_000.0 / 32.0);
            let fx = ((coord.ilon - tp.x0) as f32 * INV_TILE_SIZE).clamp(0.0, 1.0);
            let fy = ((coord.ilat - tp.y0) as f32 * INV_TILE_SIZE).clamp(0.0, 1.0);
            let v0 = tp.v00 + fx * (tp.v10 - tp.v00);
            let v1 = tp.v01 + fx * (tp.v11 - tp.v01);
            ((v0 + fy * (v1 - v0)).round() as i32).max(-i32::MAX)
        } else {
            let to_end = (self.scale * d_end).max(alt_end);
            let to_start = (self.scale * d_start).max(alt_start);
            // Keep the range symmetric so negation is exact even for a saturated potential.
            ((0.5 * (to_end - to_start)).round() as i32).max(-i32::MAX)
        };
        let key = cost.saturating_add(if backward { -forward } else { forward });
        let rem_lb = if backward {
            (self.lb_scale * d_start).max(alt_start)
        } else {
            (self.lb_scale * d_end).max(alt_end)
        };
        let lb = i64::from(cost) + rem_lb as i64;
        (key, lb)
    }
}

struct Deadline<'a> {
    clock: Option<&'a Clock>,
    clock_start: Option<u64>,
    #[cfg(not(target_arch = "wasm32"))]
    start: Instant,
}

impl<'a> Deadline<'a> {
    fn new(clock: Option<&'a Clock>) -> Self {
        Self {
            clock,
            clock_start: clock.map(|now| now()),
            #[cfg(not(target_arch = "wasm32"))]
            start: Instant::now(),
        }
    }

    fn elapsed_ms(&self) -> u64 {
        if let (Some(clock), Some(start)) = (self.clock, self.clock_start) {
            return clock().saturating_sub(start);
        }
        #[cfg(not(target_arch = "wasm32"))]
        return self.start.elapsed().as_millis() as u64;
        #[cfg(target_arch = "wasm32")]
        0
    }

    fn check(&self, cancel: &AtomicBool, timeout: Option<u64>) -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            return Err(RoutingError::Cancelled);
        }
        if let Some(timeout) = timeout
            && self.elapsed_ms() > timeout
        {
            return Err(RoutingError::Timeout(timeout));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Meeting {
    forward: u32,
    /// First suffix label after the shared arc in forward order. A sentinel is a direct hit.
    tail: u32,
    estimate: i32,
}

type Meetings = SmallVec<[Meeting; MEETING_LIMIT]>;

fn add_meeting(meetings: &mut Meetings, meeting: Meeting) {
    let index = meetings.partition_point(|m| m.estimate <= meeting.estimate);
    if index == MEETING_LIMIT
        || meetings
            .iter()
            .any(|m| m.forward == meeting.forward && m.tail == meeting.tail)
    {
        return;
    }
    if meetings.len() == MEETING_LIMIT {
        meetings.pop();
    }
    meetings.insert(index, meeting);
}

#[inline(always)]
fn push_label<M: Model>(scratch: &mut SearchScratch, label: M::Label, key: Option<i32>) -> u32 {
    let labels = M::labels_mut(scratch);
    let idx = labels.len() as u32;
    let dir_arc = label.step().dir_arc;
    let fast_dom = label.fast_dom_key();
    labels.push(label);
    scratch.label_dir_arc.push(dir_arc);
    scratch.label_fast_dom.push(fast_dom);
    if let Some(key) = key {
        let arc = dir_arc as usize;
        scratch.next_holder.push(scratch.link_head(arc));
        scratch.set_link_head(arc, idx);
        scratch.heap.push(key, idx);
    } else {
        scratch.next_holder.push(NO_HOLDER);
    }
    idx
}

#[inline(always)]
fn push_closed_chain_label<M: Model>(scratch: &mut SearchScratch, label: M::Label) -> u32 {
    let labels = M::labels_mut(scratch);
    let idx = labels.len() as u32;
    let dir_arc = label.step().dir_arc;
    let fast_dom = label.fast_dom_key();
    labels.push(label);
    scratch.label_dir_arc.push(dir_arc);
    scratch.label_fast_dom.push(fast_dom);
    let arc = dir_arc as usize;
    scratch.next_holder.push(scratch.link_head(arc));
    scratch.set_link_head(arc, idx);
    scratch.mark_closed(arc);
    idx
}

/// Cache-friendly dominance check: reads 4-byte `label_fast_dom` first (16× denser than 64-byte
/// labels), touching `std_labels` only when an existing open label carries elevation hysteresis.
#[inline(always)]
fn is_dominated<M: Model>(scratch: &SearchScratch, cand: M::Label, dir: usize) -> bool {
    let cand_cost = cand.step().cost;
    let cand_exit = i32::from(cand.can_leave_destination());
    let mut holder = scratch.link_head(dir);
    while holder != NO_HOLDER {
        let fd = scratch.label_fast_dom[holder as usize];
        if fd != FAST_DOM_FALLBACK {
            if (fd & 1) == cand_exit && cand_cost > (fd >> 1) {
                return true;
            }
        } else if cand.worse_than(M::labels(scratch)[holder as usize]) {
            return true;
        }
        holder = scratch.next_holder[holder as usize];
    }
    false
}

fn target(coord: RawCoord) -> SegmentTarget {
    SegmentTarget { coord, radius: 1.5 }
}

struct Search<'a, M> {
    model: M,
    profile: &'a CompiledFastProfile,
    ref_track: Option<&'a OsmTrack>,
    potentials: Potentials<'a>,
    endpoints: [Endpoint; 2],
    inverse: bool,
    start_direction_valid: bool,
    greedy: bool,
    stop_ratio_permille: u32,
    initial_upper_bound: Option<i32>,
    allowed_tiles: Option<&'a FxHashSet<(i32, i32)>>,
    corridor_preloaded: bool,
    fast_lane: FastLane,
    exempt_dlon: i32,
    exempt_dlat: i32,
    meetings: Meetings,
    best: Option<(Meeting, i32)>,
    best_validated_estimate: i32,
    last_validate_visits: usize,
}

impl<M: Model> Search<'_, M> {
    #[inline(always)]
    fn fast_lane_exempt(&self, coord: RawCoord) -> bool {
        ((coord.ilon - self.potentials.start_lon).abs() <= self.exempt_dlon
            && (coord.ilat - self.potentials.start_lat).abs() <= self.exempt_dlat)
            || ((coord.ilon - self.potentials.end_lon).abs() <= self.exempt_dlon
                && (coord.ilat - self.potentials.end_lat).abs() <= self.exempt_dlat)
    }

    #[inline(always)]
    fn is_endpoint_tile(&self, slot: usize) -> bool {
        slot == self.endpoints[0].nodes[0].tile_slot()
            || slot == self.endpoints[0].nodes[1].tile_slot()
            || slot == self.endpoints[1].nodes[0].tile_slot()
            || slot == self.endpoints[1].nodes[1].tile_slot()
    }

    #[inline]
    fn effective_upper_bound(&self) -> Option<i32> {
        match (self.best, self.initial_upper_bound) {
            (Some((_, b)), Some(u)) => Some(b.min(u)),
            (Some((_, b)), None) => Some(b),
            (None, Some(u)) => Some(u),
            (None, None) => None,
        }
    }
    fn seed(
        &self,
        backward: bool,
        graph: &QueryGraph<'_>,
        scratch: &mut SearchScratch,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) {
        let endpoint = self.endpoints[usize::from(backward)];
        let [a, b] = endpoint.nodes;
        let env = Transition {
            graph,
            profile: self.profile,
            ref_track: None,
        };
        ctx.inverse_direction = self.inverse ^ backward;
        ctx.start_direction_valid = self.start_direction_valid && !backward;
        for (src, dst) in [(a, b), (b, a)] {
            let seed = M::Label::seed(src, graph.node(src).selev);
            let mut best = None;
            let mut min_radius = f64::INFINITY;
            for arc in arcs(graph, src).filter(|arc| arc.target == dst) {
                ctx.set_waypoint(target(endpoint.crosspoint), None, false);
                let label = self.model.advance(&seed, arc, &[], env, ctx, eval);
                let radius = ctx.active_target.as_ref().map_or(1.5, |wp| wp.radius);
                ctx.unset_waypoint();
                if let Some(label) = label
                    && radius < min_radius
                {
                    min_radius = radius;
                    best = Some(label);
                }
            }
            if let Some(label) = best {
                let key = self.potentials.key(
                    label.step().cost,
                    dst.tile_slot(),
                    graph.node(dst).coord,
                    backward,
                );
                push_label::<M>(scratch, label, Some(key));
            }
        }
        ctx.start_direction_valid = false;
    }

    #[allow(clippy::too_many_arguments)]
    fn consider(
        &mut self,
        forward: u32,
        f: M::Label,
        tail: u32,
        backward: &[M::Label],
        pre_paths: &mut Vec<PrePath>,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) {
        // The forward search clips terminal arcs on relaxation, so routes that meet
        // on the backward seed arc are already recorded as forward direct hits.
        if tail == NO_PARENT {
            return;
        }

        let b = backward[tail as usize];
        let saved_direction = ctx.inverse_direction;
        ctx.inverse_direction = self.inverse;
        let stepped = self.replay_step(f, b, pre_paths, env, ctx, eval);
        ctx.inverse_direction = saved_direction;
        if let Some(stepped) = stepped {
            let remaining = if b.parent() == NO_PARENT {
                0
            } else {
                backward[b.parent() as usize].step().cost
            };
            add_meeting(
                &mut self.meetings,
                Meeting {
                    forward,
                    tail,
                    estimate: stepped.step().cost.saturating_add(remaining),
                },
            );
        }
    }

    fn replay_step(
        &self,
        from: M::Label,
        suffix: M::Label,
        pre_paths: &mut Vec<PrePath>,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) -> Option<M::Label> {
        let step = suffix.step();
        if from.step().target != step.target {
            return None;
        }
        let arc = ArcStep::resolve(env.graph, step.target, step.dir_arc ^ 1)?;
        debug_assert_eq!(arc.target, step.source);
        self.model.prepare(from, self.inverse, env.graph, pre_paths);
        let last = suffix.parent() == NO_PARENT;
        if last {
            ctx.set_waypoint(target(self.endpoints[1].crosspoint), None, true);
        }
        let stepped = self.model.advance(&from, arc, pre_paths, env, ctx, eval);
        if last {
            ctx.unset_waypoint();
        }
        stepped.filter(|s| (!last || s.snapped()) && s.step().cost >= 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn close(
        &mut self,
        idx: u32,
        backward: bool,
        scratch: &mut SearchScratch,
        other: &mut SearchScratch,
        graph: &mut QueryGraph<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) -> Result<()> {
        ctx.inverse_direction = self.inverse ^ backward;
        let label = M::labels(scratch)[idx as usize];
        let step = label.step();
        let dir = step.dir_arc as usize;
        scratch.mark_closed(dir);

        // A closed arc retains its holder chain for meetings. Enqueue and pop both check
        // the closed bit, so the same storage can index open and closed labels.
        scratch.holder_buf.clear();
        let mut holder = scratch.link_head(dir);
        while holder != NO_HOLDER {
            scratch.holder_buf.push(holder);
            holder = scratch.next_holder[holder as usize];
        }

        if !self.corridor_preloaded {
            graph.expand_boundary_neighbors_filtered(
                step.target,
                self.allowed_tiles,
                &mut scratch.io_buf,
                eval,
            )?;
        }
        let env = Transition {
            graph,
            profile: self.profile,
            ref_track: self.ref_track,
        };
        if other.is_closed(dir ^ 1) {
            let mut opposite = other.link_head(dir ^ 1);
            while opposite != NO_HOLDER {
                for &holder in &scratch.holder_buf {
                    let current = M::labels(scratch)[holder as usize];
                    let matched = M::labels(other)[opposite as usize];
                    if backward {
                        self.consider(
                            opposite,
                            matched,
                            current.parent(),
                            M::labels(scratch),
                            &mut other.pre_paths,
                            env,
                            ctx,
                            eval,
                        );
                    } else {
                        self.consider(
                            holder,
                            current,
                            matched.parent(),
                            M::labels(other),
                            &mut scratch.pre_paths,
                            env,
                            ctx,
                            eval,
                        );
                    }
                }
                opposite = other.next_holder[opposite as usize];
            }
        }

        let prune_limit: Option<i64> = self
            .effective_upper_bound()
            .map(|c| i64::from(c) + self.model.meeting_slack(ctx, self.profile));

        self.model
            .prepare(label, ctx.inverse_direction, graph, &mut scratch.pre_paths);
        let end = self.endpoints[usize::from(!backward)];

        let src_slot = step.target.tile_slot();
        let src_local = step.target.local_idx();
        let src_tile = &graph.tiles[src_slot];
        let src_ov = &src_tile.overlay;
        let base_dir_arc = src_tile.base_dir_arc;
        let src_slot_u16 = src_slot as u16;
        let single_holder = scratch.holder_buf.len() == 1;
        let single_idx = if single_holder {
            scratch.holder_buf[0]
        } else {
            0
        };
        let single_origin = if single_holder {
            Some(M::labels(scratch)[single_idx as usize])
        } else {
            None
        };

        // Direct internal CSR slice loop (~98% of relaxations — zero iterator chain, zero tile lookup).
        let endpoint_tile = self.is_endpoint_tile(src_slot);
        let filter_fast_lane = self.fast_lane.is_active()
            && !endpoint_tile
            && !self.fast_lane_exempt(src_ov.raw.nodes[src_local].coord);
        let adj = src_ov.internal_adj(src_local);

        // Post-pop degree-2 chain fast-forwarding: since `step.dir_arc` is ALREADY settled & merged
        // (zero duplicate `advance` work!), walk multi-hop interior pass-through chains in one shot.
        if !endpoint_tile
            && single_holder
            && adj.len() == 2
            && !src_ov.node_has_ext_links(src_local)
            && adj[0].target_local != adj[1].target_local
        {
            let prev_local = step.source.local_idx() as u32;
            if step.source.tile_slot() == src_slot {
                let entry = if adj[0].target_local == prev_local {
                    &adj[1]
                } else {
                    &adj[0]
                };
                if !entry.target_is_dead_end() && (entry.flags & M::PASS_THROUGH_FLAG) != 0 {
                    let fl_ok = if filter_fast_lane {
                        let bi_wp = &src_ov.unique_way_props[entry.prop_idx as usize];
                        let use_rev = ctx.inverse_direction ^ entry.is_reverse();
                        let wp = if use_rev { &bi_wp.rev } else { &bi_wp.fwd };
                        !self.fast_lane.rejects(wp)
                    } else {
                        true
                    };
                    if !fl_ok {
                        return Ok(());
                    }
                    self.close_chain(
                        single_idx,
                        single_origin.unwrap(),
                        src_local as u32,
                        *entry,
                        src_slot_u16,
                        base_dir_arc,
                        backward,
                        filter_fast_lane,
                        prune_limit,
                        scratch,
                        other,
                        env,
                        ctx,
                        eval,
                    );
                    return Ok(());
                }
            }
        }

        for entry in adj {
            // Exact 2-core dead-end tree pruning on non-endpoint tiles (single bit test in register!).
            if !endpoint_tile && entry.target_is_dead_end() {
                continue;
            }
            if filter_fast_lane {
                let bi_wp = &src_ov.unique_way_props[entry.prop_idx as usize];
                let use_rev = ctx.inverse_direction ^ entry.is_reverse();
                let wp = if use_rev { &bi_wp.rev } else { &bi_wp.fwd };
                if self.fast_lane.rejects(wp) {
                    continue;
                }
            }
            let target_node = PackNode::new(src_slot_u16, entry.target_local);
            if target_node == step.source {
                continue;
            }
            let dir =
                (base_dir_arc + (entry.edge_id << 1) + u32::from(entry.is_reverse())) as usize;
            if scratch.is_closed(dir) {
                continue;
            }
            let terminal = endpoint_tile && end.contains_arc(step.target, target_node);
            if endpoint_tile && !terminal {
                let tlocal = entry.target_local as usize;
                if src_ov.node_deg(tlocal) <= 1 && !src_ov.node_has_ext_links(tlocal) {
                    continue;
                }
            }
            let arc = ArcStep {
                target: target_node,
                id: dir as u32,
                owner: src_slot_u16,
                raw_link: entry.raw_link_idx,
                prop: Some(entry.prop_idx),
                has_geom: entry.has_geom(),
                reverse: entry.is_reverse(),
                fast_dist_m: entry.fast_dist_m,
            };
            let target_coord = src_ov.raw.nodes[entry.target_local as usize].coord;
            self.relax_arc(
                arc,
                target_coord,
                terminal,
                backward,
                end,
                prune_limit,
                single_origin.map(|o| (single_idx, o)),
                scratch,
                other,
                env,
                ctx,
                eval,
            );
        }

        // Rare external cross-tile links (~2% of pops).
        if src_ov.node_has_ext_links(src_local) {
            for &eidx in graph.ext_adj_for(step.target) {
                let edge = graph.ext_edges[eidx as usize];
                if !edge.is_complete() {
                    continue;
                }
                let target_node = edge.target(step.target);
                if target_node == step.source {
                    continue;
                }
                let dir = edge.dir_arc(step.target) as usize;
                if scratch.is_closed(dir) {
                    continue;
                }
                if filter_fast_lane {
                    let owner_ov = &graph.tiles[edge.owner_tile as usize].overlay;
                    let raw_link = &owner_ov.raw.links[edge.owner_raw_link as usize];
                    let bi_wp = owner_ov.way_props_for_tag(raw_link.way_tag_id);
                    let use_rev = ctx.inverse_direction ^ edge.is_reverse(step.target);
                    let wp = if use_rev { &bi_wp.rev } else { &bi_wp.fwd };
                    if self.fast_lane.rejects(wp) {
                        continue;
                    }
                }
                let target_coord = graph.node(target_node).coord;
                if let Some(allowed) = self.allowed_tiles {
                    const CORRIDOR_CELL_SIZE: i32 = 1_000_000 / 32;
                    let ilon = target_coord.ilon.rem_euclid(360_000_000);
                    let ilat = target_coord.ilat.clamp(0, 179_999_999);
                    if !allowed.contains(&(ilon / CORRIDOR_CELL_SIZE, ilat / CORRIDOR_CELL_SIZE)) {
                        continue;
                    }
                }
                let terminal = end.contains_arc(step.target, target_node);
                let arc = ArcStep {
                    target: target_node,
                    id: dir as u32,
                    owner: edge.owner_tile,
                    raw_link: edge.owner_raw_link,
                    prop: None,
                    has_geom: true,
                    reverse: edge.is_reverse(step.target),
                    fast_dist_m: 0,
                };
                self.relax_arc(
                    arc,
                    target_coord,
                    terminal,
                    backward,
                    end,
                    prune_limit,
                    single_origin.map(|o| (single_idx, o)),
                    scratch,
                    other,
                    env,
                    ctx,
                    eval,
                );
            }
        }
        Ok(())
    }

    /// Post-pop exact degree-2 chain fast-forwarding (`#[inline(never)]` keeps `close()` compact).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn close_chain(
        &mut self,
        start_holder: u32,
        start_origin: M::Label,
        start_local: u32,
        first_entry: crate::tile::InternalAdjEntry,
        src_slot_u16: u16,
        base_dir_arc: u32,
        backward: bool,
        filter_fast_lane: bool,
        prune_limit: Option<i64>,
        scratch: &mut SearchScratch,
        other: &mut SearchScratch,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) {
        const MAX_CHAIN_HOPS: usize = 32;
        let src_ov = &env.graph.tiles[src_slot_u16 as usize].overlay;
        let mut entry = first_entry;
        let mut prev_local = start_local;
        let mut cur_label = start_origin;
        let mut cur_parent = start_holder;
        let mut has_step = false;
        let mut cur_dir = 0usize;

        for _ in 0..MAX_CHAIN_HOPS {
            if filter_fast_lane && has_step {
                let bi_wp = &src_ov.unique_way_props[entry.prop_idx as usize];
                let use_rev = ctx.inverse_direction ^ entry.is_reverse();
                let wp = if use_rev { &bi_wp.rev } else { &bi_wp.fwd };
                if self.fast_lane.rejects(wp) {
                    return;
                }
            }
            let next_dir =
                (base_dir_arc + (entry.edge_id << 1) + u32::from(entry.is_reverse())) as usize;
            if scratch.is_closed(next_dir) {
                if !has_step {
                    return;
                }
                break;
            }
            let next_arc = ArcStep {
                target: PackNode::new(src_slot_u16, entry.target_local),
                id: next_dir as u32,
                owner: src_slot_u16,
                raw_link: entry.raw_link_idx,
                prop: Some(entry.prop_idx),
                has_geom: entry.has_geom(),
                reverse: entry.is_reverse(),
                fast_dist_m: entry.fast_dist_m,
            };
            let Some(mut next_label) =
                self.model
                    .advance(&cur_label, next_arc, &[], env, ctx, eval)
            else {
                return;
            };
            if next_label.step().cost < 0 {
                return;
            }
            if has_step {
                cur_label.set_parent(cur_parent);
                cur_parent = push_closed_chain_label::<M>(scratch, cur_label);
            }
            next_label.set_parent(cur_parent);
            cur_label = next_label;
            cur_dir = next_dir;
            let cur_local = entry.target_local;
            has_step = true;

            if other.is_closed(cur_dir ^ 1) || (entry.flags & M::PASS_THROUGH_FLAG) == 0 {
                break;
            }
            let adj = src_ov.internal_adj(cur_local as usize);
            let next_entry = if adj.len() == 2 {
                if adj[0].target_local == prev_local {
                    adj[1]
                } else {
                    adj[0]
                }
            } else {
                let mut found = None;
                for &e in adj {
                    if e.target_local != prev_local && !e.target_is_dead_end() {
                        found = Some(e);
                        break;
                    }
                }
                let Some(e) = found else { break };
                e
            };
            prev_local = cur_local;
            entry = next_entry;
        }

        let target_coord = src_ov.raw.nodes[cur_label.step().target.local_idx()].coord;
        let (key, lb) = self.potentials.key_and_bound(
            cur_label.step().cost,
            cur_label.step().target.tile_slot(),
            target_coord,
            backward,
        );
        if let Some(limit) = prune_limit
            && lb > limit
        {
            return;
        }

        if !is_dominated::<M>(scratch, cur_label, cur_dir) {
            let idx = push_label::<M>(scratch, cur_label, Some(key));
            let mut opposite = other.link_head(cur_dir ^ 1);
            while opposite != NO_HOLDER {
                let matched = M::labels(other)[opposite as usize];
                if backward {
                    self.consider(
                        opposite,
                        matched,
                        cur_label.parent(),
                        M::labels(scratch),
                        &mut other.pre_paths,
                        env,
                        ctx,
                        eval,
                    );
                } else {
                    self.consider(
                        idx,
                        cur_label,
                        matched.parent(),
                        M::labels(other),
                        &mut scratch.pre_paths,
                        env,
                        ctx,
                        eval,
                    );
                }
                opposite = other.next_holder[opposite as usize];
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn relax_arc(
        &mut self,
        arc: ArcStep,
        target_coord: RawCoord,
        terminal: bool,
        backward: bool,
        end: Endpoint,
        prune_limit: Option<i64>,
        single: Option<(u32, M::Label)>,
        scratch: &mut SearchScratch,
        other: &mut SearchScratch,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) {
        let dir = arc.id as usize;
        if let Some((holder, origin)) = single {
            // Fast path (>95% of relaxations): single holder on popped arc — zero stack array or loop!
            if terminal {
                ctx.set_waypoint(target(end.crosspoint), None, true);
            }
            let candidate = self
                .model
                .advance(&origin, arc, &scratch.pre_paths, env, ctx, eval);
            if terminal {
                ctx.unset_waypoint();
            }
            let Some(mut best) = candidate else {
                return;
            };
            let cost = best.step().cost;
            if cost < 0 || (terminal && !best.snapped()) {
                return;
            }
            best.set_parent(holder);
            self.accept_relaxed(
                best,
                dir,
                target_coord,
                terminal,
                backward,
                prune_limit,
                scratch,
                other,
                env,
                ctx,
                eval,
            );
            return;
        }

        // General multi-holder path: cost and destination-exit permission both affect dominance.
        let mut best_by_exit: [Option<M::Label>; 2] = [None, None];
        for &holder in &scratch.holder_buf {
            if terminal {
                ctx.set_waypoint(target(end.crosspoint), None, true);
            }
            let origin = M::labels(scratch)[holder as usize];
            let candidate = self
                .model
                .advance(&origin, arc, &scratch.pre_paths, env, ctx, eval);
            if terminal {
                ctx.unset_waypoint();
            }
            let Some(mut candidate) = candidate else {
                continue;
            };
            let cost = candidate.step().cost;
            if cost < 0 || (terminal && !candidate.snapped()) {
                continue;
            }
            let best = &mut best_by_exit[usize::from(candidate.can_leave_destination())];
            if best.is_none_or(|b| cost < b.step().cost) {
                candidate.set_parent(holder);
                *best = Some(candidate);
            }
        }

        for best in best_by_exit.into_iter().flatten() {
            self.accept_relaxed(
                best,
                dir,
                target_coord,
                terminal,
                backward,
                prune_limit,
                scratch,
                other,
                env,
                ctx,
                eval,
            );
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn accept_relaxed(
        &mut self,
        best: M::Label,
        dir: usize,
        target_coord: RawCoord,
        terminal: bool,
        backward: bool,
        prune_limit: Option<i64>,
        scratch: &mut SearchScratch,
        other: &mut SearchScratch,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) {
        if terminal {
            if backward {
                // A direct reverse hit can use the forward seed even while it is open.
                let mut forward = other.link_head(dir ^ 1);
                while forward != NO_HOLDER {
                    let f = M::labels(other)[forward as usize];
                    if f.parent() == NO_PARENT {
                        self.consider(
                            forward,
                            f,
                            best.parent(),
                            M::labels(scratch),
                            &mut other.pre_paths,
                            env,
                            ctx,
                            eval,
                        );
                    }
                    forward = other.next_holder[forward as usize];
                }
            } else {
                let forward = push_label::<M>(scratch, best, None);
                add_meeting(
                    &mut self.meetings,
                    Meeting {
                        forward,
                        tail: NO_PARENT,
                        estimate: best.step().cost,
                    },
                );
            }
            return;
        }

        let (key, lb) = self.potentials.key_and_bound(
            best.step().cost,
            best.step().target.tile_slot(),
            target_coord,
            backward,
        );
        if let Some(limit) = prune_limit
            && lb > limit
        {
            return;
        }

        if !is_dominated::<M>(scratch, best, dir) {
            let idx = push_label::<M>(scratch, best, Some(key));
            // Check edge meetings immediately at relaxation time (against both open and closed
            // opposite labels) so heavy meeting edges (e.g. long MTB tracks / bridges / ferries)
            // are never double-counted in `f_min + b_min` before popping.
            let mut opposite = other.link_head(dir ^ 1);
            while opposite != NO_HOLDER {
                let matched = M::labels(other)[opposite as usize];
                if backward {
                    self.consider(
                        opposite,
                        matched,
                        best.parent(),
                        M::labels(scratch),
                        &mut other.pre_paths,
                        env,
                        ctx,
                        eval,
                    );
                } else {
                    self.consider(
                        idx,
                        best,
                        matched.parent(),
                        M::labels(other),
                        &mut scratch.pre_paths,
                        env,
                        ctx,
                        eval,
                    );
                }
                opposite = other.next_holder[opposite as usize];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn replay_tail(
        &self,
        meeting: Meeting,
        mut state: M::Label,
        backward: &[M::Label],
        pre_paths: &mut Vec<PrePath>,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
        mut record: impl FnMut(GuideStep),
    ) -> Option<i32> {
        let mut tail = meeting.tail;
        while tail != NO_PARENT {
            let suffix = backward[tail as usize];
            state = self.replay_step(state, suffix, pre_paths, env, ctx, eval)?;
            record(state.step());
            tail = suffix.parent();
        }
        state.snapped().then(|| state.step().cost)
    }

    fn validate(
        &mut self,
        forward: &mut SearchScratch,
        backward: &SearchScratch,
        graph: &QueryGraph<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
        total_visits: usize,
    ) {
        if let Some(first) = self.meetings.first() {
            self.best_validated_estimate = self.best_validated_estimate.min(first.estimate);
        }
        self.last_validate_visits = total_visits;
        ctx.inverse_direction = self.inverse;
        let env = Transition {
            graph,
            profile: self.profile,
            ref_track: self.ref_track,
        };
        for meeting in std::mem::take(&mut self.meetings) {
            let label = M::labels(forward)[meeting.forward as usize];
            let cost = self.replay_tail(
                meeting,
                label,
                M::labels(backward),
                &mut forward.pre_paths,
                env,
                ctx,
                eval,
                |_| {},
            );
            if let Some(cost) = cost
                && self.best.is_none_or(|(_, best)| cost < best)
            {
                self.best = Some((meeting, cost));
            }
        }
    }

    fn build_guide(
        &self,
        forward: &mut SearchScratch,
        backward: &SearchScratch,
        graph: &QueryGraph<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) -> Option<GuidePath> {
        let (meeting, _) = self.best?;
        let labels = M::labels(forward);
        let mut steps = Vec::new();
        let mut idx = meeting.forward;
        while idx != NO_PARENT {
            let label = labels[idx as usize];
            steps.push(label.step());
            idx = label.parent();
        }
        steps.reverse();

        ctx.inverse_direction = self.inverse;
        let env = Transition {
            graph,
            profile: self.profile,
            ref_track: self.ref_track,
        };
        let label = labels[meeting.forward as usize];
        let cost = self.replay_tail(
            meeting,
            label,
            M::labels(backward),
            &mut forward.pre_paths,
            env,
            ctx,
            eval,
            |step| steps.push(step),
        )?;
        Some(GuidePath::build(steps, cost, graph))
    }
}

#[allow(clippy::too_many_arguments)]
fn run<M: Model>(
    model: M,
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    cfg: BidirConfig<'_>,
    ref_track: Option<&OsmTrack>,
    ctx: &mut SearchContext,
    graph: &mut QueryGraph<'_>,
    profile: &CompiledFastProfile,
    forward: &mut SearchScratch,
    backward: &mut SearchScratch,
    eval: &mut EvalScratch,
    island_pairs: &mut NodePairSet,
    cancel: &Arc<AtomicBool>,
    clock: Option<&Clock>,
) -> Result<AstarOutcome> {
    let deadline = Deadline::new(clock);
    deadline.check(cancel, ctx.config.timeout_ms)?;
    island_pairs.clear_temp_pairs();
    let start_nodes = matched_nodes(start_wp)?;
    let end_nodes = matched_nodes(end_wp)?;
    let start = start_wp.crosspoint.unwrap_or(start_wp.waypoint);
    let end = end_wp.crosspoint.unwrap_or(end_wp.waypoint);
    let h_scale = if cfg.h_scale.is_finite() {
        cfg.h_scale.max(0.0)
    } else {
        0.0
    };
    if start_nodes == end_nodes || start_nodes == [end_nodes[1], end_nodes[0]] {
        return model.fallback(
            start_wp,
            end_wp,
            h_scale,
            None,
            profile,
            ref_track,
            ctx,
            graph,
            forward,
            eval,
            island_pairs,
            cancel,
            clock,
        );
    }

    let Some(start_endpoint) = load_endpoint(start_nodes, start, graph, forward, eval)? else {
        return Ok(AstarOutcome::NotFound);
    };
    let Some(end_endpoint) = load_endpoint(end_nodes, end, graph, backward, eval)? else {
        return Ok(AstarOutcome::NotFound);
    };

    let airdist_m = start.distance_to(end);
    let alt_leg = cfg
        .alt
        .filter(|a| {
            airdist_m >= 25_000.0
                && !ctx.inverse_direction
                && a.certified
                && a.num_cells > 0
                && ctx
                    .active_nogos
                    .iter()
                    .all(|n| n.weight.is_none_or(|w| w >= 0.0 && w.is_finite()))
        })
        .and_then(|a| {
            let leg = a.prepare_leg(start_nodes, end_nodes);
            let alt_lb = f64::from(a.lb_to_end(&leg, start).max(a.lb_from_start(&leg, end)));
            (alt_lb > 1.08 * h_scale * airdist_m).then_some((a, leg))
        });
    let stop_ratio_permille = cfg.stop_ratio_permille.clamp(800, 1_000);
    let mut potentials = Potentials::new(
        start,
        end,
        h_scale,
        cfg.greedy_guide,
        stop_ratio_permille,
        alt_leg,
    );
    let tile_pots_vec: Vec<TilePot> = if cfg.corridor_preloaded
        && !cfg.greedy_guide
        && let Some(map) = cfg.mld_tile_potentials
    {
        const TILE_SIZE: i32 = 1_000_000 / 32;
        graph
            .tiles
            .iter()
            .map(|t| {
                let raw = &t.overlay.raw;
                let (tx, ty) = (raw.lon_idx, raw.lat_idx);
                if let (Some(&v00), Some(&v10), Some(&v01), Some(&v11)) = (
                    map.get(&(tx, ty)),
                    map.get(&(tx + 1, ty)),
                    map.get(&(tx, ty + 1)),
                    map.get(&(tx + 1, ty + 1)),
                ) {
                    TilePot {
                        x0: tx * TILE_SIZE,
                        y0: ty * TILE_SIZE,
                        v00: v00 as f32,
                        v10: v10 as f32,
                        v01: v01 as f32,
                        v11: v11 as f32,
                        valid: true,
                    }
                } else {
                    TilePot {
                        x0: 0,
                        y0: 0,
                        v00: 0.0,
                        v10: 0.0,
                        v01: 0.0,
                        v11: 0.0,
                        valid: false,
                    }
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    if !tile_pots_vec.is_empty() {
        potentials.tile_pots = Some(&tile_pots_vec);
    }
    let (exempt_dlon, exempt_dlat) = if cfg.fast_lane.is_active() {
        let r = cfg.fast_lane.exempt_radius_m.max(0.0);
        (
            (r / potentials.kx0.max(1e-6)) as i32,
            (r / potentials.ky.max(1e-6)) as i32,
        )
    } else {
        (0, 0)
    };
    let mut search = Search {
        model,
        profile,
        ref_track,
        endpoints: [start_endpoint, end_endpoint],
        potentials,
        inverse: ctx.inverse_direction,
        start_direction_valid: ctx.start_direction_valid,
        greedy: cfg.greedy_guide,
        stop_ratio_permille,
        initial_upper_bound: cfg.initial_upper_bound,
        allowed_tiles: cfg.allowed_tiles,
        corridor_preloaded: cfg.corridor_preloaded,
        fast_lane: cfg.fast_lane,
        exempt_dlon,
        exempt_dlat,
        meetings: SmallVec::new(),
        best: None,
        best_validated_estimate: i32::MAX,
        last_validate_visits: 0,
    };
    let result = if !cfg.greedy_guide && cfg.corridor_preloaded && cfg.parallel_stage2 {
        run_frontiers_parallel(
            &mut search,
            graph,
            forward,
            backward,
            eval,
            ctx,
            island_pairs,
            cancel,
            &deadline,
        )
    } else {
        run_frontiers(
            &mut search,
            graph,
            forward,
            backward,
            eval,
            ctx,
            island_pairs,
            cancel,
            &deadline,
        )
    };
    ctx.inverse_direction = search.inverse;
    ctx.start_direction_valid = search.start_direction_valid;

    match result? {
        AstarOutcome::NotFound
            if cfg.allowed_tiles.is_none()
                && cfg.initial_upper_bound.is_none()
                && !cfg.fast_lane.is_active() =>
        {
            // Backward costs and access checks can depend on the arrival direction and way.
            // First verify the destination isn't a <500-node island (which would otherwise cause
            // forward-only fallback from the main network to expand across the entire map).
            let timeout = ctx.config.timeout_ms;
            deadline.check(cancel, timeout)?;
            if island_pairs.freeze_count() < 5 {
                ctx.inverse_direction = !search.inverse;
                ctx.config.timeout_ms =
                    timeout.map(|limit| limit.saturating_sub(deadline.elapsed_ms()));
                let inv_check = model.fallback(
                    end_wp,
                    start_wp,
                    0.0,
                    Some(MAX_NODES_ISLAND_CHECK),
                    profile,
                    None,
                    ctx,
                    graph,
                    forward,
                    eval,
                    island_pairs,
                    cancel,
                    clock,
                );
                ctx.inverse_direction = search.inverse;
                ctx.config.timeout_ms = timeout;
                match inv_check {
                    Ok(AstarOutcome::Island) => return Ok(AstarOutcome::Island),
                    Err(RoutingError::Timeout(_)) => {
                        return Err(RoutingError::Timeout(timeout.unwrap_or(0)));
                    }
                    Err(e) => return Err(e),
                    Ok(_) => {}
                }
            }
            // Retain a forward-only recovery path when no stitched guide can be validated.
            deadline.check(cancel, timeout)?;
            ctx.config.timeout_ms =
                timeout.map(|limit| limit.saturating_sub(deadline.elapsed_ms()));
            let outcome = model.fallback(
                start_wp,
                end_wp,
                h_scale,
                None,
                profile,
                ref_track,
                ctx,
                graph,
                forward,
                eval,
                island_pairs,
                cancel,
                clock,
            );
            ctx.config.timeout_ms = timeout;
            match outcome {
                Err(RoutingError::Timeout(limit)) => {
                    Err(RoutingError::Timeout(timeout.unwrap_or(limit)))
                }
                _ => outcome,
            }
        }
        outcome => Ok(outcome),
    }
}

/// Records all closed non-destination arcs of an exhausted `< MAX_NODES_ISLAND_CHECK` island
/// frontier into `island_pairs`, plus the endpoint edge and any tile-local dead-end spurs that
/// 2-core pruning skipped during search, so the entire island is blacklisted in one freeze cycle.
#[cold]
fn record_exhausted_island_pairs<M: Model>(
    graph: &QueryGraph<'_>,
    exhausted: &SearchScratch,
    endpoint: Endpoint,
    island_pairs: &mut NodePairSet,
) {
    let mut queue: Vec<PackNode> = Vec::with_capacity(64);
    let mut seen: rustc_hash::FxHashSet<PackNode> = rustc_hash::FxHashSet::default();
    let e0 = endpoint.nodes[0];
    let e1 = endpoint.nodes[1];
    island_pairs.add_temp_pair(
        graph.node(e0).coord.pack_id(),
        graph.node(e1).coord.pack_id(),
    );
    for n in [e0, e1] {
        if seen.insert(n) {
            queue.push(n);
        }
    }
    for label in M::labels(exhausted) {
        let step = label.step();
        if exhausted.is_closed(step.dir_arc as usize) && !label.entered_destination() {
            island_pairs.add_temp_pair(
                graph.node(step.source).coord.pack_id(),
                graph.node(step.target).coord.pack_id(),
            );
            for n in [step.source, step.target] {
                if seen.insert(n) {
                    queue.push(n);
                }
            }
        }
    }
    // Sweep pruned tile-local degree-1 leaf spurs directly attached to already-closed island nodes
    // (never traverse through unclosed nodes/gates so we never blacklist adjacent routable roads).
    let closed_nodes = queue.len();
    for &u in &queue[..closed_nodes] {
        let slot = u.tile_slot();
        if slot >= graph.tiles.len() {
            continue;
        }
        let ov = &graph.tiles[slot].overlay;
        let u_id = ov.raw.nodes[u.local_idx()].coord.pack_id();
        for &entry in ov.internal_adj(u.local_idx()) {
            let t_local = entry.target_local as usize;
            if ov.node_deg(t_local) <= 1 && !ov.node_has_ext_links(t_local) {
                let v_id = ov.raw.nodes[t_local].coord.pack_id();
                island_pairs.add_temp_pair(u_id, v_id);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_frontiers<M: Model>(
    search: &mut Search<'_, M>,
    graph: &mut QueryGraph<'_>,
    forward: &mut SearchScratch,
    backward: &mut SearchScratch,
    eval: &mut EvalScratch,
    ctx: &mut SearchContext,
    island_pairs: &mut NodePairSet,
    cancel: &AtomicBool,
    deadline: &Deadline<'_>,
) -> Result<AstarOutcome> {
    let mut visits = [0usize; 2];
    let mut reverse = false;
    let slack = search.model.meeting_slack(ctx, search.profile);
    let mut had_meeting = false;
    let mut meet_visits: usize = 0;
    let mut polish_pops: usize = 0;
    let mut total_polish_pops: usize = 0;
    forward.reset_pass(graph.total_dir_arcs());
    backward.reset_pass(graph.total_dir_arcs());
    search.seed(false, graph, forward, ctx, eval);
    search.seed(true, graph, backward, ctx, eval);

    loop {
        let total_visits = visits[0] + visits[1];
        if total_visits & 1023 == 0 {
            deadline.check(cancel, ctx.config.timeout_ms)?;
        }
        let f_key = forward.heap.peek_f_cost();
        let b_key = backward.heap.peek_f_cost();

        if search.greedy {
            if search.best.is_none() {
                if !search.meetings.is_empty() {
                    had_meeting = true;
                    search.validate(forward, backward, graph, ctx, eval, total_visits);
                    if search.best.is_some() {
                        meet_visits = total_visits.max(1);
                    }
                }
            } else {
                let ub = search.best.unwrap().1;
                let polish_budget = (meet_visits * 2 / 3).clamp(2_048, 40_000);
                let max_total_polish = (meet_visits * 2).clamp(8_192, 90_000);
                let should_validate = polish_pops >= polish_budget
                    || total_polish_pops >= max_total_polish
                    || search.meetings.first().is_some_and(|m| {
                        i64::from(m.estimate) + 64 < i64::from(ub)
                            && (i64::from(m.estimate) + 256
                                < i64::from(search.best_validated_estimate)
                                || total_visits.saturating_sub(search.last_validate_visits) >= 2048)
                    });
                if should_validate && !search.meetings.is_empty() {
                    had_meeting = true;
                    search.validate(forward, backward, graph, ctx, eval, total_visits);
                    let new_ub = search.best.unwrap().1;
                    if i64::from(new_ub) * 200 < i64::from(ub) * 199 {
                        // Meaningful (>0.5%) route improvement found (e.g. parallel valley/motorway):
                        // reset polish window so the better corridor can refine cleanly.
                        polish_pops = 0;
                    }
                }
                if polish_pops >= polish_budget || total_polish_pops >= max_total_polish {
                    if !search.meetings.is_empty() {
                        search.validate(forward, backward, graph, ctx, eval, total_visits);
                    }
                    break;
                }
                polish_pops += 1;
                total_polish_pops += 1;
            }
        } else {
            let lower_bound = match (f_key, b_key) {
                (Some(f), Some(b)) => i64::from(f) + i64::from(b),
                _ => i64::MAX,
            };
            let stop_ratio = search.stop_ratio_permille;
            let stop_threshold = |ub: i32| {
                if stop_ratio < 1_000 {
                    i64::from(ub) * i64::from(stop_ratio) / 1_000
                } else {
                    i64::from(ub) + slack
                }
            };

            let should_validate = match search.effective_upper_bound() {
                Some(ub) => {
                    lower_bound > stop_threshold(ub)
                        || search.meetings.first().is_some_and(|m| {
                            i64::from(m.estimate) + 64 < i64::from(ub)
                                && (i64::from(m.estimate) + 256
                                    < i64::from(search.best_validated_estimate)
                                    || total_visits.saturating_sub(search.last_validate_visits)
                                        >= 4096)
                        })
                }
                None => !search.meetings.is_empty(),
            };
            if should_validate {
                had_meeting |= !search.meetings.is_empty();
                search.validate(forward, backward, graph, ctx, eval, total_visits);
                if let Some(ub) = search.effective_upper_bound()
                    && lower_bound > stop_threshold(ub)
                {
                    break;
                }
            }
        }

        if f_key.is_none() || b_key.is_none() {
            if !search.meetings.is_empty() {
                had_meeting = true;
                search.validate(forward, backward, graph, ctx, eval, total_visits);
            }
            let exhausted_side = usize::from(f_key.is_some());
            // Do not blacklist a destination road when backward seeding failed immediately
            // or when node access depends on incoming `way:*` vars (where backward arrival
            // evaluates the gate with the wrong way); let forward fallback handle it safely.
            let backward_may_false_fail = exhausted_side == 1
                && (visits[1] == 0 || search.profile.node_uses_foreign_way_vars());
            if !had_meeting
                && search.allowed_tiles.is_none()
                && !search.fast_lane.is_active()
                && !backward_may_false_fail
                && visits[exhausted_side] < MAX_NODES_ISLAND_CHECK
                && island_pairs.freeze_count() < 5
            {
                let exhausted = if exhausted_side == 0 {
                    &*forward
                } else {
                    &*backward
                };
                record_exhausted_island_pairs::<M>(
                    graph,
                    exhausted,
                    search.endpoints[exhausted_side],
                    island_pairs,
                );
                return Ok(AstarOutcome::Island);
            }
            break;
        }

        reverse = match forward.heap.len().cmp(&backward.heap.len()) {
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => !reverse,
        };
        let (scratch, other) = if reverse {
            (&mut *backward, &mut *forward)
        } else {
            (&mut *forward, &mut *backward)
        };
        let Some((_, idx)) = scratch.heap.pop() else {
            break;
        };
        let arc = scratch.label_dir_arc[idx as usize] as usize;
        if !scratch.is_closed(arc) {
            visits[usize::from(reverse)] += 1;
            search.close(idx, reverse, scratch, other, graph, ctx, eval)?;
        }
    }

    forward.last_settled_pops = visits[0];
    backward.last_settled_pops = visits[1];
    deadline.check(cancel, ctx.config.timeout_ms)?;
    Ok(search
        .build_guide(forward, backward, graph, ctx, eval)
        .map_or(AstarOutcome::NotFound, AstarOutcome::Found))
}

/// Read-only search parameters shared lock-free across the two Stage-2 frontier threads.
#[derive(Clone, Copy)]
struct WaveSpec<'a, M> {
    model: M,
    profile: &'a CompiledFastProfile,
    ref_track: Option<&'a OsmTrack>,
    potentials: Potentials<'a>,
    endpoints: [Endpoint; 2],
    inverse: bool,
    allowed_tiles: Option<&'a FxHashSet<(i32, i32)>>,
}

impl<M: Model> WaveSpec<'_, M> {
    #[inline(always)]
    fn is_endpoint_tile(&self, slot: usize) -> bool {
        slot == self.endpoints[0].nodes[0].tile_slot()
            || slot == self.endpoints[0].nodes[1].tile_slot()
            || slot == self.endpoints[1].nodes[0].tile_slot()
            || slot == self.endpoints[1].nodes[1].tile_slot()
    }

    /// Pops up to `budget` unsettled arcs on one frontier completely independently against
    /// immutable `&QueryGraph`, recording closed arcs and terminal hits for wave-end sync.
    #[allow(clippy::too_many_arguments)]
    fn run_wave(
        &self,
        backward: bool,
        budget: usize,
        prune_limit: Option<i64>,
        graph: &QueryGraph<'_>,
        scratch: &mut SearchScratch,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
        closed_out: &mut Vec<u32>,
        terminals_out: &mut Vec<(usize, M::Label)>,
    ) {
        closed_out.clear();
        terminals_out.clear();
        ctx.inverse_direction = self.inverse ^ backward;
        let end = self.endpoints[usize::from(!backward)];
        let env = Transition {
            graph,
            profile: self.profile,
            ref_track: self.ref_track,
        };

        let mut popped = 0usize;
        while popped < budget {
            let Some((_, idx)) = scratch.heap.pop() else {
                break;
            };
            let dir = scratch.label_dir_arc[idx as usize] as usize;
            if scratch.is_closed(dir) {
                continue;
            }
            popped += 1;
            scratch.mark_closed(dir);
            closed_out.push(dir as u32);

            let label = M::labels(scratch)[idx as usize];
            let step = label.step();

            scratch.holder_buf.clear();
            let mut holder = scratch.link_head(dir);
            while holder != NO_HOLDER {
                scratch.holder_buf.push(holder);
                holder = scratch.next_holder[holder as usize];
            }

            self.model
                .prepare(label, ctx.inverse_direction, graph, &mut scratch.pre_paths);

            let src_slot = step.target.tile_slot();
            let src_local = step.target.local_idx();
            let src_tile = &graph.tiles[src_slot];
            let src_ov = &src_tile.overlay;
            let base_dir_arc = src_tile.base_dir_arc;
            let src_slot_u16 = src_slot as u16;
            let single_holder = scratch.holder_buf.len() == 1;
            let single_idx = if single_holder {
                scratch.holder_buf[0]
            } else {
                0
            };
            let single_origin = if single_holder {
                Some(M::labels(scratch)[single_idx as usize])
            } else {
                None
            };

            let endpoint_tile = self.is_endpoint_tile(src_slot);
            let adj = src_ov.internal_adj(src_local);

            if !endpoint_tile
                && single_holder
                && adj.len() == 2
                && !src_ov.node_has_ext_links(src_local)
                && adj[0].target_local != adj[1].target_local
                && step.source.tile_slot() == src_slot
            {
                let prev_local = step.source.local_idx() as u32;
                let entry = if adj[0].target_local == prev_local {
                    &adj[1]
                } else {
                    &adj[0]
                };
                if !entry.target_is_dead_end() && (entry.flags & M::PASS_THROUGH_FLAG) != 0 {
                    self.wave_close_chain(
                        single_idx,
                        single_origin.unwrap(),
                        src_local as u32,
                        *entry,
                        src_slot_u16,
                        base_dir_arc,
                        backward,
                        prune_limit,
                        scratch,
                        closed_out,
                        env,
                        ctx,
                        eval,
                    );
                    continue;
                }
            }

            for entry in adj {
                if !endpoint_tile && entry.target_is_dead_end() {
                    continue;
                }
                let target_node = PackNode::new(src_slot_u16, entry.target_local);
                if target_node == step.source {
                    continue;
                }
                let next_dir =
                    (base_dir_arc + (entry.edge_id << 1) + u32::from(entry.is_reverse())) as usize;
                if scratch.is_closed(next_dir) {
                    continue;
                }
                let terminal = endpoint_tile && end.contains_arc(step.target, target_node);
                if endpoint_tile && !terminal {
                    let tlocal = entry.target_local as usize;
                    if src_ov.node_deg(tlocal) <= 1 && !src_ov.node_has_ext_links(tlocal) {
                        continue;
                    }
                }
                let arc = ArcStep {
                    target: target_node,
                    id: next_dir as u32,
                    owner: src_slot_u16,
                    raw_link: entry.raw_link_idx,
                    prop: Some(entry.prop_idx),
                    has_geom: entry.has_geom(),
                    reverse: entry.is_reverse(),
                    fast_dist_m: entry.fast_dist_m,
                };
                let target_coord = src_ov.raw.nodes[entry.target_local as usize].coord;
                self.wave_relax_arc(
                    arc,
                    target_coord,
                    terminal,
                    backward,
                    end,
                    prune_limit,
                    single_origin.map(|o| (single_idx, o)),
                    scratch,
                    env,
                    ctx,
                    eval,
                    terminals_out,
                );
            }

            if src_ov.node_has_ext_links(src_local) {
                for &eidx in graph.ext_adj_for(step.target) {
                    let edge = graph.ext_edges[eidx as usize];
                    if !edge.is_complete() {
                        continue;
                    }
                    let target_node = edge.target(step.target);
                    if target_node == step.source {
                        continue;
                    }
                    let next_dir = edge.dir_arc(step.target) as usize;
                    if scratch.is_closed(next_dir) {
                        continue;
                    }
                    let target_coord = graph.node(target_node).coord;
                    if let Some(allowed) = self.allowed_tiles {
                        const CORRIDOR_CELL_SIZE: i32 = 1_000_000 / 32;
                        let ilon = target_coord.ilon.rem_euclid(360_000_000);
                        let ilat = target_coord.ilat.clamp(0, 179_999_999);
                        if !allowed
                            .contains(&(ilon / CORRIDOR_CELL_SIZE, ilat / CORRIDOR_CELL_SIZE))
                        {
                            continue;
                        }
                    }
                    let terminal = end.contains_arc(step.target, target_node);
                    let arc = ArcStep {
                        target: target_node,
                        id: next_dir as u32,
                        owner: edge.owner_tile,
                        raw_link: edge.owner_raw_link,
                        prop: None,
                        has_geom: true,
                        reverse: edge.is_reverse(step.target),
                        fast_dist_m: 0,
                    };
                    self.wave_relax_arc(
                        arc,
                        target_coord,
                        terminal,
                        backward,
                        end,
                        prune_limit,
                        single_origin.map(|o| (single_idx, o)),
                        scratch,
                        env,
                        ctx,
                        eval,
                        terminals_out,
                    );
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn wave_close_chain(
        &self,
        start_holder: u32,
        start_origin: M::Label,
        start_local: u32,
        first_entry: crate::tile::InternalAdjEntry,
        src_slot_u16: u16,
        base_dir_arc: u32,
        backward: bool,
        prune_limit: Option<i64>,
        scratch: &mut SearchScratch,
        closed_out: &mut Vec<u32>,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
    ) {
        const MAX_CHAIN_HOPS: usize = 32;
        let src_ov = &env.graph.tiles[src_slot_u16 as usize].overlay;
        let mut entry = first_entry;
        let mut prev_local = start_local;
        let mut cur_label = start_origin;
        let mut cur_parent = start_holder;
        let mut has_step = false;
        let mut cur_dir = 0usize;

        for _ in 0..MAX_CHAIN_HOPS {
            let next_dir =
                (base_dir_arc + (entry.edge_id << 1) + u32::from(entry.is_reverse())) as usize;
            if scratch.is_closed(next_dir) {
                if !has_step {
                    return;
                }
                break;
            }
            let next_arc = ArcStep {
                target: PackNode::new(src_slot_u16, entry.target_local),
                id: next_dir as u32,
                owner: src_slot_u16,
                raw_link: entry.raw_link_idx,
                prop: Some(entry.prop_idx),
                has_geom: entry.has_geom(),
                reverse: entry.is_reverse(),
                fast_dist_m: entry.fast_dist_m,
            };
            let Some(mut next_label) =
                self.model
                    .advance(&cur_label, next_arc, &[], env, ctx, eval)
            else {
                return;
            };
            if next_label.step().cost < 0 {
                return;
            }
            if has_step {
                cur_label.set_parent(cur_parent);
                cur_parent = push_closed_chain_label::<M>(scratch, cur_label);
                closed_out.push(cur_dir as u32);
            }
            next_label.set_parent(cur_parent);
            cur_label = next_label;
            cur_dir = next_dir;
            let cur_local = entry.target_local;
            has_step = true;

            if (entry.flags & M::PASS_THROUGH_FLAG) == 0 {
                break;
            }
            let adj = src_ov.internal_adj(cur_local as usize);
            let next_entry = if adj.len() == 2 {
                if adj[0].target_local == prev_local {
                    adj[1]
                } else {
                    adj[0]
                }
            } else {
                let mut found = None;
                for &e in adj {
                    if e.target_local != prev_local && !e.target_is_dead_end() {
                        found = Some(e);
                        break;
                    }
                }
                let Some(e) = found else { break };
                e
            };
            prev_local = cur_local;
            entry = next_entry;
        }

        let target_coord = src_ov.raw.nodes[cur_label.step().target.local_idx()].coord;
        let (key, lb) = self.potentials.key_and_bound(
            cur_label.step().cost,
            cur_label.step().target.tile_slot(),
            target_coord,
            backward,
        );
        if let Some(limit) = prune_limit
            && lb > limit
        {
            return;
        }
        if !is_dominated::<M>(scratch, cur_label, cur_dir) {
            push_label::<M>(scratch, cur_label, Some(key));
            closed_out.push(cur_dir as u32);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn wave_relax_arc(
        &self,
        arc: ArcStep,
        target_coord: RawCoord,
        terminal: bool,
        backward: bool,
        end: Endpoint,
        prune_limit: Option<i64>,
        single: Option<(u32, M::Label)>,
        scratch: &mut SearchScratch,
        env: Transition<'_>,
        ctx: &mut SearchContext,
        eval: &mut EvalScratch,
        terminals_out: &mut Vec<(usize, M::Label)>,
    ) {
        let dir = arc.id as usize;
        if let Some((holder, origin)) = single {
            if terminal {
                ctx.set_waypoint(target(end.crosspoint), None, true);
            }
            let candidate = self
                .model
                .advance(&origin, arc, &scratch.pre_paths, env, ctx, eval);
            if terminal {
                ctx.unset_waypoint();
            }
            let Some(mut best) = candidate else {
                return;
            };
            let cost = best.step().cost;
            if cost < 0 || (terminal && !best.snapped()) {
                return;
            }
            best.set_parent(holder);
            if terminal {
                terminals_out.push((dir, best));
                return;
            }
            let (key, lb) = self.potentials.key_and_bound(
                cost,
                best.step().target.tile_slot(),
                target_coord,
                backward,
            );
            if let Some(limit) = prune_limit
                && lb > limit
            {
                return;
            }
            if !is_dominated::<M>(scratch, best, dir) {
                push_label::<M>(scratch, best, Some(key));
            }
            return;
        }

        let mut best_by_exit: [Option<M::Label>; 2] = [None, None];
        for &holder in &scratch.holder_buf {
            if terminal {
                ctx.set_waypoint(target(end.crosspoint), None, true);
            }
            let origin = M::labels(scratch)[holder as usize];
            let candidate = self
                .model
                .advance(&origin, arc, &scratch.pre_paths, env, ctx, eval);
            if terminal {
                ctx.unset_waypoint();
            }
            let Some(mut candidate) = candidate else {
                continue;
            };
            let cost = candidate.step().cost;
            if cost < 0 || (terminal && !candidate.snapped()) {
                continue;
            }
            let best = &mut best_by_exit[usize::from(candidate.can_leave_destination())];
            if best.is_none_or(|b| cost < b.step().cost) {
                candidate.set_parent(holder);
                *best = Some(candidate);
            }
        }
        for best in best_by_exit.into_iter().flatten() {
            if terminal {
                terminals_out.push((dir, best));
                continue;
            }
            let (key, lb) = self.potentials.key_and_bound(
                best.step().cost,
                best.step().target.tile_slot(),
                target_coord,
                backward,
            );
            if let Some(limit) = prune_limit
                && lb > limit
            {
                continue;
            }
            if !is_dominated::<M>(scratch, best, dir) {
                push_label::<M>(scratch, best, Some(key));
            }
        }
    }
}

fn clone_search_ctx(ctx: &SearchContext) -> SearchContext {
    SearchContext {
        profile: Arc::clone(&ctx.profile),
        config: ctx.config.clone(),
        all_nogos: ctx.all_nogos.clone(),
        active_nogos: ctx.active_nogos.clone(),
        inverse_direction: ctx.inverse_direction,
        start_direction: ctx.start_direction,
        start_direction_valid: ctx.start_direction_valid,
        active_target: ctx.active_target.clone(),
        pending_endpoint: ctx.pending_endpoint.clone(),
        is_endpoint: ctx.is_endpoint,
    }
}

/// Lock-free 2-thread wave-synced parallel Stage-2 bidirectional A* over a preloaded corridor.
/// Runs Forward on the caller thread and Backward on one persistent scoped worker thread,
/// synchronizing meetings, validation, and bounds every `WAVE_POPS` settled arcs.
#[allow(clippy::too_many_arguments)]
fn run_frontiers_parallel<M: Model>(
    search: &mut Search<'_, M>,
    graph: &QueryGraph<'_>,
    forward: &mut SearchScratch,
    backward: &mut SearchScratch,
    eval: &mut EvalScratch,
    ctx: &mut SearchContext,
    island_pairs: &mut NodePairSet,
    cancel: &AtomicBool,
    deadline: &Deadline<'_>,
) -> Result<AstarOutcome> {
    const WAVE_POPS: usize = 2048;

    let mut visits = [0usize; 2];
    let slack = search.model.meeting_slack(ctx, search.profile);
    let mut had_meeting = false;
    let total_arcs = graph.total_dir_arcs();
    forward.reset_pass(total_arcs);
    backward.reset_pass(total_arcs);
    search.seed(false, graph, forward, ctx, eval);
    search.seed(true, graph, backward, ctx, eval);

    let spec = WaveSpec {
        model: search.model,
        profile: search.profile,
        ref_track: search.ref_track,
        potentials: search.potentials,
        endpoints: search.endpoints,
        inverse: search.inverse,
        allowed_tiles: search.allowed_tiles,
    };

    let mut bwd_ctx = clone_search_ctx(ctx);
    let mut bwd_eval = search.profile.new_scratch();
    let mut f_closed: Vec<u32> = Vec::with_capacity(WAVE_POPS);
    let mut b_closed: Vec<u32> = Vec::with_capacity(WAVE_POPS);
    let mut f_terms: Vec<(usize, M::Label)> = Vec::new();
    let mut b_terms: Vec<(usize, M::Label)> = Vec::new();

    let env = Transition {
        graph,
        profile: search.profile,
        ref_track: search.ref_track,
    };

    loop {
        let total_visits = visits[0] + visits[1];
        deadline.check(cancel, ctx.config.timeout_ms)?;

        let f_key = forward.heap.peek_f_cost();
        let b_key = backward.heap.peek_f_cost();
        let lower_bound = match (f_key, b_key) {
            (Some(f), Some(b)) => i64::from(f) + i64::from(b),
            _ => i64::MAX,
        };

        let should_validate = match search.effective_upper_bound() {
            Some(ub) => {
                lower_bound > i64::from(ub) + slack
                    || search.meetings.first().is_some_and(|m| {
                        i64::from(m.estimate) + 64 < i64::from(ub)
                            && (i64::from(m.estimate) + 256
                                < i64::from(search.best_validated_estimate)
                                || total_visits.saturating_sub(search.last_validate_visits) >= 4096)
                    })
            }
            None => !search.meetings.is_empty(),
        };
        if should_validate {
            had_meeting |= !search.meetings.is_empty();
            search.validate(forward, backward, graph, ctx, eval, total_visits);
            if let Some(ub) = search.effective_upper_bound()
                && lower_bound > i64::from(ub) + slack
            {
                break;
            }
        }

        if f_key.is_none() || b_key.is_none() {
            if !search.meetings.is_empty() {
                had_meeting = true;
                search.validate(forward, backward, graph, ctx, eval, total_visits);
            }
            let exhausted_side = usize::from(f_key.is_some());
            let backward_may_false_fail = exhausted_side == 1
                && (visits[1] == 0 || search.profile.node_uses_foreign_way_vars());
            if !had_meeting
                && search.allowed_tiles.is_none()
                && !backward_may_false_fail
                && visits[exhausted_side] < MAX_NODES_ISLAND_CHECK
                && island_pairs.freeze_count() < 5
            {
                let exhausted = if exhausted_side == 0 {
                    &*forward
                } else {
                    &*backward
                };
                record_exhausted_island_pairs::<M>(
                    graph,
                    exhausted,
                    search.endpoints[exhausted_side],
                    island_pairs,
                );
                return Ok(AstarOutcome::Island);
            }
            break;
        }

        let prune_limit = search.effective_upper_bound().map(|c| i64::from(c) + slack);
        let f_len = forward.heap.len();
        let b_len = backward.heap.len();
        let f_budget = if f_len > b_len.saturating_mul(2) {
            WAVE_POPS / 2
        } else {
            WAVE_POPS
        };
        let b_budget = if b_len > f_len.saturating_mul(2) {
            WAVE_POPS / 2
        } else {
            WAVE_POPS
        };

        // Run both frontiers concurrently over immutable `&QueryGraph` (zero locks, zero races).
        std::thread::scope(|s| {
            let b_handle = s.spawn(|| {
                spec.run_wave(
                    true,
                    b_budget,
                    prune_limit,
                    graph,
                    backward,
                    &mut bwd_ctx,
                    &mut bwd_eval,
                    &mut b_closed,
                    &mut b_terms,
                );
            });
            spec.run_wave(
                false,
                f_budget,
                prune_limit,
                graph,
                forward,
                ctx,
                eval,
                &mut f_closed,
                &mut f_terms,
            );
            let _ = b_handle.join();
        });

        visits[0] += f_closed.len();
        visits[1] += b_closed.len();

        // Process terminal direct hits from both waves.
        for &(_, best) in &f_terms {
            let fwd_idx = push_label::<M>(forward, best, None);
            add_meeting(
                &mut search.meetings,
                Meeting {
                    forward: fwd_idx,
                    tail: NO_PARENT,
                    estimate: best.step().cost,
                },
            );
        }
        for &(dir, best) in &b_terms {
            let mut fh = forward.link_head(dir ^ 1);
            while fh != NO_HOLDER {
                let f = M::labels(forward)[fh as usize];
                if f.parent() == NO_PARENT {
                    search.consider(
                        fh,
                        f,
                        best.parent(),
                        M::labels(backward),
                        &mut forward.pre_paths,
                        env,
                        ctx,
                        eval,
                    );
                }
                fh = forward.next_holder[fh as usize];
            }
        }

        // Exact meeting detection across all newly closed/relaxed arcs against open+closed opposite holders.
        for &d in &f_closed {
            let dir = d as usize;
            let mut bh = backward.link_head(dir ^ 1);
            while bh != NO_HOLDER {
                let matched = M::labels(backward)[bh as usize];
                let mut fh = forward.link_head(dir);
                while fh != NO_HOLDER {
                    let current = M::labels(forward)[fh as usize];
                    search.consider(
                        fh,
                        current,
                        matched.parent(),
                        M::labels(backward),
                        &mut forward.pre_paths,
                        env,
                        ctx,
                        eval,
                    );
                    fh = forward.next_holder[fh as usize];
                }
                bh = backward.next_holder[bh as usize];
            }
        }
        for &d in &b_closed {
            let dir = d as usize;
            let mut fh = forward.link_head(dir ^ 1);
            while fh != NO_HOLDER {
                let matched = M::labels(forward)[fh as usize];
                let mut bh = backward.link_head(dir);
                while bh != NO_HOLDER {
                    let current = M::labels(backward)[bh as usize];
                    search.consider(
                        fh,
                        matched,
                        current.parent(),
                        M::labels(backward),
                        &mut forward.pre_paths,
                        env,
                        ctx,
                        eval,
                    );
                    bh = backward.next_holder[bh as usize];
                }
                fh = forward.next_holder[fh as usize];
            }
        }
    }

    forward.last_settled_pops = visits[0];
    backward.last_settled_pops = visits[1];
    deadline.check(cancel, ctx.config.timeout_ms)?;
    Ok(search
        .build_guide(forward, backward, graph, ctx, eval)
        .map_or(AstarOutcome::NotFound, AstarOutcome::Found))
}
