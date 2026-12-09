//! Specialized monomorphized A* search drivers for `StdModel` and `KinematicModel`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use brouter_core::config::{SearchContext, SegmentTarget};
use brouter_core::error::{Result, RoutingError};
use brouter_core::track::OsmTrack;
use brouter_mapaccess::{MatchedWaypoint, NodePairSet};
use brouter_util::{RawCoord, distance};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::search::graph::QueryGraph;
use crate::search::kernel_kin::{FastKinematicParams, advance_kin, build_kin_prepaths};
use crate::search::kernel_std::advance_std;
use crate::search::scratch::{KinLabel, NO_HOLDER, NO_PARENT, PackNode, SearchScratch, StdLabel};

pub const MAX_NODES_ISLAND_CHECK: usize = 500;

/// One directed step in a discovered guide path (passed from Pass 1 -> Pass 2 -> linear replay).
#[derive(Debug, Clone, Copy)]
pub struct GuideStep {
    pub source: PackNode,
    pub target: PackNode,
    pub dir_arc: u32,
    pub cost: i32,
}

/// Compact guide path returned by Pass 1 / Pass 2 (avoids full `OsmTrack` construction).
#[derive(Debug, Clone)]
pub struct GuidePath {
    pub steps: Vec<GuideStep>,
    pub total_cost: i32,
    /// Map `dir_arc -> (step_idx, cumulative_cost)` for exact arc-level Pass-2 splicing.
    pub link_costs: FxHashMap<u32, (usize, i32)>,
}

impl GuidePath {
    pub fn build(steps: Vec<GuideStep>, total_cost: i32, _graph: &QueryGraph<'_>) -> Self {
        let mut link_costs = FxHashMap::with_capacity_and_hasher(steps.len(), Default::default());
        for (idx, step) in steps.iter().enumerate() {
            link_costs.entry(step.dir_arc).or_insert((idx, step.cost));
        }
        Self {
            steps,
            total_cost,
            link_costs,
        }
    }

    #[inline]
    pub fn link_cost(&self, dir_arc: u32) -> Option<(usize, i32)> {
        self.link_costs.get(&dir_arc).copied()
    }
}

/// Outcome of a single A* pass.
#[derive(Debug)]
pub enum AstarOutcome {
    Found(GuidePath),
    Island,
    NodeLimitReached,
    NotFound,
}

#[derive(Debug, Clone, Copy)]
struct OutgoingArc {
    target: PackNode,
    dir_arc: u32,
    owner_tile: u16,
    raw_link_idx: u32,
    prop_idx_opt: Option<u16>,
    is_reverse: bool,
}

fn find_link_between(
    n1: PackNode,
    n2: PackNode,
    graph: &QueryGraph<'_>,
) -> SmallVec<[OutgoingArc; 4]> {
    let mut out = SmallVec::new();
    let slot = n1.tile_slot();
    let tile = &graph.tiles[slot];
    let ov = &tile.overlay;
    let base = tile.base_dir_arc;
    if n2.tile_slot() == slot {
        let t_local = n2.local_idx() as u32;
        for entry in ov.internal_adj(n1.local_idx()) {
            if entry.target_local == t_local {
                out.push(OutgoingArc {
                    target: n2,
                    dir_arc: base + (entry.edge_id << 1) + u32::from(entry.is_reverse()),
                    owner_tile: slot as u16,
                    raw_link_idx: entry.raw_link_idx,
                    prop_idx_opt: Some(entry.prop_idx),
                    is_reverse: entry.is_reverse(),
                });
            }
        }
    }
    if ov.node_has_ext_links(n1.local_idx()) {
        for &eidx in graph.ext_adj_for(n1) {
            let e = graph.ext_edges[eidx as usize];
            if e.is_complete() && e.target(n1) == n2 {
                out.push(OutgoingArc {
                    target: n2,
                    dir_arc: e.dir_arc(n1),
                    owner_tile: e.owner_tile,
                    raw_link_idx: e.owner_raw_link,
                    prop_idx_opt: None,
                    is_reverse: e.is_reverse(n1),
                });
            }
        }
    }
    out
}

fn reconstruct_std_guide(labels: &[StdLabel], end_idx: usize, graph: &QueryGraph<'_>) -> GuidePath {
    let mut steps = Vec::new();
    let mut cur = end_idx;
    let total_cost = labels[end_idx].cost;
    loop {
        let p = labels[cur];
        steps.push(GuideStep {
            source: p.source_node,
            target: p.target_node,
            dir_arc: p.dir_arc,
            cost: p.cost,
        });
        if p.parent_idx == NO_PARENT {
            break;
        }
        cur = p.parent_idx as usize;
    }
    steps.reverse();
    GuidePath::build(steps, total_cost, graph)
}

fn splice_std_guide(
    labels: &[StdLabel],
    match_idx: usize,
    split_step_idx: usize,
    pe_cost: i32,
    cct: &GuidePath,
    graph: &QueryGraph<'_>,
) -> GuidePath {
    let mut steps = Vec::new();
    let mut cur = match_idx;
    let prefix_cost = labels[match_idx].cost;
    loop {
        let p = labels[cur];
        steps.push(GuideStep {
            source: p.source_node,
            target: p.target_node,
            dir_arc: p.dir_arc,
            cost: p.cost,
        });
        if p.parent_idx == NO_PARENT {
            break;
        }
        cur = p.parent_idx as usize;
    }
    steps.reverse();
    for &step in &cct.steps[split_step_idx + 1..] {
        let mut s = step;
        s.cost = prefix_cost + (step.cost - pe_cost);
        steps.push(s);
    }
    let total_cost = prefix_cost + (cct.total_cost - pe_cost);
    GuidePath::build(steps, total_cost, graph)
}

fn reconstruct_kin_guide(labels: &[KinLabel], end_idx: usize, graph: &QueryGraph<'_>) -> GuidePath {
    let mut steps = Vec::new();
    let mut cur = end_idx;
    let total_cost = labels[end_idx].cost;
    loop {
        let p = labels[cur];
        steps.push(GuideStep {
            source: p.source_node,
            target: p.target_node,
            dir_arc: p.dir_arc,
            cost: p.cost,
        });
        if p.parent_idx == NO_PARENT {
            break;
        }
        cur = p.parent_idx as usize;
    }
    steps.reverse();
    GuidePath::build(steps, total_cost, graph)
}

fn splice_kin_guide(
    labels: &[KinLabel],
    match_idx: usize,
    split_step_idx: usize,
    pe_cost: i32,
    cct: &GuidePath,
    graph: &QueryGraph<'_>,
) -> GuidePath {
    let mut steps = Vec::new();
    let mut cur = match_idx;
    let prefix_cost = labels[match_idx].cost;
    loop {
        let p = labels[cur];
        steps.push(GuideStep {
            source: p.source_node,
            target: p.target_node,
            dir_arc: p.dir_arc,
            cost: p.cost,
        });
        if p.parent_idx == NO_PARENT {
            break;
        }
        cur = p.parent_idx as usize;
    }
    steps.reverse();
    for &step in &cct.steps[split_step_idx + 1..] {
        let mut s = step;
        s.cost = prefix_cost + (step.cost - pe_cost);
        steps.push(s);
    }
    let total_cost = prefix_cost + (cct.total_cost - pe_cost);
    GuidePath::build(steps, total_cost, graph)
}

#[allow(clippy::too_many_arguments)]
fn build_start_std(
    n1: PackNode,
    n2: PackNode,
    start_cp: RawCoord,
    end_cp: RawCoord,
    same_segment: bool,
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    ctx: &mut SearchContext,
    eval_scratch: &mut EvalScratch,
) -> Option<StdLabel> {
    let seed = StdLabel::seed(n1, graph.node(n1).selev);
    let mut best_path: Option<StdLabel> = None;
    let mut min_radius = 1e10f64;

    let pending = same_segment.then_some(SegmentTarget {
        coord: end_cp,
        radius: 1.5,
    });

    for arc in find_link_between(n1, n2, graph) {
        ctx.set_waypoint(
            SegmentTarget {
                coord: start_cp,
                radius: 1.5,
            },
            pending.clone(),
            false,
        );
        let cand = advance_std(
            &seed,
            arc.target,
            arc.dir_arc,
            arc.owner_tile,
            arc.raw_link_idx,
            arc.prop_idx_opt,
            true,
            arc.is_reverse,
            0,
            graph,
            profile,
            ctx,
            None,
            eval_scratch,
        );
        let matched_radius = ctx.active_target.as_ref().map_or(1.5, |t| t.radius);
        let reached_same_seg_end = same_segment && ctx.is_endpoint && matched_radius < 1.5;
        ctx.unset_waypoint();

        if let Some(mut p) = cand {
            let tc = graph.node(n2).coord;
            p.airdistance = if reached_same_seg_end {
                0
            } else {
                distance(tc.ilon, tc.ilat, end_cp.ilon, end_cp.ilat)
                    .round()
                    .max(1.0) as i32
            };
            p.tree_depth = if reached_same_seg_end { 0 } else { 1 };
            if matched_radius < min_radius {
                min_radius = matched_radius;
                best_path = Some(p);
            }
        }
    }

    best_path
}

#[allow(clippy::too_many_arguments)]
fn build_start_kin(
    n1: PackNode,
    n2: PackNode,
    start_cp: RawCoord,
    end_cp: RawCoord,
    same_segment: bool,
    fkm: &FastKinematicParams,
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    ctx: &mut SearchContext,
    eval_scratch: &mut EvalScratch,
) -> Option<KinLabel> {
    let seed = KinLabel::seed(n1, graph.node(n1).selev);
    let mut best_path: Option<KinLabel> = None;
    let mut min_radius = 1e10f64;

    let pending = same_segment.then_some(SegmentTarget {
        coord: end_cp,
        radius: 1.5,
    });

    for arc in find_link_between(n1, n2, graph) {
        ctx.set_waypoint(
            SegmentTarget {
                coord: start_cp,
                radius: 1.5,
            },
            pending.clone(),
            false,
        );
        let cand = advance_kin(
            &seed,
            arc.target,
            arc.dir_arc,
            arc.owner_tile,
            arc.raw_link_idx,
            arc.prop_idx_opt,
            true,
            arc.is_reverse,
            0,
            fkm,
            &[],
            graph,
            profile,
            ctx,
            None,
            eval_scratch,
        );
        let matched_radius = ctx.active_target.as_ref().map_or(1.5, |t| t.radius);
        let reached_same_seg_end = same_segment && ctx.is_endpoint && matched_radius < 1.5;
        ctx.unset_waypoint();

        if let Some(mut p) = cand {
            let tc = graph.node(n2).coord;
            p.airdistance = if reached_same_seg_end {
                0
            } else {
                distance(tc.ilon, tc.ilat, end_cp.ilon, end_cp.ilat)
                    .round()
                    .max(1.0) as i32
            };
            p.tree_depth = if reached_same_seg_end { 0 } else { 1 };
            if matched_radius < min_radius {
                min_radius = matched_radius;
                best_path = Some(p);
            }
        }
    }

    best_path
}

/// High-speed `StdModel` A* pass.
///
/// `admissible_bound_factor`: if `> 0.0` AND `air_distance_cost_factor >= admissible_bound_factor`,
/// enables immediate heap termination when `entry_f_cost > max_total_cost + 100` (when
/// `air_distance_cost_factor == admissible_bound_factor`, every popped `f_cost` is a certified
/// lower bound on total route cost!).
#[allow(clippy::too_many_arguments)]
pub fn run_astar_std(
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    air_distance_cost_factor: f64,
    early_stop_on_f: bool,
    cost_cutting: Option<&GuidePath>,
    ref_track: Option<&OsmTrack>,
    node_limit: Option<usize>,
    ctx: &mut SearchContext,
    graph: &mut QueryGraph<'_>,
    profile: &CompiledFastProfile,
    scratch: &mut SearchScratch,
    eval_scratch: &mut EvalScratch,
    island_pairs: &mut NodePairSet,
    cancel: &Arc<AtomicBool>,
    now_ms: Option<&Arc<dyn Fn() -> u64 + Send + Sync>>,
) -> Result<AstarOutcome> {
    island_pairs.clear_temp_pairs();
    let timeout_ms = ctx.config.timeout_ms;
    #[cfg(not(target_arch = "wasm32"))]
    let pass_start = Instant::now();
    let clock_start_ms = now_ms.map(|f| f());

    let s1_coord = start_wp
        .node1
        .ok_or_else(|| RoutingError::WaypointNotMapped(start_wp.name.clone()))?;
    let s2_coord = start_wp
        .node2
        .ok_or_else(|| RoutingError::WaypointNotMapped(start_wp.name.clone()))?;
    let e1_coord = end_wp
        .node1
        .ok_or_else(|| RoutingError::WaypointNotMapped(end_wp.name.clone()))?;
    let e2_coord = end_wp
        .node2
        .ok_or_else(|| RoutingError::WaypointNotMapped(end_wp.name.clone()))?;
    let end_cp = end_wp.crosspoint.unwrap_or(end_wp.waypoint);
    let start_cp = start_wp.crosspoint.unwrap_or(start_wp.waypoint);

    let start_id1 = s1_coord.pack_id();
    let start_id2 = s2_coord.pack_id();
    let end_id1 = e1_coord.pack_id();
    let end_id2 = e2_coord.pack_id();

    let same_segment = (start_id1 == end_id1 && start_id2 == end_id2)
        || (start_id1 == end_id2 && start_id2 == end_id1);

    let Some(start1) = graph.get_start_node(s1_coord, &mut scratch.io_buf, eval_scratch)? else {
        return Ok(AstarOutcome::NotFound);
    };
    let Some(start2) = graph.get_start_node(s2_coord, &mut scratch.io_buf, eval_scratch)? else {
        return Ok(AstarOutcome::NotFound);
    };

    let start_path1 = build_start_std(
        start1,
        start2,
        start_cp,
        end_cp,
        same_segment,
        graph,
        profile,
        ctx,
        eval_scratch,
    );
    let start_path2 = build_start_std(
        start2,
        start1,
        start_cp,
        end_cp,
        same_segment,
        graph,
        profile,
        ctx,
        eval_scratch,
    );

    scratch.reset_pass(graph.total_dir_arcs());

    for sp in [start_path1, start_path2].into_iter().flatten() {
        let f_cost = sp
            .cost
            .saturating_add((f64::from(sp.airdistance) * air_distance_cost_factor) as i32);
        let d_idx = sp.dir_arc as usize;
        let idx = scratch.std_labels.len() as u32;
        scratch.std_labels.push(sp);
        let prev_head = scratch.link_head(d_idx);
        scratch.next_holder.push(prev_head);
        scratch.set_link_head(d_idx, idx);
        scratch.heap.push(f_cost, idx);
    }

    let mut max_total_cost: i32 = cost_cutting
        .map(|cct| cct.total_cost.saturating_add(100))
        .unwrap_or(1_000_000_000);
    let mut match_path: Option<(u32, usize, i32)> = None;
    let mut nodes_visited = 0usize;
    let consider_tr = ctx.config.consider_turn_restrictions;

    while let Some((entry_f_cost, path_idx)) = scratch.heap.pop() {
        // Early certified stop: if queue priority is a valid lower bound on `g + airdistance`
        // (i.e. `air_distance_cost_factor == 0.0` or `air_distance_cost_factor <= 1.0` with certified bound),
        // once `entry_f_cost > max_total_cost + 100` no remaining entry can survive the cutoff!
        if early_stop_on_f && i64::from(entry_f_cost) > i64::from(max_total_cost) + 100 {
            break;
        }

        if (nodes_visited & 1023) == 0 {
            if cancel.load(AtomicOrdering::Relaxed) {
                return Err(RoutingError::Cancelled);
            }
            if let Some(limit_ms) = timeout_ms {
                if let (Some(clock), Some(start_ms)) = (now_ms, clock_start_ms) {
                    if clock().saturating_sub(start_ms) > limit_ms {
                        return Err(RoutingError::Timeout(limit_ms));
                    }
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    if pass_start.elapsed().as_millis() as u64 > limit_ms {
                        return Err(RoutingError::Timeout(limit_ms));
                    }
                }
            }
        }
        if let Some(limit) = node_limit
            && nodes_visited >= limit
        {
            return Ok(AstarOutcome::NodeLimitReached);
        }

        let entry_idx = path_idx as usize;
        let p = scratch.std_labels[entry_idx];
        if p.airdistance == -1 || p.source_node.is_none() {
            continue;
        }

        let d_idx = p.dir_arc as usize;
        if scratch.is_closed(d_idx) {
            continue;
        }

        nodes_visited += 1;
        let source_node = p.source_node;
        let current_node = p.target_node;
        let source_id64 = graph.node(source_node).coord.pack_id();
        let current_id64 = graph.node(current_node).coord.pack_id();

        if nodes_visited <= MAX_NODES_ISLAND_CHECK && !p.did_enter_destination_area() {
            island_pairs.add_temp_pair(source_id64, current_id64);
        }

        if p.tree_depth != 1 {
            if ((source_id64 == end_id1 && current_id64 == end_id2)
                || (source_id64 == end_id2 && current_id64 == end_id1))
                && p.snapped_endpoint()
            {
                let guide = reconstruct_std_guide(&scratch.std_labels, entry_idx, graph);
                return Ok(AstarOutcome::Found(guide));
            }

            if let Some(cct) = cost_cutting
                && let Some((split_idx, pe_cost)) = cct.link_cost(p.dir_arc)
            {
                let est = p.cost + p.elevation_correction() + (cct.total_cost - pe_cost);
                if est <= max_total_cost {
                    match_path = Some((path_idx, split_idx, pe_cost));
                }
                if est < max_total_cost {
                    max_total_cost = est;
                }
            }
        }

        // Collect all undominated holders on this directed arc and mark closed
        scratch.holder_buf.clear();
        let mut h = scratch.take_link_head(d_idx);
        while h != NO_HOLDER {
            scratch.std_labels[h as usize].airdistance = -1;
            scratch.holder_buf.push(h);
            h = scratch.next_holder[h as usize];
        }
        scratch.mark_closed(d_idx);

        if p.tree_depth > 1 && !consider_tr {
            let rev_idx = d_idx ^ 1;
            if scratch.link_head(rev_idx) == NO_HOLDER {
                scratch.mark_closed(rev_idx);
            }
        }

        if i64::from(p.cost) + i64::from(p.airdistance) > i64::from(max_total_cost) + 100 {
            continue;
        }

        // Zero-cost fast path for 98% interior nodes; loads neighbor tile only on boundary nodes
        graph.expand_boundary_neighbors(current_node, &mut scratch.io_buf, eval_scratch)?;

        let enqueue_limit = i64::from(max_total_cost) + 100;
        let cur_slot = current_node.tile_slot();
        let cur_local = current_node.local_idx();
        let cur_tile = &graph.tiles[cur_slot];
        let cur_ov = &cur_tile.overlay;
        let cur_base = cur_tile.base_dir_arc;
        let cur_is_end = current_id64 == end_id1 || current_id64 == end_id2;

        // Direct CSR iteration over internal outgoing links (zero SmallVec copy!)
        for &entry in cur_ov.internal_adj(cur_local) {
            let next_nid = PackNode::new(cur_slot as u16, entry.target_local);
            if next_nid == source_node {
                continue;
            }
            let next_d_idx =
                (cur_base + (entry.edge_id << 1) + u32::from(entry.is_reverse())) as usize;
            if scratch.is_closed(next_d_idx) {
                continue;
            }
            let t_local = entry.target_local as usize;
            let next_coord = cur_ov.raw.nodes[t_local].coord;
            let is_final_link = cur_is_end && {
                let next_id64 = next_coord.pack_id();
                next_id64 == end_id1 || next_id64 == end_id2
            };
            // Exact dead-end pruning: a degree-1 interior node can never lead anywhere except back.
            // Keep spurs active during the first `MAX_NODES_ISLAND_CHECK` visits so a small island
            // blacklists all of its dead-end spurs in one freeze cycle (matching `brouter-core`).
            if nodes_visited > MAX_NODES_ISLAND_CHECK
                && !is_final_link
                && cur_ov.node_deg(t_local) <= 1
                && !cur_ov.node_has_ext_links(t_local)
            {
                continue;
            }

            let mut best_candidate: Option<StdLabel> = None;
            for i in 0..scratch.holder_buf.len() {
                let hi = scratch.holder_buf[i];
                if is_final_link {
                    ctx.set_waypoint(
                        SegmentTarget {
                            coord: end_cp,
                            radius: 1.5,
                        },
                        None,
                        true,
                    );
                }
                let origin_label = scratch.std_labels[hi as usize];
                let cand = advance_std(
                    &origin_label,
                    next_nid,
                    next_d_idx as u32,
                    cur_slot as u16,
                    entry.raw_link_idx,
                    Some(entry.prop_idx),
                    entry.has_geom(),
                    entry.is_reverse(),
                    entry.fast_dist_m,
                    graph,
                    profile,
                    ctx,
                    ref_track,
                    eval_scratch,
                );
                if is_final_link {
                    ctx.unset_waypoint();
                }
                if let Some(mut c) = cand {
                    if is_final_link && !c.snapped_endpoint() {
                        continue;
                    }
                    if c.cost >= 0 && best_candidate.is_none_or(|b| c.cost < b.cost) {
                        c.parent_idx = hi;
                        best_candidate = Some(c);
                    }
                }
            }

            if let Some(mut best) = best_candidate {
                best.airdistance = if is_final_link {
                    0
                } else {
                    graph.airdist_to(next_coord, end_cp)
                };

                if !is_final_link
                    && i64::from(best.cost) + i64::from(best.airdistance) > enqueue_limit
                {
                    continue;
                }

                let mut dominated = false;
                let mut dom_idx = scratch.link_head(next_d_idx);
                while dom_idx != NO_HOLDER {
                    let dp = scratch.std_labels[dom_idx as usize];
                    if dp.airdistance != -1 && best.definitely_worse_than(dp) {
                        dominated = true;
                        break;
                    }
                    dom_idx = scratch.next_holder[dom_idx as usize];
                }
                if dominated {
                    continue;
                }

                let f_cost = best.cost.saturating_add(
                    (f64::from(best.airdistance) * air_distance_cost_factor) as i32,
                );
                let idx = scratch.std_labels.len() as u32;
                scratch.std_labels.push(best);
                let prev_head = scratch.link_head(next_d_idx);
                scratch.next_holder.push(prev_head);
                scratch.set_link_head(next_d_idx, idx);
                scratch.heap.push(f_cost, idx);
            }
        }

        // External outgoing links (only for ~2% boundary nodes)
        if cur_ov.node_has_ext_links(cur_local) {
            for &eidx in graph.ext_adj_for(current_node) {
                let e = graph.ext_edges[eidx as usize];
                if !e.is_complete() {
                    continue;
                }
                let next_nid = e.target(current_node);
                if next_nid == source_node {
                    continue;
                }
                let next_d_idx = e.dir_arc(current_node) as usize;
                if scratch.is_closed(next_d_idx) {
                    continue;
                }
                let next_coord = graph.node(next_nid).coord;
                let is_final_link = cur_is_end && {
                    let next_id64 = next_coord.pack_id();
                    next_id64 == end_id1 || next_id64 == end_id2
                };

                let mut best_candidate: Option<StdLabel> = None;
                for i in 0..scratch.holder_buf.len() {
                    let hi = scratch.holder_buf[i];
                    if is_final_link {
                        ctx.set_waypoint(
                            SegmentTarget {
                                coord: end_cp,
                                radius: 1.5,
                            },
                            None,
                            true,
                        );
                    }
                    let origin_label = scratch.std_labels[hi as usize];
                    let cand = advance_std(
                        &origin_label,
                        next_nid,
                        next_d_idx as u32,
                        e.owner_tile,
                        e.owner_raw_link,
                        None,
                        true,
                        e.is_reverse(current_node),
                        0,
                        graph,
                        profile,
                        ctx,
                        ref_track,
                        eval_scratch,
                    );
                    if is_final_link {
                        ctx.unset_waypoint();
                    }
                    if let Some(mut c) = cand {
                        if is_final_link && !c.snapped_endpoint() {
                            continue;
                        }
                        if c.cost >= 0 && best_candidate.is_none_or(|b| c.cost < b.cost) {
                            c.parent_idx = hi;
                            best_candidate = Some(c);
                        }
                    }
                }

                if let Some(mut best) = best_candidate {
                    best.airdistance = if is_final_link {
                        0
                    } else {
                        graph.airdist_to(next_coord, end_cp)
                    };

                    if !is_final_link
                        && i64::from(best.cost) + i64::from(best.airdistance) > enqueue_limit
                    {
                        continue;
                    }

                    let mut dominated = false;
                    let mut dom_idx = scratch.link_head(next_d_idx);
                    while dom_idx != NO_HOLDER {
                        let dp = scratch.std_labels[dom_idx as usize];
                        if dp.airdistance != -1 && best.definitely_worse_than(dp) {
                            dominated = true;
                            break;
                        }
                        dom_idx = scratch.next_holder[dom_idx as usize];
                    }
                    if dominated {
                        continue;
                    }

                    let f_cost = best.cost.saturating_add(
                        (f64::from(best.airdistance) * air_distance_cost_factor) as i32,
                    );
                    let idx = scratch.std_labels.len() as u32;
                    scratch.std_labels.push(best);
                    let prev_head = scratch.link_head(next_d_idx);
                    scratch.next_holder.push(prev_head);
                    scratch.set_link_head(next_d_idx, idx);
                    scratch.heap.push(f_cost, idx);
                }
            }
        }
    }

    if let (Some(cct), Some((mp_idx, split_idx, pe_cost))) = (cost_cutting, match_path) {
        return Ok(AstarOutcome::Found(splice_std_guide(
            &scratch.std_labels,
            mp_idx as usize,
            split_idx,
            pe_cost,
            cct,
            graph,
        )));
    }

    if nodes_visited < MAX_NODES_ISLAND_CHECK && island_pairs.freeze_count() < 5 {
        if nodes_visited == 0 {
            island_pairs.add_temp_pair(start_id1, start_id2);
        }
        return Ok(AstarOutcome::Island);
    }

    Ok(AstarOutcome::NotFound)
}

/// High-speed `KinematicModel` / `KinematicNoCostModel` A* pass.
#[allow(clippy::too_many_arguments)]
pub fn run_astar_kin(
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    air_distance_cost_factor: f64,
    early_stop_on_f: bool,
    cost_cutting: Option<&GuidePath>,
    ref_track: Option<&OsmTrack>,
    node_limit: Option<usize>,
    fkm: &FastKinematicParams,
    ctx: &mut SearchContext,
    graph: &mut QueryGraph<'_>,
    profile: &CompiledFastProfile,
    scratch: &mut SearchScratch,
    eval_scratch: &mut EvalScratch,
    island_pairs: &mut NodePairSet,
    cancel: &Arc<AtomicBool>,
    now_ms: Option<&Arc<dyn Fn() -> u64 + Send + Sync>>,
) -> Result<AstarOutcome> {
    island_pairs.clear_temp_pairs();
    let timeout_ms = ctx.config.timeout_ms;
    #[cfg(not(target_arch = "wasm32"))]
    let pass_start = Instant::now();
    let clock_start_ms = now_ms.map(|f| f());

    let s1_coord = start_wp
        .node1
        .ok_or_else(|| RoutingError::WaypointNotMapped(start_wp.name.clone()))?;
    let s2_coord = start_wp
        .node2
        .ok_or_else(|| RoutingError::WaypointNotMapped(start_wp.name.clone()))?;
    let e1_coord = end_wp
        .node1
        .ok_or_else(|| RoutingError::WaypointNotMapped(end_wp.name.clone()))?;
    let e2_coord = end_wp
        .node2
        .ok_or_else(|| RoutingError::WaypointNotMapped(end_wp.name.clone()))?;
    let end_cp = end_wp.crosspoint.unwrap_or(end_wp.waypoint);
    let start_cp = start_wp.crosspoint.unwrap_or(start_wp.waypoint);

    let start_id1 = s1_coord.pack_id();
    let start_id2 = s2_coord.pack_id();
    let end_id1 = e1_coord.pack_id();
    let end_id2 = e2_coord.pack_id();

    let same_segment = (start_id1 == end_id1 && start_id2 == end_id2)
        || (start_id1 == end_id2 && start_id2 == end_id1);

    let Some(start1) = graph.get_start_node(s1_coord, &mut scratch.io_buf, eval_scratch)? else {
        return Ok(AstarOutcome::NotFound);
    };
    let Some(start2) = graph.get_start_node(s2_coord, &mut scratch.io_buf, eval_scratch)? else {
        return Ok(AstarOutcome::NotFound);
    };

    let start_path1 = build_start_kin(
        start1,
        start2,
        start_cp,
        end_cp,
        same_segment,
        fkm,
        graph,
        profile,
        ctx,
        eval_scratch,
    );
    let start_path2 = build_start_kin(
        start2,
        start1,
        start_cp,
        end_cp,
        same_segment,
        fkm,
        graph,
        profile,
        ctx,
        eval_scratch,
    );

    scratch.reset_pass(graph.total_dir_arcs());

    for sp in [start_path1, start_path2].into_iter().flatten() {
        let f_cost = sp
            .cost
            .saturating_add((f64::from(sp.airdistance) * air_distance_cost_factor) as i32);
        let d_idx = sp.dir_arc as usize;
        let idx = scratch.kin_labels.len() as u32;
        scratch.kin_labels.push(sp);
        let prev_head = scratch.link_head(d_idx);
        scratch.next_holder.push(prev_head);
        scratch.set_link_head(d_idx, idx);
        scratch.heap.push(f_cost, idx);
    }

    let mut max_total_cost: i32 = cost_cutting
        .map(|cct| cct.total_cost.saturating_add(100))
        .unwrap_or(1_000_000_000);
    let mut match_path: Option<(u32, usize, i32)> = None;
    let mut nodes_visited = 0usize;
    let consider_tr = ctx.config.consider_turn_restrictions;

    while let Some((entry_f_cost, path_idx)) = scratch.heap.pop() {
        if early_stop_on_f && i64::from(entry_f_cost) > i64::from(max_total_cost) + 100 {
            break;
        }

        if (nodes_visited & 1023) == 0 {
            if cancel.load(AtomicOrdering::Relaxed) {
                return Err(RoutingError::Cancelled);
            }
            if let Some(limit_ms) = timeout_ms {
                if let (Some(clock), Some(start_ms)) = (now_ms, clock_start_ms) {
                    if clock().saturating_sub(start_ms) > limit_ms {
                        return Err(RoutingError::Timeout(limit_ms));
                    }
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    if pass_start.elapsed().as_millis() as u64 > limit_ms {
                        return Err(RoutingError::Timeout(limit_ms));
                    }
                }
            }
        }
        if let Some(limit) = node_limit
            && nodes_visited >= limit
        {
            return Ok(AstarOutcome::NodeLimitReached);
        }

        let entry_idx = path_idx as usize;
        let p = scratch.kin_labels[entry_idx];
        if p.airdistance == -1 || p.source_node.is_none() {
            continue;
        }

        let d_idx = p.dir_arc as usize;
        if scratch.is_closed(d_idx) {
            continue;
        }

        nodes_visited += 1;
        let source_node = p.source_node;
        let current_node = p.target_node;
        let source_id64 = graph.node(source_node).coord.pack_id();
        let current_id64 = graph.node(current_node).coord.pack_id();

        if nodes_visited <= MAX_NODES_ISLAND_CHECK && !p.did_enter_destination_area() {
            island_pairs.add_temp_pair(source_id64, current_id64);
        }

        if p.tree_depth != 1 {
            if ((source_id64 == end_id1 && current_id64 == end_id2)
                || (source_id64 == end_id2 && current_id64 == end_id1))
                && p.snapped_endpoint()
            {
                let guide = reconstruct_kin_guide(&scratch.kin_labels, entry_idx, graph);
                return Ok(AstarOutcome::Found(guide));
            }

            if let Some(cct) = cost_cutting
                && let Some((split_idx, pe_cost)) = cct.link_cost(p.dir_arc)
            {
                let est = p.cost + (cct.total_cost - pe_cost);
                if est <= max_total_cost {
                    match_path = Some((path_idx, split_idx, pe_cost));
                }
                if est < max_total_cost {
                    max_total_cost = est;
                }
            }
        }

        scratch.holder_buf.clear();
        let mut h = scratch.take_link_head(d_idx);
        while h != NO_HOLDER {
            scratch.kin_labels[h as usize].airdistance = -1;
            scratch.holder_buf.push(h);
            h = scratch.next_holder[h as usize];
        }
        scratch.mark_closed(d_idx);

        if p.tree_depth > 1 && !consider_tr {
            let rev_idx = d_idx ^ 1;
            if scratch.link_head(rev_idx) == NO_HOLDER {
                scratch.mark_closed(rev_idx);
            }
        }

        if i64::from(p.cost) + i64::from(p.airdistance) > i64::from(max_total_cost) + 100 {
            continue;
        }

        graph.expand_boundary_neighbors(current_node, &mut scratch.io_buf, eval_scratch)?;

        build_kin_prepaths(
            current_node,
            source_node,
            p.origin_lon,
            p.origin_lat,
            ctx.inverse_direction,
            graph,
            &mut scratch.pre_paths,
        );

        let enqueue_limit = i64::from(max_total_cost) + 100;
        let cur_slot = current_node.tile_slot();
        let cur_local = current_node.local_idx();
        let cur_tile = &graph.tiles[cur_slot];
        let cur_ov = &cur_tile.overlay;
        let cur_base = cur_tile.base_dir_arc;
        let cur_is_end = current_id64 == end_id1 || current_id64 == end_id2;

        for &entry in cur_ov.internal_adj(cur_local) {
            let next_nid = PackNode::new(cur_slot as u16, entry.target_local);
            if next_nid == source_node {
                continue;
            }
            let next_d_idx =
                (cur_base + (entry.edge_id << 1) + u32::from(entry.is_reverse())) as usize;
            if scratch.is_closed(next_d_idx) {
                continue;
            }
            let t_local = entry.target_local as usize;
            let next_coord = cur_ov.raw.nodes[t_local].coord;
            let is_final_link = cur_is_end && {
                let next_id64 = next_coord.pack_id();
                next_id64 == end_id1 || next_id64 == end_id2
            };
            if nodes_visited > MAX_NODES_ISLAND_CHECK
                && !is_final_link
                && cur_ov.node_deg(t_local) <= 1
                && !cur_ov.node_has_ext_links(t_local)
            {
                continue;
            }

            let mut best_candidate: Option<KinLabel> = None;
            for i in 0..scratch.holder_buf.len() {
                let hi = scratch.holder_buf[i];
                if is_final_link {
                    ctx.set_waypoint(
                        SegmentTarget {
                            coord: end_cp,
                            radius: 1.5,
                        },
                        None,
                        true,
                    );
                }
                let origin_label = scratch.kin_labels[hi as usize];
                let cand = advance_kin(
                    &origin_label,
                    next_nid,
                    next_d_idx as u32,
                    cur_slot as u16,
                    entry.raw_link_idx,
                    Some(entry.prop_idx),
                    entry.has_geom(),
                    entry.is_reverse(),
                    entry.fast_dist_m,
                    fkm,
                    &scratch.pre_paths,
                    graph,
                    profile,
                    ctx,
                    ref_track,
                    eval_scratch,
                );
                if is_final_link {
                    ctx.unset_waypoint();
                }
                if let Some(mut c) = cand {
                    if is_final_link && !c.snapped_endpoint() {
                        continue;
                    }
                    if c.cost >= 0 && best_candidate.is_none_or(|b| c.cost < b.cost) {
                        c.parent_idx = hi;
                        best_candidate = Some(c);
                    }
                }
            }

            if let Some(mut best) = best_candidate {
                best.airdistance = if is_final_link {
                    0
                } else {
                    graph.airdist_to(next_coord, end_cp)
                };

                if !is_final_link
                    && i64::from(best.cost) + i64::from(best.airdistance) > enqueue_limit
                {
                    continue;
                }

                let mut dominated = false;
                let mut dom_idx = scratch.link_head(next_d_idx);
                while dom_idx != NO_HOLDER {
                    let dp = scratch.kin_labels[dom_idx as usize];
                    if dp.airdistance != -1 && best.definitely_worse_than(dp) {
                        dominated = true;
                        break;
                    }
                    dom_idx = scratch.next_holder[dom_idx as usize];
                }
                if dominated {
                    continue;
                }

                let f_cost = best.cost.saturating_add(
                    (f64::from(best.airdistance) * air_distance_cost_factor) as i32,
                );
                let idx = scratch.kin_labels.len() as u32;
                scratch.kin_labels.push(best);
                let prev_head = scratch.link_head(next_d_idx);
                scratch.next_holder.push(prev_head);
                scratch.set_link_head(next_d_idx, idx);
                scratch.heap.push(f_cost, idx);
            }
        }

        if cur_ov.node_has_ext_links(cur_local) {
            for &eidx in graph.ext_adj_for(current_node) {
                let e = graph.ext_edges[eidx as usize];
                if !e.is_complete() {
                    continue;
                }
                let next_nid = e.target(current_node);
                if next_nid == source_node {
                    continue;
                }
                let next_d_idx = e.dir_arc(current_node) as usize;
                if scratch.is_closed(next_d_idx) {
                    continue;
                }
                let next_coord = graph.node(next_nid).coord;
                let is_final_link = cur_is_end && {
                    let next_id64 = next_coord.pack_id();
                    next_id64 == end_id1 || next_id64 == end_id2
                };

                let mut best_candidate: Option<KinLabel> = None;
                for i in 0..scratch.holder_buf.len() {
                    let hi = scratch.holder_buf[i];
                    if is_final_link {
                        ctx.set_waypoint(
                            SegmentTarget {
                                coord: end_cp,
                                radius: 1.5,
                            },
                            None,
                            true,
                        );
                    }
                    let origin_label = scratch.kin_labels[hi as usize];
                    let cand = advance_kin(
                        &origin_label,
                        next_nid,
                        next_d_idx as u32,
                        e.owner_tile,
                        e.owner_raw_link,
                        None,
                        true,
                        e.is_reverse(current_node),
                        0,
                        fkm,
                        &scratch.pre_paths,
                        graph,
                        profile,
                        ctx,
                        ref_track,
                        eval_scratch,
                    );
                    if is_final_link {
                        ctx.unset_waypoint();
                    }
                    if let Some(mut c) = cand {
                        if is_final_link && !c.snapped_endpoint() {
                            continue;
                        }
                        if c.cost >= 0 && best_candidate.is_none_or(|b| c.cost < b.cost) {
                            c.parent_idx = hi;
                            best_candidate = Some(c);
                        }
                    }
                }

                if let Some(mut best) = best_candidate {
                    best.airdistance = if is_final_link {
                        0
                    } else {
                        graph.airdist_to(next_coord, end_cp)
                    };

                    if !is_final_link
                        && i64::from(best.cost) + i64::from(best.airdistance) > enqueue_limit
                    {
                        continue;
                    }

                    let mut dominated = false;
                    let mut dom_idx = scratch.link_head(next_d_idx);
                    while dom_idx != NO_HOLDER {
                        let dp = scratch.kin_labels[dom_idx as usize];
                        if dp.airdistance != -1 && best.definitely_worse_than(dp) {
                            dominated = true;
                            break;
                        }
                        dom_idx = scratch.next_holder[dom_idx as usize];
                    }
                    if dominated {
                        continue;
                    }

                    let f_cost = best.cost.saturating_add(
                        (f64::from(best.airdistance) * air_distance_cost_factor) as i32,
                    );
                    let idx = scratch.kin_labels.len() as u32;
                    scratch.kin_labels.push(best);
                    let prev_head = scratch.link_head(next_d_idx);
                    scratch.next_holder.push(prev_head);
                    scratch.set_link_head(next_d_idx, idx);
                    scratch.heap.push(f_cost, idx);
                }
            }
        }
    }

    if let (Some(cct), Some((mp_idx, split_idx, pe_cost))) = (cost_cutting, match_path) {
        return Ok(AstarOutcome::Found(splice_kin_guide(
            &scratch.kin_labels,
            mp_idx as usize,
            split_idx,
            pe_cost,
            cct,
            graph,
        )));
    }

    if nodes_visited < MAX_NODES_ISLAND_CHECK && island_pairs.freeze_count() < 5 {
        if nodes_visited == 0 {
            island_pairs.add_temp_pair(start_id1, start_id2);
        }
        return Ok(AstarOutcome::Island);
    }

    Ok(AstarOutcome::NotFound)
}
