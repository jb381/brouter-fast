//! Fast waypoint snapping directly on `ProfileOverlay` without re-decoding `.rd5` streams.

use brouter_codec::{AccessType, WaypointMatcher};
use brouter_mapaccess::{
    MapAccessError, MatchedWaypoint, NodePairSet, WaypointMatcherImpl, WaypointType,
};
use brouter_util::RawCoord;
use rustc_hash::FxHashSet;

use crate::profile::EvalScratch;
use crate::search::graph::QueryGraph;
use crate::tile::ProfileOverlay;

const RETRY_RANGE: f64 = 250.0;
const MAX_DYNAMIC_CATCHES: i32 = 20;

/// Feeds all matchable (`AccessType::Normal`) edges of `overlay` to `matcher` in exact RD5
/// decode order, with zero bit-stream re-decoding.
fn match_overlay(
    overlay: &ProfileOverlay,
    graph: &QueryGraph<'_>,
    matcher: &mut WaypointMatcherImpl<'_>,
) {
    let raw = &overlay.raw;
    for link in raw.links.iter() {
        let wp = overlay.way_props_for_tag(link.way_tag_id);
        if wp.access_type < AccessType::Normal {
            continue;
        }
        let n1 = &raw.nodes[link.n1 as usize];
        let c1 = n1.coord;
        let c2 = if link.is_external() {
            raw.ext_coords[link.n2 as usize]
        } else {
            raw.nodes[link.n2 as usize].coord
        };

        if !link.is_reverse() {
            if matcher.start(c1.ilon, c1.ilat, c2.ilon, c2.ilat, wp.allow_start_way) {
                for tp in raw.link_transfer_points(link) {
                    matcher.transfer_node(tp.coord.ilon, tp.coord.ilat);
                }
                matcher.end();
            }
        } else if matcher.start(c1.ilon, c1.ilat, c2.ilon, c2.ilat, wp.allow_start_way) {
            // Reverse external stub: if the forward owner link is already loaded in `graph`,
            // feed its transfer points in reverse order (matching `direct_weave` lines 696-718).
            if let Some(u_pack) = graph.find_loaded_node(c1) {
                for &eidx in graph.ext_adj_for(u_pack) {
                    let e = graph.ext_edges[eidx as usize];
                    if e.is_complete() && e.target_coord(u_pack) == c2 {
                        let tps = graph.transfer_points(e.owner_tile, e.owner_raw_link);
                        for tp in tps.iter().rev() {
                            matcher.transfer_node(tp.coord.ilon, tp.coord.ilat);
                        }
                        break;
                    }
                }
            }
            matcher.end();
        }
    }
}

/// Matches a list of waypoints to their nearest routable edges using `QueryGraph`,
/// preserving exact legacy preload order and dynamic catching-range semantics.
pub fn match_waypoints_to_graph(
    graph: &mut QueryGraph<'_>,
    waypoints: &mut [MatchedWaypoint],
    max_distance: f64,
    island_pairs: &NodePairSet,
    io_buf: &mut Vec<u8>,
    eval_scratch: &mut EvalScratch,
) -> Result<bool, MapAccessError> {
    let wp_coords: Vec<RawCoord> = waypoints.iter().map(|w| w.waypoint).collect();
    let use_dynamic = max_distance < 0.0;

    // In cold (uncached) mode, decode distinct waypoint center tiles in parallel first.
    graph.prefetch_coords_parallel(&wp_coords)?;

    {
        let mut matcher = WaypointMatcherImpl::new(waypoints, max_distance, island_pairs);
        for (idx, &wp) in wp_coords.iter().enumerate() {
            let mut visited: FxHashSet<(i32, i32)> = FxHashSet::default();
            preload_position(
                graph,
                wp,
                12_500,
                1,
                false,
                &mut matcher,
                &mut visited,
                io_buf,
                eval_scratch,
            )?;
            if matcher.needs_retry(idx, RETRY_RANGE) {
                let cell_size = 1_000_000 / 32;
                let max_scale = if use_dynamic { MAX_DYNAMIC_CATCHES } else { 2 };
                preload_position(
                    graph,
                    wp,
                    cell_size,
                    max_scale,
                    use_dynamic,
                    &mut matcher,
                    &mut visited,
                    io_buf,
                    eval_scratch,
                )?;
            }
        }
    }

    if graph.first_file_access_failed {
        return Err(MapAccessError::DatafileNotFound(
            graph
                .first_file_access_name
                .clone()
                .unwrap_or_else(|| "unknown.rd5".into()),
        ));
    }

    let len = waypoints.len();
    for i in 0..len {
        let prev_direct = i > 0 && waypoints[i - 1].wpt_type == WaypointType::Direct;
        if waypoints[i].crosspoint.is_none() {
            if len > 1 && i == len - 1 && prev_direct {
                waypoints[i].crosspoint = Some(waypoints[i].waypoint);
                waypoints[i].wpt_type = WaypointType::Direct;
            } else {
                return Ok(false);
            }
        }
        if len > 1 && i == len - 1 && prev_direct {
            waypoints[i].crosspoint = Some(waypoints[i].waypoint);
            waypoints[i].wpt_type = WaypointType::Direct;
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn preload_position(
    graph: &mut QueryGraph<'_>,
    c: RawCoord,
    d: i32,
    max_scale: i32,
    use_dynamic_range: bool,
    matcher: &mut WaypointMatcherImpl<'_>,
    visited: &mut FxHashSet<(i32, i32)>,
    io_buf: &mut Vec<u8>,
    eval_scratch: &mut EvalScratch,
) -> Result<(), MapAccessError> {
    graph.first_file_access_failed = false;
    graph.first_file_access_name = None;

    let center_key = (c.ilon / (1_000_000 / 32), c.ilat / (1_000_000 / 32));
    if visited.insert(center_key)
        && let Some(slot) = graph.ensure_tile_for(c.ilon, c.ilat, io_buf, eval_scratch)?
    {
        let ov = std::sync::Arc::clone(&graph.tiles[slot as usize].overlay);
        match_overlay(&ov, graph, matcher);
    }
    if graph.first_file_access_failed {
        return Err(MapAccessError::DatafileNotFound(
            graph
                .first_file_access_name
                .clone()
                .unwrap_or_else(|| "unknown.rd5".into()),
        ));
    }

    let mut scale = 1;
    while scale < max_scale {
        for idx_lat in -scale..=scale {
            for idx_lon in -scale..=scale {
                if idx_lon != 0 || idx_lat != 0 {
                    let lon = c.ilon + d * idx_lon;
                    let lat = c.ilat + d * idx_lat;
                    let key = (lon / (1_000_000 / 32), lat / (1_000_000 / 32));
                    if visited.insert(key)
                        && let Some(slot) = graph.ensure_tile_for(lon, lat, io_buf, eval_scratch)?
                    {
                        let ov = std::sync::Arc::clone(&graph.tiles[slot as usize].overlay);
                        match_overlay(&ov, graph, matcher);
                    }
                }
            }
        }
        if use_dynamic_range && matcher.has_match(c.ilon, c.ilat) {
            break;
        }
        scale += 1;
    }
    Ok(())
}
