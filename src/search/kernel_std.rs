//! Specialized high-speed `StdModel` link transition kernel with exact parity.

use brouter_core::config::{RoutingConfig, SearchContext};
use brouter_core::track::OsmTrack;
use brouter_mapaccess::is_turn_forbidden;
use brouter_util::{RawCoord, calc_angle, lon_lat_to_meter_scales};

use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::search::graph::QueryGraph;
use crate::search::scratch::{
    CAN_LEAVE_DESTINATION_BIT, HAD_DESTINATION_START_BIT, IS_ON_DESTINATION_BIT, NO_PARENT,
    PATH_START_BIT, PackNode, SNAPPED_ENDPOINT_BIT, StdLabel,
};
use crate::types::{BiWayProps, DirWayProps, NodeEvalResult, TransferPoint};

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

/// Bit-exact `cos_angle` using caller-supplied `[lon2m, lat2m]` meter scales (zero `LazyLock`/div).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn calc_cos_angle_scaled(
    lon0: i32,
    lat0: i32,
    lon1: i32,
    lat1: i32,
    lon2: i32,
    lat2: i32,
    lon2m: f64,
    lat2m: f64,
) -> f64 {
    let dx10 = f64::from(lon1 - lon0) * lon2m;
    let dy10 = f64::from(lat1 - lat0) * lat2m;
    let dx21 = f64::from(lon2 - lon1) * lon2m;
    let dy21 = f64::from(lat2 - lat1) * lat2m;
    let dd = ((dx10 * dx10 + dy10 * dy10) * (dx21 * dx21 + dy21 * dy21)).sqrt();
    if dd == 0.0 {
        1.0
    } else {
        (dy10 * dy21 + dx10 * dx21) / dd
    }
}

/// Bit-exact `cos_angle` matching `brouter_util::calc_angle` while skipping the unused
/// `sinp`/quadrant/4-term polynomial when only `cos_angle` is needed.
#[inline]
pub fn calc_cos_angle(
    lon0: i32,
    lat0: i32,
    lon1: i32,
    lat1: i32,
    lon2: i32,
    lat2: i32,
) -> f64 {
    let [lon2m, lat2m] = lon_lat_to_meter_scales(lat1);
    calc_cos_angle_scaled(lon0, lat0, lon1, lat1, lon2, lat2, lon2m, lat2m)
}

#[inline]
fn interpolate_ele(e1: i16, e2: i16, fraction: f64) -> i16 {
    if e1 == i16::MIN || e2 == i16::MIN {
        i16::MIN
    } else {
        (f64::from(e1) * (1.0 - fraction) + f64::from(e2) * fraction) as i16
    }
}

/// Core per-section `StdModel` cost & hysteresis update (exact parity with `process_std_section`,
/// using precomputed divisors/cutoffs on `DirWayProps` — zero divisions per section!).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn std_section_step(
    cfg: &RoutingConfig,
    wp: &DirWayProps,
    dist: i32,
    delta_h: f64,
    cosangle: f64,
    crossing_turn_extra: i32,
    ehbd: &mut i32,
    ehbu: &mut i32,
) -> f64 {
    let turncost = ((1.0 - cosangle) * f64::from(wp.turn_cost) + 0.2) as i32 + crossing_turn_extra;
    let mut section_cost = f64::from(turncost);

    // Fast path: flat section with empty elevation buffers (common on urban & flat corridors)
    if delta_h == 0.0 && *ehbd == 0 && *ehbu == 0 {
        section_cost += f64::from(dist as f32 * wp.cost_factor + 0.5);
        return section_cost;
    }

    let delta_h_micros = (1_000_000.0 * delta_h) as f32;
    let dist_f = dist as f32;
    *ehbd = (*ehbd as f32 - delta_h_micros - dist_f * wp.downhill_cutoff_10k)
        .clamp(i32::MIN as f32, i32::MAX as f32) as i32;
    *ehbu = (*ehbu as f32 + delta_h_micros - dist_f * wp.uphill_cutoff_10k)
        .clamp(i32::MIN as f32, i32::MAX as f32) as i32;

    let mut downweight = 0.0f32;
    if *ehbd > cfg.elevation_penalty_buffer {
        downweight = 1.0;
        let mut excess = *ehbd - cfg.elevation_penalty_buffer;
        let mut reduce = dist * cfg.elevation_buffer_reduce;
        if reduce > excess {
            downweight = excess as f32 / reduce as f32;
            reduce = excess;
        }
        excess = *ehbd - cfg.elevation_max_buffer;
        if reduce < excess {
            reduce = excess;
        }
        *ehbd -= reduce;
        let mut ele_cost = 0.0f32;
        if wp.downhill_cost_div > 0 {
            ele_cost +=
                (reduce as f32).min(dist_f * wp.downhill_max_slope_10k) / wp.downhill_cost_div as f32;
        }
        if wp.downhill_max_slope_div > 0 {
            ele_cost += (0.0f32).max(reduce as f32 - dist_f * wp.downhill_max_slope_10k)
                / wp.downhill_max_slope_div as f32;
        }
        if ele_cost > 0.0 {
            section_cost += f64::from(ele_cost);
        }
    } else if *ehbd < 0 {
        *ehbd = 0;
    }

    let mut upweight = 0.0f32;
    if *ehbu > cfg.elevation_penalty_buffer {
        upweight = 1.0;
        let mut excess = *ehbu - cfg.elevation_penalty_buffer;
        let mut reduce = dist * cfg.elevation_buffer_reduce;
        if reduce > excess {
            upweight = excess as f32 / reduce as f32;
            reduce = excess;
        }
        excess = *ehbu - cfg.elevation_max_buffer;
        if reduce < excess {
            reduce = excess;
        }
        *ehbu -= reduce;
        let mut ele_cost = 0.0f32;
        if wp.uphill_cost_div > 0 {
            ele_cost +=
                (reduce as f32).min(dist_f * wp.uphill_max_slope_10k) / wp.uphill_cost_div as f32;
        }
        if wp.uphill_max_slope_div > 0 {
            ele_cost += (0.0f32).max(reduce as f32 - dist_f * wp.uphill_max_slope_10k)
                / wp.uphill_max_slope_div as f32;
        }
        if ele_cost > 0.0 {
            section_cost += f64::from(ele_cost);
        }
    } else if *ehbu < 0 {
        *ehbu = 0;
    }

    let eff_cf = wp.eff_uphill_cf * upweight
        + wp.cost_factor * (1.0 - upweight - downweight)
        + wp.eff_downhill_cf * downweight;
    section_cost += f64::from(dist_f * eff_cf + 0.5);
    section_cost
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_target_node_std(
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    eval_scratch: &mut EvalScratch,
    target_node: PackNode,
    owner_tile: u16,
    bi_wp: &BiWayProps,
    use_rev_way: bool,
    node_access_granted: bool,
) -> NodeEvalResult {
    let t_ov = &graph.tiles[target_node.tile_slot()].overlay;
    let n_tag_id = t_ov.raw.nodes[target_node.local_idx()].node_tag_id;
    if n_tag_id == 0 {
        return NodeEvalResult::default();
    }
    if !t_ov.node_props_no_nag.is_empty() {
        return if node_access_granted {
            t_ov.node_props_nag[n_tag_id as usize]
        } else {
            t_ov.node_props_no_nag[n_tag_id as usize]
        };
    }
    // Foreign `way:<var>` fallback
    let owner_ov = &graph.tiles[owner_tile as usize].overlay;
    let foreign_off = if use_rev_way {
        bi_wp.rev_foreign_off
    } else {
        bi_wp.fwd_foreign_off
    };
    let foreign_slice = owner_ov.foreign_outputs_slice(foreign_off, profile.way_output_len());
    let pairs = t_ov.raw.node_tags(n_tag_id);
    profile.evaluate_node_tags(eval_scratch, node_access_granted, pairs, foreign_slice)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn crossing_extra_turncost(
    cfg: &RoutingConfig,
    source_crossing_class: u8,
    old_prio: i32,
    new_prio: i32,
    lon0: i32,
    lat0: i32,
    lon1: i32,
    lat1: i32,
    lon2: i32,
    lat2: i32,
) -> i32 {
    if cfg.bike_mode
        && cfg.consider_crossing
        && source_crossing_class > 0
        && old_prio > 0
        && old_prio >= cfg.crossing_prio_h
        && new_prio <= cfg.crossing_prio_l
    {
        let ci = (source_crossing_class - 1) as usize;
        if ci < 6 {
            let ang = calc_angle(lon0, lat0, lon1, lat1, lon2, lat2);
            if ang.angle_deg < 0.0 {
                return cfg.cost_to_left_from_h[ci];
            } else if ang.angle_deg > 0.0 {
                return cfg.cost_to_right_from_h[ci];
            }
        }
    }
    0
}

/// Ultra-fast `StdModel` link relaxation for Pass 1 / Pass 2 (non-detail mode).
///
/// Handles internal straight edges, internal precomputed multi-section edges, external edges,
/// turn restrictions, nogos, endpoint snapping, and alternative-route reference tracks with exact parity.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn advance_std(
    origin: &StdLabel,
    target_node: PackNode,
    dir_arc: u32,
    owner_tile: u16,
    raw_link_idx: u32,
    prop_idx_opt: Option<u16>,
    has_geom: bool,
    is_reverse: bool,
    fast_dist_m: u8,
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    ctx: &mut SearchContext,
    ref_track: Option<&OsmTrack>,
    eval_scratch: &mut EvalScratch,
) -> Option<StdLabel> {
    let source_node = origin.target_node;
    let src_slot = source_node.tile_slot();
    let dst_slot = target_node.tile_slot();
    let owner_slot = owner_tile as usize;

    let src_tile = &graph.tiles[src_slot].overlay;
    let owner_ov = if owner_slot == src_slot {
        src_tile
    } else {
        &graph.tiles[owner_slot].overlay
    };

    // Fast early reject on `unique_way_props` (L1-resident) BEFORE touching `dst_raw` or `raw.links`!
    let bi_wp = match prop_idx_opt {
        Some(pidx) => &owner_ov.unique_way_props[pidx as usize],
        None => {
            let raw_link = &owner_ov.raw.links[raw_link_idx as usize];
            owner_ov.way_props_for_tag(raw_link.way_tag_id)
        }
    };
    let use_rev_way = ctx.inverse_direction ^ is_reverse;
    let wp = if use_rev_way { &bi_wp.rev } else { &bi_wp.fwd };

    // Early reject forbidden cost_factor before any node or geometry access
    if wp.cost_factor > 9998.0 {
        return None;
    }

    let dst_tile = if dst_slot == src_slot {
        src_tile
    } else {
        &graph.tiles[dst_slot].overlay
    };
    let src_raw = &src_tile.raw.nodes[source_node.local_idx()];
    let dst_raw = &dst_tile.raw.nodes[target_node.local_idx()];

    let mut path = *origin;
    path.airdistance = 0;
    path.source_node = source_node;
    path.target_node = target_node;
    path.dir_arc = dir_arc;
    path.tree_depth = origin.tree_depth.saturating_add(1);
    path.parent_idx = NO_PARENT;
    path.set_bit(SNAPPED_ENDPOINT_BIT, false);

    let is_traffic_backbone = path.cost == 0 && wp.is_traffic_backbone();
    let last_prio = i32::from(path.priority_classifier);
    path.priority_classifier = wp.priority_classifier as i16;

    // Initial cost on classifier change
    let new_classifier = wp.initial_classifier;
    let new_initial_cost = wp.initial_cost;
    if new_classifier != 0.0
        && path.last_classifier != 0.0
        && (new_classifier - path.last_classifier).abs() > 0.0005
    {
        let ic = if ctx.inverse_direction {
            path.last_initial_cost
        } else {
            new_initial_cost
        };
        if ic >= 1_000_000.0 {
            return None;
        }
        path.cost += ic as i32;
    }
    path.last_classifier = new_classifier;
    path.last_initial_cost = new_initial_cost;

    // Destination-only access logic (bit 64 in classifier_mask)
    let new_dest = wp.is_destination_only();
    let old_dest = path.get_bit(IS_ON_DESTINATION_BIT);
    if path.get_bit(PATH_START_BIT) {
        path.set_bit(PATH_START_BIT, false);
        path.set_bit(CAN_LEAVE_DESTINATION_BIT, new_dest);
        path.set_bit(HAD_DESTINATION_START_BIT, new_dest);
    } else if old_dest && !new_dest {
        if path.get_bit(CAN_LEAVE_DESTINATION_BIT) {
            path.set_bit(CAN_LEAVE_DESTINATION_BIT, false);
        } else {
            return None;
        }
    }
    path.set_bit(IS_ON_DESTINATION_BIT, new_dest);

    let tps: &[TransferPoint] = if has_geom {
        owner_ov
            .raw
            .link_transfer_points(&owner_ov.raw.links[raw_link_idx as usize])
    } else {
        &[]
    };
    let n_sections = tps.len() + 1;

    // First target coordinate for turn restriction & first-section angle
    let first_pt = if tps.is_empty() {
        dst_raw.coord
    } else if is_reverse {
        tps[tps.len() - 1].coord
    } else {
        tps[0].coord
    };

    let mut lon0 = origin.origin_lon;
    let mut lat0 = origin.origin_lat;
    let is_startpoint = lon0 == -1 && lat0 == -1;

    // Turn restriction check on first section
    if ctx.config.consider_turn_restrictions && !is_startpoint && src_raw.has_restrictions() {
        let restrictions = src_tile.raw.node_restrictions(src_raw);
        let bike_or_foot = ctx.config.bike_mode || ctx.config.foot_mode;
        let forbidden = if ctx.inverse_direction {
            is_turn_forbidden(
                restrictions,
                first_pt.ilon,
                first_pt.ilat,
                lon0,
                lat0,
                bike_or_foot,
                ctx.config.car_mode,
            )
        } else {
            is_turn_forbidden(
                restrictions,
                lon0,
                lat0,
                first_pt.ilon,
                first_pt.ilat,
                bike_or_foot,
                ctx.config.car_mode,
            )
        };
        if forbidden {
            return None;
        }
    }

    // Update divisors on path state (matching process_std_section)
    path.downhill_cost_div = wp.downhill_cost_div;
    path.uphill_cost_div = wp.uphill_cost_div;

    let src_crossing_class = if src_raw.node_tag_id != 0 {
        src_tile.node_crossing_class[src_raw.node_tag_id as usize]
    } else {
        0
    };

    let fast_geometry = ctx.active_nogos.is_empty() && ctx.active_target.is_none();

    let link_dist_total: i32;
    if fast_geometry && n_sections == 1 {
        // === HOTTEST PATH (~70% of all edges): straight edge, no nogos, no endpoint snap ===
        let lon1 = src_raw.coord.ilon;
        let lat1 = src_raw.coord.ilat;
        let lon2 = dst_raw.coord.ilon;
        let lat2 = dst_raw.coord.ilat;
        path.origin_lon = lon1;
        path.origin_lat = lat1;

        let dist = if fast_dist_m != 0 {
            i32::from(fast_dist_m)
        } else {
            src_tile.raw.distance_rounded(lon1, lat1, lon2, lat2)
        };
        link_dist_total = dist;

        let (cosangle, crossing_extra) = if is_startpoint {
            if ctx.start_direction_valid {
                if let Some(sd) = ctx.start_direction {
                    let dir = f64::from(sd) * DEG_TO_RAD;
                    let [lon2m, lat2m] = src_tile.raw.meter_scales(lat1);
                    lon0 = lon1 - (1000.0 * dir.sin() / lon2m) as i32;
                    lat0 = lat1 - (1000.0 * dir.cos() / lat2m) as i32;
                }
                let [lon2m, lat2m] = src_tile.raw.meter_scales(lat1);
                let ca = calc_cos_angle_scaled(lon0, lat0, lon1, lat1, lon2, lat2, lon2m, lat2m);
                let cx = crossing_extra_turncost(
                    &ctx.config,
                    src_crossing_class,
                    last_prio,
                    wp.priority_classifier,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    lon2,
                    lat2,
                );
                (ca, cx)
            } else {
                // Start without heading: collinear => cosangle = 1.0, angle = 0.0
                (1.0, 0)
            }
        } else {
            let ca = if wp.turn_cost == 0.0 {
                1.0
            } else {
                let [lon2m, lat2m] = src_tile.raw.meter_scales(lat1);
                calc_cos_angle_scaled(lon0, lat0, lon1, lat1, lon2, lat2, lon2m, lat2m)
            };
            let cx = if src_crossing_class != 0 {
                crossing_extra_turncost(
                    &ctx.config,
                    src_crossing_class,
                    last_prio,
                    wp.priority_classifier,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    lon2,
                    lat2,
                )
            } else {
                0
            };
            (ca, cx)
        };

        let ele1 = origin.selev;
        let mut ele2 = dst_raw.selev;
        let mut delta_h = 0.0;
        if ele2 == i16::MIN {
            ele2 = ele1;
        }
        if ele1 != i16::MIN {
            delta_h = f64::from(i32::from(ele2) - i32::from(ele1)) / 4.0;
            if ctx.inverse_direction {
                delta_h = -delta_h;
            }
        }

        let mut section_cost = std_section_step(
            &ctx.config,
            wp,
            dist,
            delta_h,
            cosangle,
            crossing_extra,
            &mut path.ehbd,
            &mut path.ehbu,
        );
        if section_cost < 0.0 || section_cost + f64::from(path.cost) >= 2_000_000_000.0 {
            return None;
        }
        if is_traffic_backbone {
            section_cost = 0.0;
        }
        path.cost += section_cost as i32;
        path.selev = ele2;
    } else if fast_geometry {
        // === MULTI-SECTION FAST PATH: direct L1 arithmetic on contiguous TransferPoints ===
        let mut lon1 = src_raw.coord.ilon;
        let mut lat1 = src_raw.coord.ilat;
        let mut ele1 = origin.selev;
        let mut total_d = 0i32;

        for nsection in 0..n_sections {
            path.origin_lon = lon1;
            path.origin_lat = lat1;

            let (lon2, lat2, orig_ele2) = if nsection < tps.len() {
                let tp = if is_reverse {
                    tps[tps.len() - 1 - nsection]
                } else {
                    tps[nsection]
                };
                (tp.coord.ilon, tp.coord.ilat, tp.selev)
            } else {
                (dst_raw.coord.ilon, dst_raw.coord.ilat, dst_raw.selev)
            };

            let dist = src_tile.raw.distance_rounded(lon1, lat1, lon2, lat2);
            total_d += dist;

            let (cosangle, crossing_extra) = if nsection == 0 && is_startpoint {
                if ctx.start_direction_valid {
                    if let Some(sd) = ctx.start_direction {
                        let dir = f64::from(sd) * DEG_TO_RAD;
                        let [lon2m, lat2m] = src_tile.raw.meter_scales(lat1);
                        lon0 = lon1 - (1000.0 * dir.sin() / lon2m) as i32;
                        lat0 = lat1 - (1000.0 * dir.cos() / lat2m) as i32;
                    }
                    let [lon2m, lat2m] = src_tile.raw.meter_scales(lat1);
                    let ca = calc_cos_angle_scaled(lon0, lat0, lon1, lat1, lon2, lat2, lon2m, lat2m);
                    let cx = crossing_extra_turncost(
                        &ctx.config,
                        src_crossing_class,
                        last_prio,
                        wp.priority_classifier,
                        lon0,
                        lat0,
                        lon1,
                        lat1,
                        lon2,
                        lat2,
                    );
                    (ca, cx)
                } else {
                    (1.0, 0)
                }
            } else {
                let ca = if wp.turn_cost == 0.0 {
                    1.0
                } else {
                    let [lon2m, lat2m] = src_tile.raw.meter_scales(lat1);
                    calc_cos_angle_scaled(lon0, lat0, lon1, lat1, lon2, lat2, lon2m, lat2m)
                };
                let cx = if nsection == 0 && src_crossing_class != 0 {
                    crossing_extra_turncost(
                        &ctx.config,
                        src_crossing_class,
                        last_prio,
                        wp.priority_classifier,
                        lon0,
                        lat0,
                        lon1,
                        lat1,
                        lon2,
                        lat2,
                    )
                } else {
                    0
                };
                (ca, cx)
            };

            let mut ele2 = orig_ele2;
            let mut delta_h = 0.0;
            if ele2 == i16::MIN {
                ele2 = ele1;
            }
            if ele1 != i16::MIN {
                delta_h = f64::from(i32::from(ele2) - i32::from(ele1)) / 4.0;
                if ctx.inverse_direction {
                    delta_h = -delta_h;
                }
            }

            let mut section_cost = std_section_step(
                &ctx.config,
                wp,
                dist,
                delta_h,
                cosangle,
                crossing_extra,
                &mut path.ehbd,
                &mut path.ehbu,
            );
            if section_cost < 0.0 || section_cost + f64::from(path.cost) >= 2_000_000_000.0 {
                return None;
            }
            if is_traffic_backbone {
                section_cost = 0.0;
            }
            path.cost += section_cost as i32;

            lon0 = lon1;
            lat0 = lat1;
            lon1 = lon2;
            lat1 = lat2;
            ele1 = ele2;
        }
        path.selev = ele1;
        link_dist_total = total_d;
    } else {
        // === EXACT FALLBACK: active nogos or start/endpoint snap ===
        return advance_std_exact_slow(
            path,
            src_raw.coord,
            dst_raw.coord,
            dst_raw.selev,
            tps,
            is_reverse,
            origin.selev,
            lon0,
            lat0,
            last_prio,
            src_crossing_class,
            is_traffic_backbone,
            wp,
            bi_wp,
            use_rev_way,
            owner_tile,
            target_node,
            graph,
            profile,
            ctx,
            ref_track,
            eval_scratch,
        );
    }

    // Reference track penalty for alternative routes
    if let Some(rt) = ref_track
        && rt.contains_node(dst_raw.coord.pack_id())
        && rt.contains_node(src_raw.coord.pack_id())
    {
        path.cost += link_dist_total;
    }

    // Target node cost evaluation (O(1) array load when no foreign way vars!)
    if dst_raw.has_tags() {
        let nb = eval_target_node_std(
            graph,
            profile,
            eval_scratch,
            target_node,
            owner_tile,
            bi_wp,
            use_rev_way,
            wp.node_access_granted(),
        );
        if nb.initial_cost >= 1_000_000.0 {
            return None;
        }
        if f64::from(nb.initial_cost) + f64::from(path.cost) >= 2_000_000_000.0 {
            return None;
        }
        path.cost += nb.initial_cost as i32;
    }

    Some(path)
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn advance_std_exact_slow(
    mut path: StdLabel,
    src_coord: RawCoord,
    dst_coord: RawCoord,
    dst_selev: i16,
    tps: &[TransferPoint],
    is_reverse: bool,
    origin_selev: i16,
    mut lon0: i32,
    mut lat0: i32,
    last_prio: i32,
    src_crossing_class: u8,
    is_traffic_backbone: bool,
    wp: &DirWayProps,
    bi_wp: &BiWayProps,
    use_rev_way: bool,
    owner_tile: u16,
    target_node: PackNode,
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    ctx: &mut SearchContext,
    ref_track: Option<&OsmTrack>,
    eval_scratch: &mut EvalScratch,
) -> Option<StdLabel> {
    let mut lon1 = src_coord.ilon;
    let mut lat1 = src_coord.ilat;
    let mut ele1 = origin_selev;
    let mut link_dist_total = 0i32;
    let mut nogo_cost = 0.0f64;
    let n_sections = tps.len() + 1;

    for nsection in 0..n_sections {
        path.origin_lon = lon1;
        path.origin_lat = lat1;

        let (lon2, lat2, origin_ele2) = if nsection < tps.len() {
            let tp = if is_reverse {
                tps[tps.len() - 1 - nsection]
            } else {
                tps[nsection]
            };
            (tp.coord.ilon, tp.coord.ilat, tp.selev)
        } else {
            (dst_coord.ilon, dst_coord.ilat, dst_selev)
        };
        let mut ele2 = origin_ele2;
        let mut is_startpoint = lon0 == -1 && lat0 == -1;

        let mut seg = ctx.calc_distance(lon1, lat1, lon2, lat2, nogo_cost);
        nogo_cost = seg.nogo_cost;

        let mut stop_at_endpoint = false;
        if seg.shortest_match {
            if ctx.is_endpoint {
                stop_at_endpoint = true;
                ele2 = interpolate_ele(ele1, ele2, seg.way_fraction);
            } else {
                path.cost = 0;
                path.ehbd = 0;
                path.ehbu = 0;
                path.uphill_cost_div = 0;
                path.downhill_cost_div = 0;
                lon0 = -1;
                lat0 = -1;
                is_startpoint = true;

                if ctx.check_pending_endpoint() {
                    seg = ctx.calc_distance(
                        seg.shortest_coord.ilon,
                        seg.shortest_coord.ilat,
                        lon2,
                        lat2,
                        nogo_cost,
                    );
                    nogo_cost = seg.nogo_cost;
                    if seg.shortest_match {
                        stop_at_endpoint = true;
                        ele2 = interpolate_ele(ele1, ele2, seg.way_fraction);
                    }
                }
            }
        }

        let dist = seg.dist_m;
        link_dist_total += dist;

        if is_startpoint {
            if ctx.start_direction_valid {
                if let Some(sd) = ctx.start_direction {
                    let dir = f64::from(sd) * DEG_TO_RAD;
                    let [lon2m, lat2m] = lon_lat_to_meter_scales(lat1);
                    lon0 = lon1 - (1000.0 * dir.sin() / lon2m) as i32;
                    lat0 = lat1 - (1000.0 * dir.cos() / lat2m) as i32;
                }
            } else {
                lon0 = lon1 - (lon2 - lon1);
                lat0 = lat1 - (lat2 - lat1);
            }
        }

        let cosangle = calc_cos_angle(lon0, lat0, lon1, lat1, lon2, lat2);
        let crossing_extra = if nsection == 0 {
            crossing_extra_turncost(
                &ctx.config,
                src_crossing_class,
                last_prio,
                wp.priority_classifier,
                lon0,
                lat0,
                lon1,
                lat1,
                lon2,
                lat2,
            )
        } else {
            0
        };

        let mut delta_h = 0.0;
        if ele2 == i16::MIN {
            ele2 = ele1;
        }
        if ele1 != i16::MIN {
            delta_h = f64::from(i32::from(ele2) - i32::from(ele1)) / 4.0;
            if ctx.inverse_direction {
                delta_h = -delta_h;
            }
        }

        path.downhill_cost_div = wp.downhill_cost_div;
        path.uphill_cost_div = wp.uphill_cost_div;
        let mut section_cost = std_section_step(
            &ctx.config,
            wp,
            dist,
            delta_h,
            cosangle,
            crossing_extra,
            &mut path.ehbd,
            &mut path.ehbu,
        );

        if section_cost < 0.0 || section_cost + f64::from(path.cost) >= 2_000_000_000.0 {
            return None;
        }
        if is_traffic_backbone {
            section_cost = 0.0;
        }
        path.cost += section_cost as i32;

        if stop_at_endpoint {
            if nogo_cost < 0.0 || nogo_cost + f64::from(path.cost) >= 2_000_000_000.0 {
                return None;
            }
            path.cost += nogo_cost as i32;
            path.set_bit(SNAPPED_ENDPOINT_BIT, true);
            path.selev = ele2;
            return Some(path);
        }

        if nsection + 1 == n_sections {
            if let Some(rt) = ref_track
                && rt.contains_node(dst_coord.pack_id())
                && rt.contains_node(src_coord.pack_id())
            {
                path.cost += link_dist_total;
            }
            path.selev = ele2;
            break;
        }

        lon0 = lon1;
        lat0 = lat1;
        lon1 = lon2;
        lat1 = lat2;
        ele1 = ele2;
    }

    if nogo_cost < 0.0 || nogo_cost + f64::from(path.cost) >= 2_000_000_000.0 {
        return None;
    }
    path.cost += nogo_cost as i32;

    let dst_raw = graph.node(target_node);
    if dst_raw.has_tags() {
        let nb = eval_target_node_std(
            graph,
            profile,
            eval_scratch,
            target_node,
            owner_tile,
            bi_wp,
            use_rev_way,
            wp.node_access_granted(),
        );
        if nb.initial_cost >= 1_000_000.0 {
            return None;
        }
        if f64::from(nb.initial_cost) + f64::from(path.cost) >= 2_000_000_000.0 {
            return None;
        }
        path.cost += nb.initial_cost as i32;
    }

    Some(path)
}
