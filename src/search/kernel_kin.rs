//! Specialized high-speed `KinematicModel` / `KinematicNoCostModel` transition kernel
//! with precomputed breaking-speed LUT, zero-decode `PrePath`, and exact physics parity.

use brouter_core::config::SearchContext;
use brouter_core::model::{KinematicParams, PrePath};
use brouter_core::track::OsmTrack;
use brouter_mapaccess::is_turn_forbidden;
use brouter_util::{calc_angle, lon_lat_to_meter_scales};

use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::search::graph::QueryGraph;
use crate::search::scratch::{
    CAN_LEAVE_DESTINATION_BIT, HAD_DESTINATION_START_BIT, IS_ON_DESTINATION_BIT, KinLabel,
    NO_PARENT, PATH_START_BIT, PackNode, SNAPPED_ENDPOINT_BIT,
};
use crate::types::{BiWayProps, DirWayProps, NodeEvalResult};

const GRAVITY: f64 = 9.81;
const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

/// Precomputed kinematic physics parameters + LUT of `breaking_speed` / `emax` / `elow`
/// for integer km/h limits `0..=255`, eliminating 5 Newton iterations per section.
#[derive(Debug, Clone)]
pub struct FastKinematicParams {
    pub inner: KinematicParams,
    pub no_cost: bool,
    pub inv_cost0: f64,
    pub pw_over_cost0: f64,
    pub half_weight: f64,
    pub inv_weight: f64,
    pub two_over_weight: f64,
    pub tcorr: f64,
    /// Precomputed `(eff_limit_ms, emax, elow)` for integer `max_speed` km/h when `min_speed == 0`.
    speed_lut: [(f64, f64, f64); 256],
}

impl FastKinematicParams {
    pub fn new(inner: KinematicParams, no_cost: bool) -> Self {
        let mut speed_lut = [(0.0, 0.0, 0.0); 256];
        for (kmh, slot) in speed_lut.iter_mut().enumerate().skip(1) {
            let eff = inner.effective_speed_limit(kmh as f32, 0.0);
            let emax = 0.5 * inner.total_weight * eff * eff;
            let vb = inner.breaking_speed(eff);
            let elow = 0.5 * inner.total_weight * vb * vb;
            *slot = (eff, emax, elow);
        }
        let tcorr = (20.0 - inner.outside_temp) * 0.0035;
        let inv_cost0 = 1.0 / inner.cost0;
        let pw_over_cost0 = inner.pw * inv_cost0;
        let half_weight = 0.5 * inner.total_weight;
        let inv_weight = 1.0 / inner.total_weight;
        let two_over_weight = 2.0 / inner.total_weight;
        Self {
            inner,
            no_cost,
            inv_cost0,
            pw_over_cost0,
            half_weight,
            inv_weight,
            two_over_weight,
            tcorr,
            speed_lut,
        }
    }

    #[inline]
    pub fn speed_energies(&self, max_kmh: f32, min_kmh: f32) -> (f64, f64, f64) {
        if min_kmh == 0.0 && max_kmh > 0.0 && max_kmh < 256.0 && max_kmh.fract() == 0.0 {
            return self.speed_lut[max_kmh as usize];
        }
        let eff = self.inner.effective_speed_limit(max_kmh, min_kmh);
        let emax = self.half_weight * eff * eff;
        if emax <= 0.0 {
            return (eff, 0.0, 0.0);
        }
        let vb = self.inner.breaking_speed(eff);
        let elow = self.half_weight * vb * vb;
        (eff, emax, elow)
    }
}

#[inline]
fn interpolate_ele(e1: i16, e2: i16, fraction: f64) -> i16 {
    if e1 == i16::MIN || e2 == i16::MIN {
        i16::MIN
    } else {
        (f64::from(e1) * (1.0 - fraction) + f64::from(e2) * fraction) as i16
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn kin_section_step(
    fkm: &FastKinematicParams,
    inverse_direction: bool,
    wp: &DirWayProps,
    dist: f64,
    delta_h: f64,
    elevation: f64,
    angle: f64,
    cosangle: f64,
    is_startpoint: bool,
    nsection: usize,
    last_prio: i32,
    prio: i32,
    classifier_mask: i32,
    pre_paths: &[PrePath],
    ekin: &mut f64,
    floating_angle_left: &mut f32,
    floating_angle_right: &mut f32,
) -> f64 {
    let km = &fkm.inner;
    let mut extra_time = 0.0;

    if is_startpoint {
        if !inverse_direction {
            extra_time = 0.5 * (1.0 - cosangle) * 40.0;
        }
    } else {
        let mut turn_speed = 999.0;
        if km.turn_angle_decay_time != 0.0 {
            if angle < 0.0 {
                *floating_angle_left -= angle as f32;
            } else {
                *floating_angle_right += angle as f32;
            }
            let aa = floating_angle_left.max(*floating_angle_right);
            let curve_speed = if aa > 10.0 {
                200.0 / f64::from(aa)
            } else {
                20.0
            };
            let dist_time = dist / curve_speed;
            let decay = (-dist_time / km.turn_angle_decay_time).exp();
            *floating_angle_left = (f64::from(*floating_angle_left) * decay) as f32;
            *floating_angle_right = (f64::from(*floating_angle_right) * decay) as f32;
            if curve_speed < 20.0 {
                turn_speed = curve_speed;
            }
        }

        if nsection == 0 {
            let mut junction_speed = 999.0;
            let mut has_left = false;
            let mut has_right = false;
            let mut has_res = false;
            for pp in pre_paths {
                if ((pp.classifier_mask ^ classifier_mask) & 8) != 0 {
                    continue;
                }
                if (pp.classifier_mask & 32) != 0 {
                    has_res = true;
                }
                if pp.priority_classifier > prio
                    || (pp.priority_classifier == prio && prio < 20)
                {
                    let diff = pp.angle - angle;
                    if diff < -40.0 && diff > -140.0 {
                        has_left = true;
                    }
                    if diff > 40.0 && diff < 140.0 {
                        has_right = true;
                    }
                }
            }
            if has_left && junction_speed > km.left_way_speed {
                junction_speed = km.left_way_speed;
            }
            if has_right && junction_speed > km.right_way_speed {
                junction_speed = km.right_way_speed;
            }
            if has_res && junction_speed > 13.0 {
                junction_speed = 13.0;
            }
            if (last_prio < 20) ^ (prio < 20) {
                extra_time += 10.0;
                junction_speed = 0.0;
            }
            if last_prio != prio && (classifier_mask & 8) != 0 {
                extra_time += 2.0;
            }
            if turn_speed > junction_speed {
                turn_speed = junction_speed;
            }
        }
        let e = fkm.half_weight * turn_speed * turn_speed;
        if *ekin > e {
            *ekin = e;
        }
    }

    let ecorr = 0.0001375 * (elevation - 100.0);
    let f_air = km.f_air * (1.0 + fkm.tcorr - ecorr);
    let fh = delta_h * km.total_weight * GRAVITY / dist;

    let (eff_limit, emax, elow) = fkm.speed_energies(wp.max_speed, wp.min_speed);
    if emax <= 0.0 {
        return -1.0;
    }

    let mut elapsed_time = 0.0;
    let mut dissipated_energy = 0.0;
    let mut v = (*ekin * fkm.two_over_weight).max(0.0).sqrt();
    let mut d = dist;
    let mut iters = 0;

    while d > 0.0 && iters < 500 {
        iters += 1;
        let slow = *ekin < elow;
        let fast = *ekin >= emax;
        let etarget = if slow { elow } else { emax };
        let mut f = km.f_roll + f_air * v * v + fh;
        let f_recup = (if fast {
            -f
        } else {
            (if slow { km.f_recup } else { 0.0 }) - fh
        })
        .max(0.0);
        f += f_recup;

        let (x, delta_ekin, time_step) = if fast {
            let x = d;
            let de = x * f;
            let ts = if v > 0.01 { x / v } else { x / eff_limit };
            *ekin = etarget;
            (x, de, ts)
        } else {
            let mut de = etarget - *ekin;
            let b = f_air * fkm.two_over_weight;
            let x0 = if f.abs() > 1e-6 { de / f } else { d };
            let x0b = x0 * b;
            let mut x = x0 * (1.0 - x0b * (0.5 + x0b * (0.333_333_333 - x0b * 0.25)));
            let maxstep = d.min(50.0);
            if x >= maxstep || x <= 0.0 {
                x = maxstep;
                let xb = x * b;
                de = x * f * (1.0 + xb * (0.5 + xb * (0.166_666_667 + xb * 0.041_666_666_7)));
                *ekin = (*ekin + de).max(0.0);
            } else {
                *ekin = etarget;
            }
            let v2 = (*ekin * fkm.two_over_weight).max(0.0).sqrt();
            let a = f * fkm.inv_weight;
            let ts = if a.abs() > 1e-6 && v2 > v {
                (v2 - v) / a
            } else {
                x / v2.max(0.5)
            };
            v = v2;
            (x, de, ts)
        };
        d -= x;
        elapsed_time += time_step;
        dissipated_energy += delta_ekin - x * (fh + f_recup * km.recup_efficiency);
        let ie_recup = x * f_recup * (1.0 - km.recup_efficiency);
        let eaux = time_step * km.p_standby;
        dissipated_energy -= ie_recup.max(eaux) * 0.5;
    }

    dissipated_energy += elapsed_time * km.p_standby;
    let distance_cost = (km.pw * elapsed_time + dissipated_energy) * fkm.inv_cost0;

    let mut cost = if fkm.no_cost {
        0.0
    } else {
        dist * f64::from(wp.cost_factor) + 0.5
    };
    cost += extra_time * fkm.pw_over_cost0;
    cost += distance_cost;
    cost
}

#[inline]
fn eval_target_node_kin(
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    eval_scratch: &mut EvalScratch,
    target_node: PackNode,
    owner_tile: u16,
    bi_wp: &BiWayProps,
    use_rev_way: bool,
) -> NodeEvalResult {
    let t_ov = &graph.tiles[target_node.tile_slot()].overlay;
    let n_tag_id = t_ov.raw.nodes[target_node.local_idx()].node_tag_id;
    if n_tag_id == 0 {
        return NodeEvalResult::default();
    }
    if !t_ov.node_props_no_nag.is_empty() {
        // KinematicModel always passes node_access_granted = false (model.rs:920)
        return t_ov.node_props_no_nag[n_tag_id as usize];
    }
    let owner_ov = &graph.tiles[owner_tile as usize].overlay;
    let foreign_off = if use_rev_way {
        bi_wp.rev_foreign_off
    } else {
        bi_wp.fwd_foreign_off
    };
    let foreign_slice = owner_ov.foreign_outputs_slice(foreign_off, profile.way_output_len());
    let pairs = t_ov.raw.node_tags(n_tag_id);
    profile.evaluate_node_tags(eval_scratch, false, pairs, foreign_slice)
}

/// Builds `PrePath`s for junction slowdown directly from `ProfileOverlay` & `RawTile`
/// with ZERO geometry decoding and ZERO WayEvaluator lookups.
pub fn build_kin_prepaths(
    current_node: PackNode,
    source_node: PackNode,
    origin_lon: i32,
    origin_lat: i32,
    inverse_direction: bool,
    graph: &QueryGraph<'_>,
    out: &mut Vec<PrePath>,
) {
    out.clear();
    if origin_lon == -1 {
        return;
    }
    let slot = current_node.tile_slot();
    let cur_ov = &graph.tiles[slot].overlay;
    let cur_coord = cur_ov.raw.nodes[current_node.local_idx()].coord;

    // Internal outgoing links
    for entry in cur_ov.internal_adj(current_node.local_idx()) {
        let next_nid = PackNode::new(slot as u16, entry.target_local);
        if next_nid == source_node {
            continue;
        }
        let is_rev = entry.is_reverse();
        let bi_wp = &cur_ov.unique_way_props[entry.prop_idx as usize];
        let wp = if inverse_direction ^ is_rev {
            &bi_wp.rev
        } else {
            &bi_wp.fwd
        };
        let raw_link = &cur_ov.raw.links[entry.raw_link_idx as usize];
        let tps = cur_ov.raw.link_transfer_points(raw_link);
        let first_coord = if !tps.is_empty() {
            if is_rev {
                tps[tps.len() - 1].coord
            } else {
                tps[0].coord
            }
        } else {
            cur_ov.raw.nodes[entry.target_local as usize].coord
        };
        let ang = calc_angle(
            origin_lon,
            origin_lat,
            cur_coord.ilon,
            cur_coord.ilat,
            first_coord.ilon,
            first_coord.ilat,
        );
        out.push(PrePath {
            angle: ang.angle_deg,
            priority_classifier: wp.priority_classifier,
            classifier_mask: wp.classifier_mask,
        });
    }

    // External outgoing links (only for ~2% boundary nodes)
    if cur_ov.node_has_ext_links(current_node.local_idx()) {
        for &eidx in graph.ext_adj_for(current_node) {
            let e = graph.ext_edges[eidx as usize];
            if !e.is_complete() {
                continue;
            }
            let next_nid = e.target(current_node);
            if next_nid == source_node {
                continue;
            }
            let is_rev = e.is_reverse(current_node);
            let owner_ov = &graph.tiles[e.owner_tile as usize].overlay;
            let raw_link = &owner_ov.raw.links[e.owner_raw_link as usize];
            let bi_wp = owner_ov.way_props_for_tag(raw_link.way_tag_id);
            let wp = if inverse_direction ^ is_rev {
                &bi_wp.rev
            } else {
                &bi_wp.fwd
            };
            let tps = owner_ov.raw.link_transfer_points(raw_link);
            let first_coord = if !tps.is_empty() {
                if is_rev {
                    tps[tps.len() - 1].coord
                } else {
                    tps[0].coord
                }
            } else {
                e.target_coord(current_node)
            };
            let ang = calc_angle(
                origin_lon,
                origin_lat,
                cur_coord.ilon,
                cur_coord.ilat,
                first_coord.ilon,
                first_coord.ilat,
            );
            out.push(PrePath {
                angle: ang.angle_deg,
                priority_classifier: wp.priority_classifier,
                classifier_mask: wp.classifier_mask,
            });
        }
    }
}

/// Fast `KinematicModel` / `KinematicNoCostModel` link relaxation for Pass 1 / Pass 2.
#[allow(clippy::too_many_arguments)]
pub fn advance_kin(
    origin: &KinLabel,
    target_node: PackNode,
    dir_arc: u32,
    owner_tile: u16,
    raw_link_idx: u32,
    prop_idx_opt: Option<u16>,
    has_geom: bool,
    is_reverse: bool,
    fast_dist_m: u8,
    fkm: &FastKinematicParams,
    pre_paths: &[PrePath],
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    ctx: &mut SearchContext,
    ref_track: Option<&OsmTrack>,
    eval_scratch: &mut EvalScratch,
) -> Option<KinLabel> {
    let source_node = origin.target_node;
    let src_slot = source_node.tile_slot();
    let owner_slot = owner_tile as usize;
    let src_tile = &graph.tiles[src_slot].overlay;
    let owner_ov = if owner_slot == src_slot {
        src_tile
    } else {
        &graph.tiles[owner_slot].overlay
    };

    let bi_wp = match prop_idx_opt {
        Some(pidx) => &owner_ov.unique_way_props[pidx as usize],
        None => {
            let raw_link = &owner_ov.raw.links[raw_link_idx as usize];
            owner_ov.way_props_for_tag(raw_link.way_tag_id)
        }
    };
    let use_rev_way = ctx.inverse_direction ^ is_reverse;
    let wp = if use_rev_way { &bi_wp.rev } else { &bi_wp.fwd };

    if wp.cost_factor > 9998.0 {
        return None;
    }

    let dst_slot = target_node.tile_slot();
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

    let tps = if has_geom {
        owner_ov
            .raw
            .link_transfer_points(&owner_ov.raw.links[raw_link_idx as usize])
    } else {
        &[]
    };
    let n_sections = tps.len() + 1;

    let mut lon0 = origin.origin_lon;
    let mut lat0 = origin.origin_lat;
    let mut lon1 = src_raw.coord.ilon;
    let mut lat1 = src_raw.coord.ilat;
    let mut ele1 = origin.selev;
    let mut link_dist_total = 0i32;
    let mut nogo_cost = 0.0f64;

    let fast_geometry = ctx.active_nogos.is_empty() && ctx.active_target.is_none();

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
            (dst_raw.coord.ilon, dst_raw.coord.ilat, dst_raw.selev)
        };
        let mut ele2 = origin_ele2;
        let mut is_startpoint = lon0 == -1 && lat0 == -1;

        if nsection == 0
            && ctx.config.consider_turn_restrictions
            && !is_startpoint
            && src_raw.has_restrictions()
        {
            let restrictions = src_tile.raw.node_restrictions(src_raw);
            let bike_or_foot = ctx.config.bike_mode || ctx.config.foot_mode;
            let forbidden = if ctx.inverse_direction {
                is_turn_forbidden(
                    restrictions,
                    lon2,
                    lat2,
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
                    lon2,
                    lat2,
                    bike_or_foot,
                    ctx.config.car_mode,
                )
            };
            if forbidden {
                return None;
            }
        }

        let mut stop_at_endpoint = false;
        let dist = if fast_geometry {
            if n_sections == 1 && fast_dist_m != 0 {
                i32::from(fast_dist_m)
            } else {
                src_tile.raw.distance_rounded(lon1, lat1, lon2, lat2)
            }
        } else {
            let mut seg = ctx.calc_distance(lon1, lat1, lon2, lat2, nogo_cost);
            nogo_cost = seg.nogo_cost;
            if seg.shortest_match {
                if ctx.is_endpoint {
                    stop_at_endpoint = true;
                    ele2 = interpolate_ele(ele1, ele2, seg.way_fraction);
                } else {
                    path.cost = 0;
                    path.ekin = 0.0;
                    path.floating_angle_left = 0.0;
                    path.floating_angle_right = 0.0;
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
            seg.dist_m
        };

        link_dist_total += dist;

        let (angle, cosangle) = if is_startpoint {
            if ctx.start_direction_valid {
                if let Some(sd) = ctx.start_direction {
                    let dir = f64::from(sd) * DEG_TO_RAD;
                    let [lon2m, lat2m] = lon_lat_to_meter_scales(lat1);
                    lon0 = lon1 - (1000.0 * dir.sin() / lon2m) as i32;
                    lat0 = lat1 - (1000.0 * dir.cos() / lat2m) as i32;
                }
                let a = calc_angle(lon0, lat0, lon1, lat1, lon2, lat2);
                (a.angle_deg, a.cos_angle)
            } else {
                (0.0, 1.0)
            }
        } else {
            let a = calc_angle(lon0, lat0, lon1, lat1, lon2, lat2);
            (a.angle_deg, a.cos_angle)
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
        let elevation = if ele2 == i16::MIN {
            100.0
        } else {
            f64::from(ele2) / 4.0
        };

        let mut section_cost = kin_section_step(
            fkm,
            ctx.inverse_direction,
            wp,
            f64::from(dist),
            delta_h,
            elevation,
            angle,
            cosangle,
            is_startpoint,
            nsection,
            last_prio,
            wp.priority_classifier,
            wp.classifier_mask,
            pre_paths,
            &mut path.ekin,
            &mut path.floating_angle_left,
            &mut path.floating_angle_right,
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
                && rt.contains_node(dst_raw.coord.pack_id())
                && rt.contains_node(src_raw.coord.pack_id())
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

    if dst_raw.has_tags() {
        let nb = eval_target_node_kin(
            graph,
            profile,
            eval_scratch,
            target_node,
            owner_tile,
            bi_wp,
            use_rev_way,
        );
        if nb.initial_cost >= 1_000_000.0 {
            return None;
        }
        if f64::from(nb.initial_cost) + f64::from(path.cost) >= 2_000_000_000.0 {
            return None;
        }
        let node_speed_ms = f64::from(nb.max_speed.max(0.0)) / 3.6;
        let e_cap = fkm.half_weight * node_speed_ms * node_speed_ms;
        if path.ekin > e_cap {
            path.ekin = e_cap;
        }
        path.cost += nb.initial_cost as i32;
    }

    Some(path)
}
