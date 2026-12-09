//! Linear O(path_len) detail replay over the already-loaded `QueryGraph`.
//!
//! Eliminates `brouter-core`'s graph wipe, tile re-decoding, detail-mode A* search, and
//! `Arc<ChainNode>` heap churn while reproducing full transfer points, `MessageData`,
//! kinematic time/energy, and off-track detour messages for voice hints.

use std::collections::HashMap;

use brouter_core::config::{RoutingConfig, SearchContext, SegmentTarget};
use brouter_core::error::{Result, RoutingError};
use brouter_core::model::{ModelState, PathModel, PrePath};
use brouter_core::track::{MessageData, OsmTrack, PathElement};
use brouter_mapaccess::MatchedWaypoint;
use brouter_util::{RawCoord, calc_angle, lon_lat_to_meter_scales};

use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::search::astar::GuidePath;
use crate::search::graph::{QueryGraph, ResolvedArc};
use crate::search::kernel_kin::{FastKinematicParams, build_kin_prepaths};
use crate::search::scratch::PackNode;
use crate::types::{BiWayProps, DirWayProps, NodeEvalResult, TransferPoint};

const GRAVITY: f64 = 9.81;
const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

#[inline]
fn interpolate_ele(e1: i16, e2: i16, fraction: f64) -> i16 {
    if e1 == i16::MIN || e2 == i16::MIN {
        i16::MIN
    } else {
        (f64::from(e1) * (1.0 - fraction) + f64::from(e2) * fraction) as i16
    }
}

fn solve_cubic(a: f64, c: f64, d: f64) -> f64 {
    let mut v = 8.0;
    let mut finding_start = true;
    for _ in 0..10 {
        let y = (a * v * v + c) * v - d;
        if y < 0.1 {
            if finding_start {
                v *= 2.0;
                continue;
            }
            break;
        }
        finding_start = false;
        let y_prime = 3.0 * a * v * v + c;
        if y_prime != 0.0 {
            v -= y / y_prime;
        }
    }
    v
}

#[derive(Debug, Clone)]
struct ReplayState {
    cost: i32,
    origin_lon: i32,
    origin_lat: i32,
    last_classifier: f32,
    last_initial_cost: f32,
    priority_classifier: i32,
    selev: i16,
    model_state: ModelState,
    message: Option<MessageData>,
}

impl ReplayState {
    fn seed(selev: i16, model: &PathModel) -> Self {
        Self {
            cost: 0,
            origin_lon: -1,
            origin_lat: -1,
            last_classifier: 0.0,
            last_initial_cost: 0.0,
            priority_classifier: 0,
            selev,
            model_state: ModelState::new(model),
            message: None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_node_replay(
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

#[allow(clippy::too_many_arguments)]
fn replay_std_section(
    cfg: &RoutingConfig,
    src_crossing_class: u8,
    wp: &DirWayProps,
    dist: i32,
    delta_h: f64,
    angle: f64,
    cosangle: f64,
    nsection: usize,
    old_prio: i32,
    ehbd: &mut i32,
    ehbu: &mut i32,
    total_time: &mut f32,
    total_energy: &mut f32,
    elevation_buffer: &mut f32,
    uphill_cost_div: &mut i32,
    downhill_cost_div: &mut i32,
    message: &mut MessageData,
) -> f64 {
    *downhill_cost_div = wp.downhill_cost_div;
    *uphill_cost_div = wp.uphill_cost_div;

    let mut turncost = ((1.0 - cosangle) * f64::from(wp.turn_cost) + 0.2) as i32;
    let new_prio = wp.priority_classifier;
    if cfg.bike_mode
        && cfg.consider_crossing
        && src_crossing_class > 0
        && old_prio > 0
        && nsection == 0
        && old_prio >= cfg.crossing_prio_h
        && new_prio <= cfg.crossing_prio_l
    {
        let ci = (src_crossing_class - 1) as usize;
        if ci < 6 {
            if angle < 0.0 {
                turncost += cfg.cost_to_left_from_h[ci];
            } else if angle > 0.0 {
                turncost += cfg.cost_to_right_from_h[ci];
            }
        }
    }

    message.linkturncost += turncost;
    message.turnangle = angle as f32;
    let mut section_cost = f64::from(turncost);

    let delta_h_micros = (1_000_000.0 * delta_h) as f32;
    let dist_f32 = dist as f32;
    *ehbd = (*ehbd as f32 - delta_h_micros - dist_f32 * wp.downhill_cutoff_10k)
        .clamp(i32::MIN as f32, i32::MAX as f32) as i32;
    *ehbu = (*ehbu as f32 + delta_h_micros - dist_f32 * wp.uphill_cutoff_10k)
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
            ele_cost += (reduce as f32).min(dist_f32 * wp.downhill_max_slope_10k)
                / wp.downhill_cost_div as f32;
        }
        if wp.downhill_max_slope_div > 0 {
            ele_cost += (0.0f32).max(reduce as f32 - dist_f32 * wp.downhill_max_slope_10k)
                / wp.downhill_max_slope_div as f32;
        }
        if ele_cost > 0.0 {
            section_cost += f64::from(ele_cost);
            message.linkelevationcost += ele_cost as i32;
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
                (reduce as f32).min(dist_f32 * wp.uphill_max_slope_10k) / wp.uphill_cost_div as f32;
        }
        if wp.uphill_max_slope_div > 0 {
            ele_cost += (0.0f32).max(reduce as f32 - dist_f32 * wp.uphill_max_slope_10k)
                / wp.uphill_max_slope_div as f32;
        }
        if ele_cost > 0.0 {
            section_cost += f64::from(ele_cost);
            message.linkelevationcost += ele_cost as i32;
        }
    } else if *ehbu < 0 {
        *ehbu = 0;
    }

    let eff_cf = wp.eff_uphill_cf * upweight
        + wp.cost_factor * (1.0 - upweight - downweight)
        + wp.eff_downhill_cf * downweight;
    message.costfactor = eff_cf;
    section_cost += f64::from(dist_f32 * eff_cf + 0.5);

    // Travel time & energy estimation (detail mode)
    let dist_f = f64::from(dist);
    *elevation_buffer += delta_h as f32;
    let min_delta = 3.0;
    let shift = if f64::from(*elevation_buffer) > min_delta {
        -min_delta
    } else if f64::from(*elevation_buffer) < -min_delta {
        min_delta
    } else {
        0.0
    };
    let decay = (-dist_f / 100.0).exp();
    let new_eb = ((f64::from(*elevation_buffer) + shift) * decay - shift) as f32;
    let incline = f64::from(*elevation_buffer - new_eb) / dist_f;
    *elevation_buffer = new_eb;

    let mut max_speed = cfg.max_speed;
    let speed_limit = f64::from(wp.max_speed) / 3.6;
    if speed_limit > 0.0 {
        max_speed = max_speed.min(speed_limit);
    }

    let f_roll = cfg.total_mass * GRAVITY * (cfg.default_c_r + incline);
    let speed = if cfg.foot_mode {
        cfg.max_speed * (-3.5 * (incline + 0.05).abs()).exp()
    } else if cfg.bike_mode {
        solve_cubic(cfg.s_c_x, f_roll, cfg.biker_power).min(max_speed)
    } else {
        max_speed
    };

    if speed > 0.0 {
        *total_time += (dist_f / speed) as f32;
        let energy = dist_f * (cfg.s_c_x * speed * speed + f_roll);
        if energy > 0.0 {
            *total_energy += energy as f32;
        }
    }

    section_cost
}

#[allow(clippy::too_many_arguments)]
fn replay_kin_section(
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
    total_time: &mut f64,
    total_energy: &mut f64,
    floating_angle_left: &mut f32,
    floating_angle_right: &mut f32,
    message: &mut MessageData,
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
                if pp.priority_classifier > prio || (pp.priority_classifier == prio && prio < 20) {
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
            message.vnode0 = (junction_speed * 3.6 + 0.5) as i32;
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
    *total_time += elapsed_time + extra_time;
    *total_energy += dissipated_energy + dist * fh;
    let distance_cost = (km.pw * elapsed_time + dissipated_energy) * fkm.inv_cost0;

    message.costfactor = (distance_cost / dist) as f32;
    message.vmax = (f64::from(wp.max_speed) + 0.5) as i32;
    message.vmax_explicit = (f64::from(wp.max_speed_explicit) + 0.5) as i32;
    message.vmin = (f64::from(wp.min_speed) + 0.5) as i32;
    message.extra_time = (extra_time * 1000.0) as i32;

    let mut cost = if fkm.no_cost {
        0.0
    } else {
        dist * f64::from(wp.cost_factor) + 0.5
    };
    cost += extra_time * fkm.pw_over_cost0;
    cost += distance_cost;
    cost
}

/// Evaluates the first-section `MessageData` of a sibling off-track branch for voice hints.
#[allow(clippy::too_many_arguments)]
fn eval_detour_message(
    state: &ReplayState,
    source: PackNode,
    target_node: Option<PackNode>,
    target_coord: RawCoord,
    target_selev: i16,
    tps: &[TransferPoint],
    is_reverse: bool,
    owner_tile: u16,
    way_tag_id: u16,
    model: &PathModel,
    fkm: Option<&FastKinematicParams>,
    pre_paths: &[PrePath],
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    ctx: &mut SearchContext,
    eval_scratch: &mut EvalScratch,
) -> Option<MessageData> {
    let src_tile = &graph.tiles[source.tile_slot()].overlay;
    let src_raw = &src_tile.raw.nodes[source.local_idx()];
    let owner_ov = &graph.tiles[owner_tile as usize].overlay;
    let bi_wp = owner_ov.way_props_for_tag(way_tag_id);
    let use_rev_way = ctx.inverse_direction ^ is_reverse;
    let wp = if use_rev_way { &bi_wp.rev } else { &bi_wp.fwd };

    let mut msg = MessageData::default();
    let mut cost = state.cost;
    let new_classifier = wp.initial_classifier;
    if new_classifier != 0.0
        && state.last_classifier != 0.0
        && (new_classifier - state.last_classifier).abs() > 0.0005
    {
        let ic = if ctx.inverse_direction {
            state.last_initial_cost
        } else {
            wp.initial_cost
        };
        if ic >= 1_000_000.0 {
            return None;
        }
        msg.linkinitcost += ic as i32;
        cost += ic as i32;
    }

    let lon0_init = state.origin_lon;
    let lat0_init = state.origin_lat;
    let lon1 = src_raw.coord.ilon;
    let lat1 = src_raw.coord.ilat;
    let (lon2, lat2, origin_ele2) = if !tps.is_empty() {
        let tp = if is_reverse {
            tps[tps.len() - 1]
        } else {
            tps[0]
        };
        (tp.coord.ilon, tp.coord.ilat, tp.selev)
    } else {
        (target_coord.ilon, target_coord.ilat, target_selev)
    };

    let seg = ctx.calc_distance(lon1, lat1, lon2, lat2, 0.0);
    let dist = seg.dist_m;
    msg.linkdist += dist;

    let is_startpoint = lon0_init == -1 && lat0_init == -1;
    let (lon0, lat0) = if is_startpoint {
        (lon1 - (lon2 - lon1), lat1 - (lat2 - lat1))
    } else {
        (lon0_init, lat0_init)
    };

    let ang = calc_angle(lon0, lat0, lon1, lat1, lon2, lat2);
    let ele1 = state.selev;
    let mut ele2 = origin_ele2;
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

    let mut ms = state.model_state.clone();
    let src_crossing_class = if src_raw.node_tag_id != 0 {
        src_tile.node_crossing_class[src_raw.node_tag_id as usize]
    } else {
        0
    };
    let sc = match (&mut ms, model) {
        (
            ModelState::Std {
                ehbd,
                ehbu,
                total_time,
                total_energy,
                elevation_buffer,
                uphill_cost_div,
                downhill_cost_div,
            },
            PathModel::Std,
        ) => replay_std_section(
            &ctx.config,
            src_crossing_class,
            wp,
            dist,
            delta_h,
            ang.angle_deg,
            ang.cos_angle,
            0,
            state.priority_classifier,
            ehbd,
            ehbu,
            total_time,
            total_energy,
            elevation_buffer,
            uphill_cost_div,
            downhill_cost_div,
            &mut msg,
        ),
        (
            ModelState::Kinematic {
                ekin,
                total_time,
                total_energy,
                floating_angle_left,
                floating_angle_right,
            },
            PathModel::Kinematic(_) | PathModel::KinematicNoCost(_),
        ) => replay_kin_section(
            fkm?,
            ctx.inverse_direction,
            wp,
            f64::from(dist),
            delta_h,
            elevation,
            ang.angle_deg,
            ang.cos_angle,
            is_startpoint,
            0,
            state.priority_classifier,
            wp.priority_classifier,
            wp.classifier_mask,
            pre_paths,
            ekin,
            total_time,
            total_energy,
            floating_angle_left,
            floating_angle_right,
            &mut msg,
        ),
        _ => return None,
    };

    if sc < 0.0 || sc + f64::from(cost) >= 2_000_000_000.0 {
        return None;
    }
    if seg.nogo_cost < 0.0 {
        return None;
    }

    // Validate remaining sections against hard nogos so blocked multi-section branches
    // are not reported as available exits in voice hints.
    if !tps.is_empty() && !ctx.active_nogos.is_empty() {
        let mut cur_lon = lon2;
        let mut cur_lat = lat2;
        let mut nc = seg.nogo_cost;
        for sec in 1..=tps.len() {
            let (nx_lon, nx_lat) = if sec < tps.len() {
                let tp = if is_reverse {
                    tps[tps.len() - 1 - sec]
                } else {
                    tps[sec]
                };
                (tp.coord.ilon, tp.coord.ilat)
            } else {
                (target_coord.ilon, target_coord.ilat)
            };
            let s = ctx.calc_distance(cur_lon, cur_lat, nx_lon, nx_lat, nc);
            if s.nogo_cost < 0.0 {
                return None;
            }
            nc = s.nogo_cost;
            cur_lon = nx_lon;
            cur_lat = nx_lat;
        }
    }

    // Reject branches leading into a blocked target node (matching `advance_link`).
    if let Some(tn) = target_node {
        let dst_raw = graph.node(tn);
        if dst_raw.has_tags() {
            let nag = !model.is_kinematic() && wp.node_access_granted();
            let nb = eval_node_replay(
                graph,
                profile,
                eval_scratch,
                tn,
                owner_tile,
                bi_wp,
                use_rev_way,
                nag,
            );
            if nb.initial_cost >= 1_000_000.0 {
                return None;
            }
        }
    }

    msg.turnangle = ang.angle_deg as f32;
    msg.time = ms.total_time() as f32;
    msg.energy = ms.total_energy() as f32;
    msg.priorityclassifier = wp.priority_classifier;
    msg.classifiermask = wp.classifier_mask;
    msg.lon = lon2;
    msg.lat = lat2;
    msg.ele = origin_ele2;
    msg.way_key_values =
        Some(profile.format_way_tags(is_reverse, owner_ov.raw.way_tags(way_tag_id)));
    Some(msg)
}

/// Linearly replays `guide` on `graph`, building the complete `OsmTrack` with full transfer
/// points, section `MessageData`, kinematic time/energy, and voice-hint detour branches.
#[allow(clippy::too_many_arguments)]
pub fn replay_guide_track(
    guide: &GuidePath,
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    ref_track: Option<&OsmTrack>,
    model: &PathModel,
    fkm: Option<&FastKinematicParams>,
    ctx: &mut SearchContext,
    graph: &QueryGraph<'_>,
    profile: &CompiledFastProfile,
    eval_scratch: &mut EvalScratch,
) -> Result<OsmTrack> {
    if guide.steps.is_empty() {
        return Err(RoutingError::NoTrackFound("empty guide track".into()));
    }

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
    let start_cp = start_wp.crosspoint.unwrap_or(start_wp.waypoint);
    let end_cp = end_wp.crosspoint.unwrap_or(end_wp.waypoint);

    let start_id1 = s1_coord.pack_id();
    let start_id2 = s2_coord.pack_id();
    let end_id1 = e1_coord.pack_id();
    let end_id2 = e2_coord.pack_id();
    let same_segment = guide.steps.len() == 1
        && ((start_id1 == end_id1 && start_id2 == end_id2)
            || (start_id1 == end_id2 && start_id2 == end_id1));

    let first_src = guide.steps[0].source;
    let mut state = ReplayState::seed(graph.node(first_src).selev, model);
    let mut nodes: Vec<PathElement> = Vec::with_capacity(guide.steps.len() * 3);
    let mut detours: HashMap<u64, Vec<MessageData>> = HashMap::new();
    let mut pre_paths: Vec<PrePath> = Vec::with_capacity(16);
    let collect_detours = ctx.config.turn_instruction_mode.code() > 0;
    let mut snapped_end = false;

    for (step_idx, step) in guide.steps.iter().enumerate() {
        let arc: ResolvedArc = graph
            .resolve_arc(step.source, step.dir_arc)
            .ok_or_else(|| RoutingError::NoTrackFound("replay arc resolution failed".into()))?;

        let src_tile = &graph.tiles[arc.source.tile_slot()].overlay;
        let dst_tile = &graph.tiles[arc.target.tile_slot()].overlay;
        let src_raw = &src_tile.raw.nodes[arc.source.local_idx()];
        let dst_raw = &dst_tile.raw.nodes[arc.target.local_idx()];
        let src_id64 = src_raw.coord.pack_id();

        let owner_ov = &graph.tiles[arc.owner_tile as usize].overlay;
        let raw_link = &owner_ov.raw.links[arc.raw_link_idx as usize];
        let bi_wp = owner_ov.way_props_for_tag(raw_link.way_tag_id);
        let use_rev_way = ctx.inverse_direction ^ arc.is_reverse;
        let wp = if use_rev_way { &bi_wp.rev } else { &bi_wp.fwd };
        let tps = owner_ov.raw.link_transfer_points(raw_link);

        // Compute Kinematic PrePaths for this junction (excluding incoming step's source)
        if model.is_kinematic() && step_idx > 0 {
            let prev_src = guide.steps[step_idx - 1].source;
            build_kin_prepaths(
                arc.source,
                prev_src,
                state.origin_lon,
                state.origin_lat,
                ctx.inverse_direction,
                graph,
                &mut pre_paths,
            );
        } else {
            pre_paths.clear();
        }

        // Collect off-track detour branches at this junction for voice hints
        if collect_detours && step_idx > 0 {
            let prev_src = guide.steps[step_idx - 1].source;
            let chosen_next = arc.target;
            let chosen_next_id = dst_raw.coord.pack_id();
            let slot = arc.source.tile_slot();
            let ov = &graph.tiles[slot].overlay;

            // Internal sibling links (reverse CSR order to match GraphArena's LIFO link list
            // for exact upstream VoiceHintProcessor `bad_ways` ordering parity)
            for entry in ov.internal_adj(arc.source.local_idx()).iter().rev() {
                let sib = PackNode::new(slot as u16, entry.target_local);
                if sib == prev_src || sib == chosen_next {
                    continue;
                }
                let sib_raw = &ov.raw.nodes[entry.target_local as usize];
                let sib_id = sib_raw.coord.pack_id();
                if sib_id == chosen_next_id || sib_id == start_id1 || sib_id == start_id2 {
                    continue;
                }
                let sib_link = &ov.raw.links[entry.raw_link_idx as usize];
                let sib_tps = ov.raw.link_transfer_points(sib_link);
                if let Some(msg) = eval_detour_message(
                    &state,
                    arc.source,
                    Some(sib),
                    sib_raw.coord,
                    sib_raw.selev,
                    sib_tps,
                    entry.is_reverse(),
                    slot as u16,
                    sib_link.way_tag_id,
                    model,
                    fkm,
                    &pre_paths,
                    graph,
                    profile,
                    ctx,
                    eval_scratch,
                ) {
                    detours.entry(src_id64).or_default().push(msg);
                }
            }

            // External sibling links
            if ov.node_has_ext_links(arc.source.local_idx()) {
                for &eidx in graph.ext_adj_for(arc.source) {
                    let e = graph.ext_edges[eidx as usize];
                    if !e.is_complete() {
                        continue;
                    }
                    let sib = e.target(arc.source);
                    if sib == prev_src || sib == chosen_next {
                        continue;
                    }
                    let sib_raw = graph.node(sib);
                    let sib_id = sib_raw.coord.pack_id();
                    if sib_id == chosen_next_id || sib_id == start_id1 || sib_id == start_id2 {
                        continue;
                    }
                    let e_ov = &graph.tiles[e.owner_tile as usize].overlay;
                    let e_link = &e_ov.raw.links[e.owner_raw_link as usize];
                    let e_tps = e_ov.raw.link_transfer_points(e_link);
                    if let Some(msg) = eval_detour_message(
                        &state,
                        arc.source,
                        Some(sib),
                        sib_raw.coord,
                        sib_raw.selev,
                        e_tps,
                        e.is_reverse(arc.source),
                        e.owner_tile,
                        e_link.way_tag_id,
                        model,
                        fkm,
                        &pre_paths,
                        graph,
                        profile,
                        ctx,
                        eval_scratch,
                    ) {
                        detours.entry(src_id64).or_default().push(msg);
                    }
                }
            }

            // Detail-only (`NoMatching`, costfactor 9999..10000) sibling links at this junction
            if !ov.nomatch_link_indices.is_empty() {
                let u_local = arc.source.local_idx() as u32;
                for &rli in ov.nomatch_link_indices.iter() {
                    let nl = &ov.raw.links[rli as usize];
                    if nl.is_external() {
                        if nl.n1 == u_local && !nl.is_reverse() {
                            let tc = ov.raw.ext_coords[nl.n2 as usize];
                            let tid = tc.pack_id();
                            if tid != chosen_next_id && tid != start_id1 && tid != start_id2 {
                                let nl_tps = ov.raw.link_transfer_points(nl);
                                if let Some(msg) = eval_detour_message(
                                    &state,
                                    arc.source,
                                    graph.find_loaded_node(tc),
                                    tc,
                                    i16::MIN,
                                    nl_tps,
                                    false,
                                    slot as u16,
                                    nl.way_tag_id,
                                    model,
                                    fkm,
                                    &pre_paths,
                                    graph,
                                    profile,
                                    ctx,
                                    eval_scratch,
                                ) {
                                    detours.entry(src_id64).or_default().push(msg);
                                }
                            }
                        }
                    } else if nl.n1 == u_local || nl.n2 == u_local {
                        let is_rev = nl.n1 != u_local;
                        let other_local = if is_rev { nl.n1 } else { nl.n2 };
                        let sib = PackNode::new(slot as u16, other_local);
                        if sib == prev_src || sib == chosen_next {
                            continue;
                        }
                        let sib_raw = &ov.raw.nodes[other_local as usize];
                        let tid = sib_raw.coord.pack_id();
                        if tid != chosen_next_id && tid != start_id1 && tid != start_id2 {
                            let nl_tps = ov.raw.link_transfer_points(nl);
                            if let Some(msg) = eval_detour_message(
                                &state,
                                arc.source,
                                Some(sib),
                                sib_raw.coord,
                                sib_raw.selev,
                                nl_tps,
                                is_rev,
                                slot as u16,
                                nl.way_tag_id,
                                model,
                                fkm,
                                &pre_paths,
                                graph,
                                profile,
                                ctx,
                                eval_scratch,
                            ) {
                                detours.entry(src_id64).or_default().push(msg);
                            }
                        }
                    }
                }
            }
        }

        // Push source node into output nodes with previous link's completed message
        let is_first_step = step_idx == 0;
        let is_last_step = step_idx + 1 == guide.steps.len();

        if !is_first_step {
            nodes.push(PathElement::new(
                src_raw.coord,
                src_raw.selev,
                state.cost,
                state.message.take(),
            ));
        }

        let mut msg = MessageData::default();
        let is_traffic_backbone = state.cost == 0 && wp.is_traffic_backbone();
        let last_prio = state.priority_classifier;
        state.priority_classifier = wp.priority_classifier;

        let new_classifier = wp.initial_classifier;
        let new_initial_cost = wp.initial_cost;
        if new_classifier != 0.0
            && state.last_classifier != 0.0
            && (new_classifier - state.last_classifier).abs() > 0.0005
        {
            let ic = if ctx.inverse_direction {
                state.last_initial_cost
            } else {
                new_initial_cost
            };
            let iic = ic as i32;
            msg.linkinitcost += iic;
            state.cost += iic;
        }
        state.last_classifier = new_classifier;
        state.last_initial_cost = new_initial_cost;

        // Configure start/end waypoint snap target on first / last step
        if is_first_step {
            let pending = same_segment.then_some(SegmentTarget {
                coord: end_cp,
                radius: 1.5,
            });
            ctx.set_waypoint(
                SegmentTarget {
                    coord: start_cp,
                    radius: 1.5,
                },
                pending,
                false,
            );
        } else if is_last_step {
            ctx.set_waypoint(
                SegmentTarget {
                    coord: end_cp,
                    radius: 1.5,
                },
                None,
                true,
            );
        }

        let way_desc_str =
            profile.format_way_tags(arc.is_reverse, owner_ov.raw.way_tags(raw_link.way_tag_id));
        let src_crossing_class = if src_raw.node_tag_id != 0 {
            src_tile.node_crossing_class[src_raw.node_tag_id as usize]
        } else {
            0
        };

        let mut lon0 = state.origin_lon;
        let mut lat0 = state.origin_lat;
        let mut lon1 = src_raw.coord.ilon;
        let mut lat1 = src_raw.coord.ilat;
        let mut ele1 = state.selev;
        let mut link_dist_total = 0i32;
        let mut nogo_cost = 0.0f64;
        let n_sections = tps.len() + 1;

        for nsection in 0..n_sections {
            state.origin_lon = lon1;
            state.origin_lat = lat1;

            let (lon2, lat2, origin_ele2) = if nsection < tps.len() {
                let tp = if arc.is_reverse {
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

            // Rotate MessageData per section (matching model.rs:670-680)
            if msg.way_key_values.is_some() {
                if let Some(last_elem) = nodes.last_mut() {
                    last_elem.message = Some(msg);
                }
                msg = MessageData::default();
            }

            let mut seg = ctx.calc_distance(lon1, lat1, lon2, lat2, nogo_cost);
            nogo_cost = seg.nogo_cost;

            let mut stop_at_endpoint = false;
            if seg.shortest_match {
                if ctx.is_endpoint {
                    stop_at_endpoint = true;
                    ele2 = interpolate_ele(ele1, ele2, seg.way_fraction);
                } else {
                    state.cost = 0;
                    state.model_state.reset();
                    lon0 = -1;
                    lat0 = -1;
                    is_startpoint = true;
                    nodes.clear();
                    if seg.way_fraction > 0.0 {
                        ele1 = interpolate_ele(ele1, ele2, 1.0 - seg.way_fraction);
                        nodes.push(PathElement::new(seg.shortest_coord, ele1, 0, None));
                    }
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
            } else if is_first_step && nsection == 0 && nodes.is_empty() {
                // Start snap at source node itself when way_fraction == 0 didn't trigger
                nodes.push(PathElement::new(src_raw.coord, src_raw.selev, 0, None));
            }

            let dist = seg.dist_m;
            msg.linkdist += dist;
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

            let ang = calc_angle(lon0, lat0, lon1, lat1, lon2, lat2);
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

            let mut section_cost = match (&mut state.model_state, model) {
                (
                    ModelState::Std {
                        ehbd,
                        ehbu,
                        total_time,
                        total_energy,
                        elevation_buffer,
                        uphill_cost_div,
                        downhill_cost_div,
                    },
                    PathModel::Std,
                ) => replay_std_section(
                    &ctx.config,
                    src_crossing_class,
                    wp,
                    dist,
                    delta_h,
                    ang.angle_deg,
                    ang.cos_angle,
                    nsection,
                    last_prio,
                    ehbd,
                    ehbu,
                    total_time,
                    total_energy,
                    elevation_buffer,
                    uphill_cost_div,
                    downhill_cost_div,
                    &mut msg,
                ),
                (
                    ModelState::Kinematic {
                        ekin,
                        total_time,
                        total_energy,
                        floating_angle_left,
                        floating_angle_right,
                    },
                    PathModel::Kinematic(_) | PathModel::KinematicNoCost(_),
                ) => replay_kin_section(
                    fkm.expect("FastKinematicParams required for kinematic model"),
                    ctx.inverse_direction,
                    wp,
                    f64::from(dist),
                    delta_h,
                    elevation,
                    ang.angle_deg,
                    ang.cos_angle,
                    is_startpoint,
                    nsection,
                    last_prio,
                    wp.priority_classifier,
                    wp.classifier_mask,
                    &pre_paths,
                    ekin,
                    total_time,
                    total_energy,
                    floating_angle_left,
                    floating_angle_right,
                    &mut msg,
                ),
                _ => 0.0,
            };

            if is_traffic_backbone {
                section_cost = 0.0;
            }
            state.cost += section_cost as i32;

            msg.turnangle = ang.angle_deg as f32;
            msg.time = state.model_state.total_time() as f32;
            msg.energy = state.model_state.total_energy() as f32;
            msg.priorityclassifier = wp.priority_classifier;
            msg.classifiermask = wp.classifier_mask;
            msg.lon = lon2;
            msg.lat = lat2;
            msg.ele = origin_ele2;
            msg.way_key_values = Some(way_desc_str.clone());

            if stop_at_endpoint {
                state.cost += nogo_cost as i32;
                state.selev = ele2;
                nodes.push(PathElement::new(
                    seg.shortest_coord,
                    origin_ele2,
                    state.cost,
                    Some(std::mem::take(&mut msg)),
                ));
                state.message = None;
                snapped_end = true;
                break;
            }

            if nsection + 1 == n_sections {
                if let Some(rt) = ref_track
                    && rt.contains_node(dst_raw.coord.pack_id())
                    && rt.contains_node(src_raw.coord.pack_id())
                {
                    state.cost += link_dist_total;
                }
                state.selev = ele2;
                break;
            }

            nodes.push(PathElement::new(
                RawCoord::new(lon2, lat2),
                origin_ele2,
                state.cost,
                None,
            ));
            lon0 = lon1;
            lat0 = lat1;
            lon1 = lon2;
            lat1 = lat2;
            ele1 = ele2;
        }

        if is_first_step || is_last_step {
            ctx.unset_waypoint();
        }

        if snapped_end {
            break;
        }

        state.cost += nogo_cost as i32;

        // Target node evaluation
        if dst_raw.has_tags() {
            let nag = !model.is_kinematic() && wp.node_access_granted();
            let nb = eval_node_replay(
                graph,
                profile,
                eval_scratch,
                arc.target,
                arc.owner_tile,
                bi_wp,
                use_rev_way,
                nag,
            );
            if let (
                ModelState::Kinematic { ekin, .. },
                PathModel::Kinematic(km) | PathModel::KinematicNoCost(km),
            ) = (&mut state.model_state, model)
            {
                let node_speed_ms = f64::from(nb.max_speed.max(0.0)) / 3.6;
                let e_cap = 0.5 * km.total_weight * node_speed_ms * node_speed_ms;
                if *ekin > e_cap {
                    *ekin = e_cap;
                }
                msg.vnode1 = (f64::from(nb.max_speed) + 0.5) as i32;
            }
            msg.linknodecost += nb.initial_cost as i32;
            let n_pairs = dst_tile.raw.node_tags(dst_raw.node_tag_id);
            msg.node_key_values = Some(profile.format_node_tags(nag, n_pairs));
            state.cost += nb.initial_cost as i32;
        }

        state.message = Some(msg);
    }

    if !snapped_end {
        let last_target = guide.steps.last().unwrap().target;
        let last_raw = graph.node(last_target);
        if nodes.last().is_none_or(|p| p.coord != last_raw.coord) {
            nodes.push(PathElement::new(
                last_raw.coord,
                last_raw.selev,
                state.cost,
                state.message.take(),
            ));
        }
    }

    let mut track = OsmTrack::new("brouter");
    track.cost = state.cost;
    track.nodes = nodes;
    track.detour_map = detours;
    track.build_indices();
    Ok(track)
}
