//! Top-level `FastRoutingEngine` orchestrator — drop-in replacement for `brouter_core::RoutingEngine`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

/// Tracks concurrent active routing queries so 2-thread parallel Stage-2 bidirectional A*
/// activates automatically for low-concurrency latency and stays single-threaded under load.
static ACTIVE_QUERIES: AtomicUsize = AtomicUsize::new(0);

struct ActiveQueryGuard;

impl ActiveQueryGuard {
    fn enter() -> Self {
        ACTIVE_QUERIES.fetch_add(1, AtomicOrdering::Relaxed);
        Self
    }

    fn low_concurrency() -> bool {
        ACTIVE_QUERIES.load(AtomicOrdering::Relaxed) <= 2
    }
}

impl Drop for ActiveQueryGuard {
    fn drop(&mut self) {
        ACTIVE_QUERIES.fetch_sub(1, AtomicOrdering::Relaxed);
    }
}

use brouter_core::config::{
    EngineMode, RoutingConfig, RoutingRequest, SearchContext, WaypointInput,
};
use brouter_core::engine::{PointInfo, RouteOutput};
use brouter_core::error::{Result, RoutingError};
use brouter_core::format::{format_track, format_waypoints_geojson, format_waypoints_gpx};
use brouter_core::model::PathModel;
use brouter_core::track::{MessageData, OsmTrack, PathElement};
use brouter_core::voice_hints::process_voice_hints;
use brouter_expressions::CompiledProfile;
use brouter_mapaccess::{MatchedWaypoint, NodePairSet, SegmentSource, WaypointType};
use brouter_util::{RawCoord, destination, distance};

use crate::index::RoutingIndex;
use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::rd5::FastRd5Store;
use crate::replay::replay_guide_track;
use crate::search::{
    AstarOutcome, BidirConfig, FastKinematicParams, FastLane, GuidePath, MAX_NODES_ISLAND_CHECK,
    QueryGraph, SearchScratch, match_waypoints_to_graph, run_astar_kin, run_astar_std,
    run_bidir_astar_kin_configured, run_bidir_astar_std_configured,
};
use crate::tile::{FastTileStore, alloc_profile_cache_id};
use crate::types::{RouteTelemetry, SearchPolicy};

const MAX_DYNAMIC_RANGE: f64 = 60_000.0;

/// High-performance rewritten BRouter routing engine.
///
/// Shares immutable decoded `.rd5` tiles (`RawTile`) and per-profile CSR overlays (`ProfileOverlay`)
/// across routing queries when backed by a cached `FastTileStore`, and decodes each touched tile
/// at most once even in uncached (cold) mode.
pub struct FastRoutingEngine {
    store: Arc<FastTileStore>,
    profile: Arc<CompiledFastProfile>,
    profile_cache_id: u64,
    model: PathModel,
    fkm: Option<FastKinematicParams>,
    policy: SearchPolicy,
    index: Option<Arc<RoutingIndex>>,
    cancel: Arc<AtomicBool>,
    now_ms: Option<Arc<dyn Fn() -> u64 + Send + Sync>>,
}

impl std::fmt::Debug for FastRoutingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastRoutingEngine")
            .field("profile", &self.profile.source_profile().name)
            .field("policy", &self.policy)
            .field("min_cf", &self.profile.min_certified_cost_factor())
            .finish_non_exhaustive()
    }
}

impl FastRoutingEngine {
    /// Creates a new `FastRoutingEngine` with default warm tile & overlay caches.
    pub fn new(source: Arc<dyn SegmentSource>, profile: Arc<CompiledProfile>) -> Self {
        let rd5 = FastRd5Store::new(source, profile.lookups.lookup_version);
        let store = Arc::new(FastTileStore::with_defaults(rd5));
        Self::with_store(store, profile)
    }

    /// Creates a zero-cache (cold) `FastRoutingEngine` that decodes every touched tile fresh
    /// per query (still reusing it across matching, island check, Pass 1, Pass 2, and replay).
    pub fn new_uncached(source: Arc<dyn SegmentSource>, profile: Arc<CompiledProfile>) -> Self {
        let rd5 = FastRd5Store::new(source, profile.lookups.lookup_version);
        let store = Arc::new(FastTileStore::uncached(rd5));
        Self::with_store(store, profile)
    }

    /// Creates a `FastRoutingEngine` sharing an existing `Arc<FastTileStore>` across profiles/engines.
    pub fn with_store(store: Arc<FastTileStore>, profile: Arc<CompiledProfile>) -> Self {
        let model = PathModel::from_profile(&profile);
        let fkm = match &model {
            PathModel::Std => None,
            PathModel::Kinematic(km) => Some(FastKinematicParams::new(km.clone(), false)),
            PathModel::KinematicNoCost(km) => Some(FastKinematicParams::new(km.clone(), true)),
        };
        let fast_profile = Arc::new(CompiledFastProfile::compile(profile));
        Self {
            store,
            profile: fast_profile,
            profile_cache_id: alloc_profile_cache_id(),
            model,
            fkm,
            policy: SearchPolicy::Fast,
            index: None,
            cancel: Arc::new(AtomicBool::new(false)),
            now_ms: None,
        }
    }

    /// Creates a `FastRoutingEngine` sharing both a `FastTileStore` and a precompiled
    /// `CompiledFastProfile` + cache ID (ideal for servers handling repeated requests).
    pub fn with_store_and_compiled(
        store: Arc<FastTileStore>,
        profile: Arc<CompiledFastProfile>,
        profile_cache_id: u64,
    ) -> Self {
        let model = PathModel::from_profile(profile.source_profile());
        let fkm = match &model {
            PathModel::Std => None,
            PathModel::Kinematic(km) => Some(FastKinematicParams::new(km.clone(), false)),
            PathModel::KinematicNoCost(km) => Some(FastKinematicParams::new(km.clone(), true)),
        };
        Self {
            store,
            profile,
            profile_cache_id,
            model,
            fkm,
            policy: SearchPolicy::Fast,
            index: None,
            cancel: Arc::new(AtomicBool::new(false)),
            now_ms: None,
        }
    }

    pub fn with_policy(mut self, policy: SearchPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Attaches an optional precomputed `RoutingIndex` (Tier-2 Coarse ALT + Tier-3 MLD/CRP).
    /// Ignored automatically on `ExactCompat`, alternatives, or ineligible legs.
    pub fn with_index(mut self, index: Arc<RoutingIndex>) -> Self {
        self.index = Some(index);
        self
    }

    pub fn with_now_ms(mut self, now_ms: Arc<dyn Fn() -> u64 + Send + Sync>) -> Self {
        self.now_ms = Some(now_ms);
        self
    }

    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    pub fn store(&self) -> &Arc<FastTileStore> {
        &self.store
    }

    pub fn compiled_profile(&self) -> &Arc<CompiledFastProfile> {
        &self.profile
    }

    pub fn route_with_cancel(
        mut self,
        req: &RoutingRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<RouteOutput> {
        self.cancel = cancel;
        self.route(req)
    }

    /// Executes a `RoutingRequest` (`Routing`, `Seed`, `Roundtrip`, `GetElev`, or `GetInfo`).
    pub fn route(&self, req: &RoutingRequest) -> Result<RouteOutput> {
        let mut scratch = SearchScratch::new();
        let mut eval_scratch = self.profile.new_scratch();
        self.route_with_scratch(req, &mut scratch, &mut eval_scratch)
    }

    /// Executes a `RoutingRequest` reusing caller-owned scratch buffers for zero-alloc hot loops.
    pub fn route_with_scratch(
        &self,
        req: &RoutingRequest,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
    ) -> Result<RouteOutput> {
        match req.engine_mode {
            EngineMode::Routing | EngineMode::Seed => {
                self.do_routing(req, scratch, eval_scratch, None)
            }
            EngineMode::Roundtrip => self.do_roundtrip(req, scratch, eval_scratch),
            EngineMode::GetElev | EngineMode::GetInfo => {
                self.do_get_info(req, scratch, eval_scratch)
            }
        }
    }

    /// Executes a `RoutingRequest` reusing caller-owned scratch buffers and recording granular
    /// per-stage timing, settled-pop, and tile telemetry.
    pub fn route_with_telemetry(
        &self,
        req: &RoutingRequest,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
    ) -> Result<(RouteOutput, RouteTelemetry)> {
        let mut tel = RouteTelemetry::default();
        let out = match req.engine_mode {
            EngineMode::Routing | EngineMode::Seed => {
                self.do_routing(req, scratch, eval_scratch, Some(&mut tel))?
            }
            EngineMode::Roundtrip => self.do_roundtrip(req, scratch, eval_scratch)?,
            EngineMode::GetElev | EngineMode::GetInfo => {
                self.do_get_info(req, scratch, eval_scratch)?
            }
        };
        Ok((out, tel))
    }

    /// Snaps `coord` to the nearest routable edge and returns its crosspoint, interpolated
    /// elevation, and matched way tags.
    pub fn point_info(&self, coord: RawCoord, catching_range: f64) -> Result<PointInfo> {
        let mut scratch = SearchScratch::new();
        let mut eval_scratch = self.profile.new_scratch();
        let mut graph = QueryGraph::new(&self.store, self.profile_cache_id, &self.profile);
        self.point_info_in_graph(
            coord,
            catching_range,
            true,
            &mut graph,
            &mut scratch,
            &mut eval_scratch,
        )
    }

    fn do_roundtrip(
        &self,
        req: &RoutingRequest,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
    ) -> Result<RouteOutput> {
        if req.waypoints.is_empty() {
            return Err(RoutingError::InvalidRequest(
                "roundtrip requires at least one start waypoint".into(),
            ));
        }
        let mut rt_req = req.clone();
        rt_req.engine_mode = EngineMode::Routing;

        let start = req.waypoints[0].coord;
        let radius = req.roundtrip_distance_m.unwrap_or(1500.0);
        let base_dir = req
            .roundtrip_direction_deg
            .or_else(|| req.heading.map(f64::from))
            .unwrap_or(45.0);

        if req.allow_same_way_back {
            let (lon2, lat2) = destination(start.ilon, start.ilat, radius, base_dir);
            rt_req
                .waypoints
                .push(WaypointInput::from_coord("rt1", RawCoord::new(lon2, lat2)));
            rt_req
                .waypoints
                .push(WaypointInput::from_coord("rt_end", start));
        } else {
            let n_pts = req.roundtrip_points.unwrap_or(5).clamp(3, 12);
            let step = 360.0 / n_pts as f64;
            let (cx, cy) = destination(start.ilon, start.ilat, radius, base_dir);
            let opp = (base_dir + 180.0) % 360.0;
            for i in 1..n_pts {
                let ang = (opp + step * i as f64) % 360.0;
                let (px, py) = destination(cx, cy, radius, ang);
                rt_req.waypoints.push(WaypointInput::from_coord(
                    format!("rt{i}"),
                    RawCoord::new(px, py),
                ));
            }
            rt_req
                .waypoints
                .push(WaypointInput::from_coord("rt_end", start));
        }

        self.do_routing(&rt_req, scratch, eval_scratch, None)
    }

    fn point_info_in_graph(
        &self,
        coord: RawCoord,
        catching_range: f64,
        include_way_tags: bool,
        graph: &mut QueryGraph<'_>,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
    ) -> Result<PointInfo> {
        if self.cancel.load(AtomicOrdering::Relaxed) {
            return Err(RoutingError::Cancelled);
        }
        let mut matched = vec![MatchedWaypoint::new("wpt_info", coord)];
        let island_pairs = NodePairSet::new();
        if !match_waypoints_to_graph(
            graph,
            &mut matched,
            catching_range,
            &island_pairs,
            &mut scratch.io_buf,
            eval_scratch,
        )? {
            return Err(RoutingError::WaypointNotMapped("wpt_info".into()));
        }
        if self.cancel.load(AtomicOrdering::Relaxed) {
            return Err(RoutingError::Cancelled);
        }

        let mwp = &matched[0];
        let n1_coord = mwp
            .node1
            .ok_or_else(|| RoutingError::WaypointNotMapped("wpt_info".into()))?;
        let n1_id = graph
            .get_start_node(n1_coord, &mut scratch.io_buf, eval_scratch)?
            .ok_or_else(|| RoutingError::WaypointNotMapped("wpt_info".into()))?;
        let n2_id = match mwp.node2 {
            Some(c2) => graph.get_start_node(c2, &mut scratch.io_buf, eval_scratch)?,
            None => None,
        };
        let cp = mwp.crosspoint.unwrap_or(coord);

        let way_tags = if include_way_tags {
            let slot = n1_id.tile_slot();
            let ov = &graph.tiles[slot].overlay;
            let mut found: Option<(u16, u16)> = None;
            for entry in ov.internal_adj(n1_id.local_idx()) {
                let t = crate::search::PackNode::new(slot as u16, entry.target_local);
                if Some(t) == n2_id {
                    let tid = ov.raw.links[entry.raw_link_idx as usize].way_tag_id;
                    found = Some((slot as u16, tid));
                    break;
                }
            }
            if found.is_none() && ov.node_has_ext_links(n1_id.local_idx()) {
                for &eidx in graph.ext_adj_for(n1_id) {
                    let e = graph.ext_edges[eidx as usize];
                    if e.is_complete() && Some(e.target(n1_id)) == n2_id {
                        let e_ov = &graph.tiles[e.owner_tile as usize].overlay;
                        let tid = e_ov.raw.links[e.owner_raw_link as usize].way_tag_id;
                        found = Some((e.owner_tile, tid));
                        break;
                    }
                }
            }
            if found.is_none()
                && let Some(first) = ov.internal_adj(n1_id.local_idx()).first()
            {
                let tid = ov.raw.links[first.raw_link_idx as usize].way_tag_id;
                found = Some((slot as u16, tid));
            }
            found.map(|(tile_s, tid)| {
                let pairs = graph.tiles[tile_s as usize].overlay.raw.way_tags(tid);
                self.profile.format_way_tags(false, pairs)
            })
        } else {
            None
        };

        let e1 = graph.node(n1_id).selev;
        let selev = match n2_id {
            Some(id2) => {
                let e2 = graph.node(id2).selev;
                let c2 = graph.node(id2).coord;
                match (e1 != i16::MIN, e2 != i16::MIN) {
                    (true, true) => {
                        let d_total = distance(n1_coord.ilon, n1_coord.ilat, c2.ilon, c2.ilat);
                        if d_total > 0.0 {
                            let d_cp = distance(n1_coord.ilon, n1_coord.ilat, cp.ilon, cp.ilat);
                            let frac = (d_cp / d_total).clamp(0.0, 1.0);
                            (f64::from(e1) + (f64::from(e2) - f64::from(e1)) * frac).round() as i16
                        } else {
                            e1
                        }
                    }
                    (true, false) => e1,
                    (false, true) => e2,
                    (false, false) => i16::MIN,
                }
            }
            None => e1,
        };

        Ok(PointInfo {
            snapped: cp,
            selev,
            way_tags,
        })
    }

    fn do_get_info(
        &self,
        req: &RoutingRequest,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
    ) -> Result<RouteOutput> {
        if req.waypoints.is_empty() {
            return Err(RoutingError::InvalidRequest(
                "getinfo/getelev requires at least one waypoint".into(),
            ));
        }
        let cfg = RoutingConfig::from_profile(self.profile.source_profile(), req);
        let mut graph = QueryGraph::new(&self.store, self.profile_cache_id, &self.profile);
        let include_way_tags = req.engine_mode != EngineMode::GetElev;
        let mut resolved = Vec::with_capacity(req.waypoints.len());
        for (idx, wp) in req.waypoints.iter().enumerate() {
            let info = self.point_info_in_graph(
                wp.coord,
                cfg.waypoint_catching_range,
                include_way_tags,
                &mut graph,
                scratch,
                eval_scratch,
            )?;
            let label = if req.waypoints.len() == 1 {
                "wpt_info".to_owned()
            } else if !wp.name.is_empty() {
                wp.name.clone()
            } else {
                format!("wpt_{idx}")
            };
            resolved.push((label, info.snapped, info.selev, info.way_tags));
        }

        let refs: Vec<(&str, RawCoord, i16, Option<&str>)> = resolved
            .iter()
            .map(|(n, c, e, t)| (n.as_str(), *c, *e, t.as_deref()))
            .collect();

        let actual_format = match req.format {
            brouter_core::OutputFormat::GeoJson => brouter_core::OutputFormat::GeoJson,
            _ => brouter_core::OutputFormat::Gpx,
        };
        let formatted = match actual_format {
            brouter_core::OutputFormat::GeoJson => format_waypoints_geojson(&refs),
            _ => format_waypoints_gpx(&refs),
        };

        let name = req.track_name.as_deref().unwrap_or("getinfo");
        Ok(RouteOutput {
            track: None,
            formatted,
            mime_type: actual_format.mime_type(false),
            file_name: format!("{name}.{}", actual_format.extension()),
        })
    }

    fn do_routing(
        &self,
        req: &RoutingRequest,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
        mut telemetry: Option<&mut RouteTelemetry>,
    ) -> Result<RouteOutput> {
        if req.waypoints.len() < 2 {
            return Err(RoutingError::InvalidRequest(
                "at least 2 waypoints are required".into(),
            ));
        }

        let src_profile = self.profile.source_profile();
        let cfg = RoutingConfig::from_profile(src_profile, req);
        let mut ctx = SearchContext::new(
            Arc::clone(src_profile),
            cfg.clone(),
            req.nogos.clone(),
            req.heading,
        );
        let mut graph = QueryGraph::new(&self.store, self.profile_cache_id, &self.profile);

        let alt_target = req.alternative_idx.min(3) as usize;
        let mut island_pairs = NodePairSet::new();
        let mut final_track: Option<OsmTrack> = None;

        'island_retry: for _retry in 0..6 {
            let t_match = telemetry.is_some().then(std::time::Instant::now);
            let mut matched = self.match_all_waypoints(
                req,
                &cfg,
                &mut graph,
                &island_pairs,
                scratch,
                eval_scratch,
            )?;
            if let (Some(t0), Some(tel)) = (t_match, telemetry.as_deref_mut()) {
                tel.match_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            ctx.check_matched_waypoints_against_nogos(&mut matched)?;

            // Bounded inverse island connectivity check (MAX_NODES_ISLAND_CHECK = 500).
            // Skip in Fast bidirectional mode because bidirectional search simultaneously
            // expands from both endpoints and already detects <500-node islands natively.
            let use_bidir_fast = self.policy == SearchPolicy::Fast
                && cfg.pass2_coefficient >= 0.0
                && !matches!(self.model, PathModel::KinematicNoCost(_));
            if !use_bidir_fast {
                let mut island_hit = false;
                ctx.inverse_direction = !cfg.inverse_routing;
                for leg in 0..matched.len() - 1 {
                    if matched[leg].wpt_type == WaypointType::Direct {
                        continue;
                    }
                    let (s_wp, e_wp) = if cfg.inverse_routing {
                        (&matched[leg], &matched[leg + 1])
                    } else {
                        (&matched[leg + 1], &matched[leg])
                    };
                    graph.clear_airdist_cache();
                    match self.run_pass(
                        s_wp,
                        e_wp,
                        0.0,
                        false,
                        None,
                        None,
                        Some(MAX_NODES_ISLAND_CHECK),
                        &mut ctx,
                        &mut graph,
                        scratch,
                        eval_scratch,
                        &mut island_pairs,
                    )? {
                        AstarOutcome::Island => {
                            if island_pairs.freeze_count() < 5 {
                                island_pairs.freeze_temp_pairs();
                                island_hit = true;
                                break;
                            }
                        }
                        AstarOutcome::Found(_)
                        | AstarOutcome::NodeLimitReached
                        | AstarOutcome::NotFound => {}
                    }
                }
                ctx.inverse_direction = false;
                if island_hit {
                    continue 'island_retry;
                }
            }

            let n_legs = matched.len() - 1;
            let mut ref_tracks: Vec<Option<OsmTrack>> = vec![None; n_legs];
            let mut last_tracks: Vec<Option<OsmTrack>> = vec![None; n_legs];
            let mut retry_for_island = false;

            for alt_idx in 0..=alt_target {
                if self.cancel.load(AtomicOrdering::Relaxed) {
                    return Err(RoutingError::Cancelled);
                }

                let mut total_track = OsmTrack::new(
                    req.track_name
                        .clone()
                        .unwrap_or_else(|| format!("brouter_{}_{alt_idx}", src_profile.name)),
                );

                for leg in 0..n_legs {
                    if let Some(prev_leg) = last_tracks[leg].take() {
                        let rt = ref_tracks[leg].get_or_insert_with(|| OsmTrack::new("ref"));
                        rt.add_nodes_from(&prev_leg);
                    }

                    let start_wp = &matched[leg];
                    let end_wp = &matched[leg + 1];
                    ctx.start_direction_valid = leg == 0 && ctx.start_direction.is_some();

                    let seg = if start_wp.wpt_type == WaypointType::Direct {
                        build_beeline_segment(start_wp, end_wp, leg + 1)
                    } else if cfg.inverse_routing {
                        ctx.inverse_direction = true;
                        let leg_res = self.search_routed_leg(
                            end_wp,
                            start_wp,
                            ref_tracks[leg].as_ref(),
                            &mut ctx,
                            &mut graph,
                            scratch,
                            eval_scratch,
                            &mut island_pairs,
                            telemetry.as_deref_mut(),
                        );
                        ctx.inverse_direction = false;
                        match leg_res {
                            Ok(mut t) => {
                                t.nodes.reverse();
                                t.build_indices();
                                t
                            }
                            Err(RoutingError::NoTrackFound(ref msg)) if msg == "__ISLAND__" => {
                                if island_pairs.freeze_count() < 5 {
                                    island_pairs.freeze_temp_pairs();
                                    retry_for_island = true;
                                    break;
                                }
                                return Err(RoutingError::NoTrackFound("island detected".into()));
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        match self.search_routed_leg(
                            start_wp,
                            end_wp,
                            ref_tracks[leg].as_ref(),
                            &mut ctx,
                            &mut graph,
                            scratch,
                            eval_scratch,
                            &mut island_pairs,
                            telemetry.as_deref_mut(),
                        ) {
                            Ok(t) => t,
                            Err(RoutingError::NoTrackFound(ref msg)) if msg == "__ISLAND__" => {
                                if island_pairs.freeze_count() < 5 {
                                    island_pairs.freeze_temp_pairs();
                                    retry_for_island = true;
                                    break;
                                }
                                return Err(RoutingError::NoTrackFound("island detected".into()));
                            }
                            Err(e) => return Err(e),
                        }
                    };

                    if leg > 0 {
                        matched[leg].index_in_track = total_track.nodes.len().saturating_sub(1);
                    }
                    total_track.append_track(seg.clone());
                    last_tracks[leg] = Some(seg);
                }

                if retry_for_island {
                    continue 'island_retry;
                }

                total_track.post_elevation_check();
                total_track.recalc_stats_with_filter(|c| {
                    if graph.elevation_type(c.ilon, c.ilat) == 1 {
                        5.0
                    } else {
                        10.0
                    }
                });
                if let Some(last_wp) = matched.last_mut() {
                    last_wp.index_in_track = total_track.nodes.len().saturating_sub(1);
                }
                total_track.matched_waypoints = matched.clone();
                total_track.pois = req.pois.clone();
                total_track.export_waypoints = req.export_waypoints;
                total_track.export_corrected_waypoints = req.export_corrected_waypoints;
                total_track.showspeed = cfg.show_speed;
                total_track.show_speed_profile = cfg.show_speed_profile;
                total_track.show_time = cfg.show_time;

                process_voice_hints(
                    &mut total_track,
                    cfg.turn_instruction_mode,
                    cfg.turn_instruction_roundabouts,
                    cfg.turn_instruction_catching_range,
                    cfg.car_mode,
                    cfg.bike_mode,
                );

                if alt_idx == alt_target {
                    final_track = Some(total_track);
                }
            }
            break 'island_retry;
        }

        let track = final_track.ok_or_else(|| RoutingError::NoTrackFound("empty result".into()))?;
        let t_fmt = telemetry.is_some().then(std::time::Instant::now);
        let formatted = format_track(&track, req.format);
        if let Some(tel) = telemetry {
            if let Some(t0) = t_fmt {
                tel.format_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            tel.total_tiles = graph.tiles.len();
            tel.total_arcs = graph.total_dir_arcs();
        }
        let file_base = req.track_name.as_deref().unwrap_or("brouter");
        Ok(RouteOutput {
            track: Some(track),
            formatted,
            mime_type: req.format.mime_type(false),
            file_name: format!("{file_base}.{}", req.format.extension()),
        })
    }

    fn match_all_waypoints(
        &self,
        req: &RoutingRequest,
        cfg: &RoutingConfig,
        graph: &mut QueryGraph<'_>,
        island_pairs: &NodePairSet,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
    ) -> Result<Vec<MatchedWaypoint>> {
        let mut matched: Vec<MatchedWaypoint> = req
            .waypoints
            .iter()
            .map(|w| {
                let mut mwp = MatchedWaypoint::new(&w.name, w.coord);
                if w.is_direct {
                    mwp.wpt_type = WaypointType::Direct;
                } else if w.is_meeting {
                    mwp.wpt_type = WaypointType::Meeting;
                }
                mwp
            })
            .collect();

        let mut ok = match_waypoints_to_graph(
            graph,
            &mut matched,
            cfg.waypoint_catching_range,
            island_pairs,
            &mut scratch.io_buf,
            eval_scratch,
        )?;

        if !ok && cfg.use_dynamic_distance {
            ok = match_waypoints_to_graph(
                graph,
                &mut matched,
                -MAX_DYNAMIC_RANGE,
                island_pairs,
                &mut scratch.io_buf,
                eval_scratch,
            )?;
        }

        if !ok && let Some(missing) = matched.iter().find(|m| m.crosspoint.is_none()) {
            return Err(RoutingError::WaypointNotMapped(missing.name.clone()));
        }
        Ok(matched)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_routed_leg(
        &self,
        start_wp: &MatchedWaypoint,
        end_wp: &MatchedWaypoint,
        ref_track: Option<&OsmTrack>,
        ctx: &mut SearchContext,
        graph: &mut QueryGraph<'_>,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
        island_pairs: &mut NodePairSet,
        telemetry: Option<&mut RouteTelemetry>,
    ) -> Result<OsmTrack> {
        ctx.clean_nogo_list(&[start_wp.waypoint, end_wp.waypoint]);
        graph.clear_airdist_cache();
        let res = self.search_routed_leg_inner(
            start_wp,
            end_wp,
            ref_track,
            ctx,
            graph,
            scratch,
            eval_scratch,
            island_pairs,
            telemetry,
        );
        ctx.restore_nogo_list();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn search_routed_leg_inner(
        &self,
        start_wp: &MatchedWaypoint,
        end_wp: &MatchedWaypoint,
        ref_track: Option<&OsmTrack>,
        ctx: &mut SearchContext,
        graph: &mut QueryGraph<'_>,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
        island_pairs: &mut NodePairSet,
        mut telemetry: Option<&mut RouteTelemetry>,
    ) -> Result<OsmTrack> {
        let mut guide: Option<GuidePath> = None;
        let p1 = ctx.config.pass1_coefficient;
        let p2 = ctx.config.pass2_coefficient;

        let is_kin_nocost = matches!(self.model, PathModel::KinematicNoCost(_));
        let certified_min_cf = self.profile.min_certified_cost_factor();

        // Bidirectional A* in Fast policy (when profile doesn't disable Pass 2):
        // - Short & regional legs (< 25 km) or alternatives: single-pass Bidirectional A*.
        // - Long legs (>= 25 km): Stage 1 greedy bidirectional guide pass (using the profile's
        //   `pass1_coefficient`) + Stage 2 corridor-pruned Bidirectional A* (accelerating both
        //   cold and warm queries without offline preprocessing or route caching).
        if self.policy == SearchPolicy::Fast && p2 >= 0.0 {
            let _active_guard = ActiveQueryGuard::enter();
            let alt_ref = if ref_track.is_none() {
                self.index.as_deref().and_then(|idx| idx.alt.as_deref())
            } else {
                None
            };
            let h_scale = if is_kin_nocost {
                0.95
            } else if certified_min_cf > 0.0 {
                (certified_min_cf * 1.12).min(1.12)
            } else if self.fkm.is_some() {
                1.12
            } else {
                1.0
            };
            let start_cp = start_wp.crosspoint.unwrap_or(start_wp.waypoint);
            let end_cp = end_wp.crosspoint.unwrap_or(end_wp.waypoint);
            let airdist_m = start_cp.distance_to(end_cp);
            const CORRIDOR_RADIUS: i32 = 1;
            let use_two_stage = ref_track.is_none() && airdist_m >= 25_000.0;

            let mut bwd_scratch = scratch.take_peer();

            // Tier-3 MLD/CRP fast path: when an MLD index is attached on a long non-alternative
            // leg (>= 25 km), query the 3-level scalar hierarchy first (~1-8 ms, nogo-aware via
            // dirty cells!) to extract a near-optimal real-tile corridor and skip unindexed Stage 1.
            let mld_corridor = if ref_track.is_none()
                && airdist_m >= 25_000.0
                && let Some(mld) = self.index.as_deref().and_then(|idx| idx.mld.as_deref())
                && let (Some(sn1), Some(sn2), Some(en1), Some(en2)) =
                    (start_wp.node1, start_wp.node2, end_wp.node1, end_wp.node2)
            {
                let t_mld = telemetry.is_some().then(std::time::Instant::now);
                let mld_res = mld.query_corridor_for_model(
                    [sn1, sn2],
                    [en1, en2],
                    &ctx.active_nogos,
                    ctx.inverse_direction,
                    self.fkm.is_some(),
                );
                if let (Some(t0), Some(tel)) = (t_mld, telemetry.as_deref_mut()) {
                    tel.s1_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(ref r) = mld_res {
                        tel.s1_pops += r.mld_pops;
                    }
                }
                mld_res
            } else {
                None
            };

            let winning_res: Result<AstarOutcome> = if let Some(mld_res) = mld_corridor {
                let orig_timeout = ctx.config.timeout_ms;
                let leg_clock_start = self.now_ms.as_ref().map(|f| f());
                let leg_wall_start = std::time::Instant::now();

                // Certified narrow-first MLD fast path: when ALT supplies a certified lower bound
                // close to the #1 MLD scalar cost and Phase 2 widened the corridor significantly,
                // try the tight primary corridor first; if its verified cost is within 0.5% of the
                // certified lower bound, accept immediately without loading the widened tiles.
                let cert_lb = alt_ref
                    .filter(|a| {
                        a.certified
                            && !ctx.inverse_direction
                            && a.num_cells > 0
                            && ctx
                                .active_nogos
                                .iter()
                                .all(|n| n.weight.is_none_or(|w| w >= 0.0 && w.is_finite()))
                    })
                    .and_then(|a| {
                        let (sn1, sn2, en1, en2) = (
                            start_wp.node1?,
                            start_wp.node2?,
                            end_wp.node1?,
                            end_wp.node2?,
                        );
                        let leg = a.prepare_leg([sn1, sn2], [en1, en2]);
                        let lb = a
                            .lb_to_end(&leg, start_cp)
                            .max(a.lb_from_start(&leg, end_cp));
                        (lb > 0).then_some(lb)
                    });
                let mut narrow_guide: Option<GuidePath> = None;
                let mut certified_hit = false;
                if let Some(lb) = cert_lb
                    && mld_res.primary_corridor.len() + 48 < mld_res.corridor_cells.len()
                    && mld_res.scalar_cost <= (f64::from(lb) * 1.06) as u64
                {
                    let primary = &mld_res.primary_corridor;
                    let preloaded = graph
                        .attach_corridor(primary, &mut scratch.io_buf, eval_scratch)
                        .unwrap_or(false);
                    let narrow_cfg = BidirConfig {
                        h_scale,
                        greedy_guide: false,
                        initial_upper_bound: None,
                        allowed_tiles: Some(primary),
                        fast_lane: FastLane::default(),
                        corridor_preloaded: preloaded,
                        parallel_stage2: preloaded
                            && primary.len() >= 32
                            && ActiveQueryGuard::low_concurrency(),
                        alt: alt_ref,
                    };
                    let t_s2 = telemetry.is_some().then(std::time::Instant::now);
                    let narrow_out = match &self.fkm {
                        None => run_bidir_astar_std_configured(
                            start_wp,
                            end_wp,
                            narrow_cfg,
                            ref_track,
                            ctx,
                            graph,
                            &self.profile,
                            scratch,
                            &mut bwd_scratch,
                            eval_scratch,
                            island_pairs,
                            &self.cancel,
                            self.now_ms.as_ref(),
                        ),
                        Some(fkm) => run_bidir_astar_kin_configured(
                            start_wp,
                            end_wp,
                            narrow_cfg,
                            ref_track,
                            fkm,
                            ctx,
                            graph,
                            &self.profile,
                            scratch,
                            &mut bwd_scratch,
                            eval_scratch,
                            island_pairs,
                            &self.cancel,
                            self.now_ms.as_ref(),
                        ),
                    };
                    if let (Some(t0), Some(tel)) = (t_s2, telemetry.as_deref_mut()) {
                        tel.s2_ms += t0.elapsed().as_secs_f64() * 1000.0;
                        tel.s2_pops += scratch.last_settled_pops + bwd_scratch.last_settled_pops;
                        tel.s2_tiles = graph.tiles.len();
                    }
                    if let Ok(AstarOutcome::Found(g)) = narrow_out {
                        if f64::from(g.total_cost) <= f64::from(lb) * 1.005 {
                            certified_hit = true;
                        }
                        narrow_guide = Some(g);
                    }
                }

                let s2_out = if certified_hit {
                    Ok(AstarOutcome::Found(narrow_guide.take().unwrap()))
                } else {
                    let corridor = mld_res.corridor_cells;
                    let corridor_preloaded = graph
                        .attach_corridor(&corridor, &mut scratch.io_buf, eval_scratch)
                        .unwrap_or(false);
                    let s2_cfg = BidirConfig {
                        h_scale,
                        greedy_guide: false,
                        initial_upper_bound: narrow_guide.as_ref().map(|g| g.total_cost),
                        allowed_tiles: Some(&corridor),
                        fast_lane: FastLane::default(),
                        corridor_preloaded,
                        parallel_stage2: corridor_preloaded
                            && corridor.len() >= 32
                            && ActiveQueryGuard::low_concurrency(),
                        alt: alt_ref,
                    };
                    let t_s2 = telemetry.is_some().then(std::time::Instant::now);
                    let out = match &self.fkm {
                        None => run_bidir_astar_std_configured(
                            start_wp,
                            end_wp,
                            s2_cfg,
                            ref_track,
                            ctx,
                            graph,
                            &self.profile,
                            scratch,
                            &mut bwd_scratch,
                            eval_scratch,
                            island_pairs,
                            &self.cancel,
                            self.now_ms.as_ref(),
                        ),
                        Some(fkm) => run_bidir_astar_kin_configured(
                            start_wp,
                            end_wp,
                            s2_cfg,
                            ref_track,
                            fkm,
                            ctx,
                            graph,
                            &self.profile,
                            scratch,
                            &mut bwd_scratch,
                            eval_scratch,
                            island_pairs,
                            &self.cancel,
                            self.now_ms.as_ref(),
                        ),
                    };
                    if let (Some(t0), Some(tel)) = (t_s2, telemetry.as_deref_mut()) {
                        tel.s2_ms += t0.elapsed().as_secs_f64() * 1000.0;
                        tel.s2_pops += scratch.last_settled_pops + bwd_scratch.last_settled_pops;
                        tel.s2_tiles = graph.tiles.len();
                    }
                    out
                };
                match s2_out {
                    Ok(AstarOutcome::Found(g)) => {
                        let best = match narrow_guide {
                            Some(ng) if ng.total_cost < g.total_cost => ng,
                            _ => g,
                        };
                        Ok(AstarOutcome::Found(best))
                    }
                    Ok(AstarOutcome::NotFound) if narrow_guide.is_some() => {
                        Ok(AstarOutcome::Found(narrow_guide.unwrap()))
                    }
                    Err(e) => Err(e),
                    Ok(_) => {
                        // Discard any speculative island state and share remaining timeout on fallback.
                        island_pairs.clear_temp_pairs();
                        let elapsed_ms = if let (Some(clock), Some(start_ms)) =
                            (self.now_ms.as_ref(), leg_clock_start)
                        {
                            clock().saturating_sub(start_ms)
                        } else {
                            leg_wall_start.elapsed().as_millis() as u64
                        };
                        if let Some(limit) = orig_timeout {
                            if elapsed_ms >= limit {
                                scratch.put_peer(bwd_scratch);
                                return Err(RoutingError::Timeout(limit));
                            }
                            ctx.config.timeout_ms = Some(limit.saturating_sub(elapsed_ms));
                        }
                        let exact_cfg = BidirConfig {
                            alt: alt_ref,
                            ..BidirConfig::exact(h_scale)
                        };
                        let fb = match &self.fkm {
                            None => run_bidir_astar_std_configured(
                                start_wp,
                                end_wp,
                                exact_cfg,
                                ref_track,
                                ctx,
                                graph,
                                &self.profile,
                                scratch,
                                &mut bwd_scratch,
                                eval_scratch,
                                island_pairs,
                                &self.cancel,
                                self.now_ms.as_ref(),
                            ),
                            Some(fkm) => run_bidir_astar_kin_configured(
                                start_wp,
                                end_wp,
                                exact_cfg,
                                ref_track,
                                fkm,
                                ctx,
                                graph,
                                &self.profile,
                                scratch,
                                &mut bwd_scratch,
                                eval_scratch,
                                island_pairs,
                                &self.cancel,
                                self.now_ms.as_ref(),
                            ),
                        };
                        ctx.config.timeout_ms = orig_timeout;
                        match fb {
                            Err(RoutingError::Timeout(_)) => {
                                Err(RoutingError::Timeout(orig_timeout.unwrap_or(0)))
                            }
                            other => other,
                        }
                    }
                }
            } else if use_two_stage {
                let (s1_cfg, s1_fallback_cfg) = if self.fkm.is_some() {
                    let g1_fb = if p1 > 0.0 { p1 } else { 1.4 };
                    (
                        BidirConfig {
                            h_scale: 1.15,
                            greedy_guide: false,
                            initial_upper_bound: None,
                            allowed_tiles: None,
                            fast_lane: FastLane {
                                max_cost_factor: 0.0,
                                min_speed_kmh: 75.0,
                                exempt_radius_m: 8_000.0,
                            },
                            corridor_preloaded: false,
                            parallel_stage2: false,
                            alt: alt_ref,
                        },
                        BidirConfig {
                            h_scale: g1_fb,
                            greedy_guide: true,
                            initial_upper_bound: None,
                            allowed_tiles: None,
                            fast_lane: FastLane::default(),
                            corridor_preloaded: false,
                            parallel_stage2: false,
                            alt: alt_ref,
                        },
                    )
                } else {
                    let base_h = if p1 > 0.0 { p1.min(1.55) } else { 1.5 };
                    let dist_ramp = ((airdist_m - 100_000.0) / 60_000.0).clamp(0.0, 1.0);
                    let g1_h = (base_h + 0.20 * dist_ramp).min(1.70);
                    let fast_lane = if airdist_m >= 30_000.0 {
                        FastLane {
                            max_cost_factor: 3.5,
                            min_speed_kmh: 0.0,
                            exempt_radius_m: 5_000.0,
                        }
                    } else {
                        FastLane::default()
                    };
                    (
                        BidirConfig {
                            h_scale: g1_h,
                            greedy_guide: true,
                            initial_upper_bound: None,
                            allowed_tiles: None,
                            fast_lane,
                            corridor_preloaded: false,
                            parallel_stage2: false,
                            alt: alt_ref,
                        },
                        BidirConfig {
                            h_scale: g1_h,
                            greedy_guide: true,
                            initial_upper_bound: None,
                            allowed_tiles: None,
                            fast_lane: FastLane::default(),
                            corridor_preloaded: false,
                            parallel_stage2: false,
                            alt: alt_ref,
                        },
                    )
                };
                let orig_timeout = ctx.config.timeout_ms;
                let s1_clock_start = self.now_ms.as_ref().map(|f| f());
                let s1_wall_start = std::time::Instant::now();
                let mut s1_out = match &self.fkm {
                    None => run_bidir_astar_std_configured(
                        start_wp,
                        end_wp,
                        s1_cfg,
                        ref_track,
                        ctx,
                        graph,
                        &self.profile,
                        scratch,
                        &mut bwd_scratch,
                        eval_scratch,
                        island_pairs,
                        &self.cancel,
                        self.now_ms.as_ref(),
                    ),
                    Some(fkm) => run_bidir_astar_kin_configured(
                        start_wp,
                        end_wp,
                        s1_cfg,
                        ref_track,
                        fkm,
                        ctx,
                        graph,
                        &self.profile,
                        scratch,
                        &mut bwd_scratch,
                        eval_scratch,
                        island_pairs,
                        &self.cancel,
                        self.now_ms.as_ref(),
                    ),
                };
                let mut s1_pops = scratch.last_settled_pops + bwd_scratch.last_settled_pops;
                // Automatic unfiltered Stage-1 fallback if fast-lane graph was disconnected
                // (e.g., an unpaved mountain pass or ferry where all crossings exceed max_cost_factor).
                if s1_cfg.fast_lane.is_active()
                    && matches!(s1_out, Ok(AstarOutcome::NotFound | AstarOutcome::Island))
                {
                    let elapsed_ms = if let (Some(clock), Some(start_ms)) =
                        (self.now_ms.as_ref(), s1_clock_start)
                    {
                        clock().saturating_sub(start_ms)
                    } else {
                        s1_wall_start.elapsed().as_millis() as u64
                    };
                    if let Some(limit) = orig_timeout {
                        ctx.config.timeout_ms = Some(limit.saturating_sub(elapsed_ms));
                    }
                    s1_out = match &self.fkm {
                        None => run_bidir_astar_std_configured(
                            start_wp,
                            end_wp,
                            s1_fallback_cfg,
                            ref_track,
                            ctx,
                            graph,
                            &self.profile,
                            scratch,
                            &mut bwd_scratch,
                            eval_scratch,
                            island_pairs,
                            &self.cancel,
                            self.now_ms.as_ref(),
                        ),
                        Some(fkm) => run_bidir_astar_kin_configured(
                            start_wp,
                            end_wp,
                            s1_fallback_cfg,
                            ref_track,
                            fkm,
                            ctx,
                            graph,
                            &self.profile,
                            scratch,
                            &mut bwd_scratch,
                            eval_scratch,
                            island_pairs,
                            &self.cancel,
                            self.now_ms.as_ref(),
                        ),
                    };
                    ctx.config.timeout_ms = orig_timeout;
                    s1_pops += scratch.last_settled_pops + bwd_scratch.last_settled_pops;
                }
                if let Some(tel) = telemetry.as_deref_mut() {
                    tel.s1_ms += s1_wall_start.elapsed().as_secs_f64() * 1000.0;
                    tel.s1_pops += s1_pops;
                    tel.s1_tiles = graph.tiles.len();
                }
                match s1_out {
                    Ok(AstarOutcome::Found(guide1)) => {
                        const CORRIDOR_CELL_SIZE: i32 = 1_000_000 / 32;
                        let mut corridor: rustc_hash::FxHashSet<(i32, i32)> =
                            rustc_hash::FxHashSet::default();
                        for step in &guide1.steps {
                            for node in [step.source, step.target] {
                                if !node.is_none() {
                                    let c = graph.node(node).coord;
                                    let cx = c.ilon.rem_euclid(360_000_000) / CORRIDOR_CELL_SIZE;
                                    let cy = c.ilat.clamp(0, 179_999_999) / CORRIDOR_CELL_SIZE;
                                    for dy in -CORRIDOR_RADIUS..=CORRIDOR_RADIUS {
                                        for dx in -CORRIDOR_RADIUS..=CORRIDOR_RADIUS {
                                            corridor.insert((cx + dx, cy + dy));
                                        }
                                    }
                                }
                            }
                        }
                        let corridor_preloaded = graph
                            .attach_corridor(&corridor, &mut scratch.io_buf, eval_scratch)
                            .unwrap_or(false);
                        let elapsed_ms = if let (Some(clock), Some(start_ms)) =
                            (self.now_ms.as_ref(), s1_clock_start)
                        {
                            clock().saturating_sub(start_ms)
                        } else {
                            s1_wall_start.elapsed().as_millis() as u64
                        };
                        if let Some(limit) = orig_timeout {
                            if elapsed_ms >= limit {
                                scratch.put_peer(bwd_scratch);
                                return Err(RoutingError::Timeout(limit));
                            }
                            ctx.config.timeout_ms = Some(limit.saturating_sub(elapsed_ms));
                        }
                        let s2_cfg = BidirConfig {
                            h_scale,
                            greedy_guide: false,
                            initial_upper_bound: Some(guide1.total_cost),
                            allowed_tiles: Some(&corridor),
                            fast_lane: FastLane::default(),
                            corridor_preloaded,
                            parallel_stage2: corridor_preloaded
                                && corridor.len() >= 48
                                && ActiveQueryGuard::low_concurrency(),
                            alt: alt_ref,
                        };
                        let t_s2 = telemetry.is_some().then(std::time::Instant::now);
                        let s2_out = match &self.fkm {
                            None => run_bidir_astar_std_configured(
                                start_wp,
                                end_wp,
                                s2_cfg,
                                ref_track,
                                ctx,
                                graph,
                                &self.profile,
                                scratch,
                                &mut bwd_scratch,
                                eval_scratch,
                                island_pairs,
                                &self.cancel,
                                self.now_ms.as_ref(),
                            ),
                            Some(fkm) => run_bidir_astar_kin_configured(
                                start_wp,
                                end_wp,
                                s2_cfg,
                                ref_track,
                                fkm,
                                ctx,
                                graph,
                                &self.profile,
                                scratch,
                                &mut bwd_scratch,
                                eval_scratch,
                                island_pairs,
                                &self.cancel,
                                self.now_ms.as_ref(),
                            ),
                        };
                        ctx.config.timeout_ms = orig_timeout;
                        if let (Some(t0), Some(tel)) = (t_s2, telemetry.as_deref_mut()) {
                            tel.s2_ms += t0.elapsed().as_secs_f64() * 1000.0;
                            tel.s2_pops +=
                                scratch.last_settled_pops + bwd_scratch.last_settled_pops;
                            tel.s2_tiles = graph.tiles.len();
                        }
                        match s2_out {
                            Ok(AstarOutcome::Found(guide2))
                                if guide2.total_cost <= guide1.total_cost =>
                            {
                                Ok(AstarOutcome::Found(guide2))
                            }
                            Ok(_) => Ok(AstarOutcome::Found(guide1)),
                            Err(RoutingError::Timeout(_)) => {
                                Err(RoutingError::Timeout(orig_timeout.unwrap_or(0)))
                            }
                            Err(e) => Err(e),
                        }
                    }
                    other => other,
                }
            } else {
                let exact_cfg = BidirConfig {
                    alt: alt_ref,
                    ..BidirConfig::exact(h_scale)
                };
                let t_s2 = telemetry.is_some().then(std::time::Instant::now);
                let res = match &self.fkm {
                    None => run_bidir_astar_std_configured(
                        start_wp,
                        end_wp,
                        exact_cfg,
                        ref_track,
                        ctx,
                        graph,
                        &self.profile,
                        scratch,
                        &mut bwd_scratch,
                        eval_scratch,
                        island_pairs,
                        &self.cancel,
                        self.now_ms.as_ref(),
                    ),
                    Some(fkm) => run_bidir_astar_kin_configured(
                        start_wp,
                        end_wp,
                        exact_cfg,
                        ref_track,
                        fkm,
                        ctx,
                        graph,
                        &self.profile,
                        scratch,
                        &mut bwd_scratch,
                        eval_scratch,
                        island_pairs,
                        &self.cancel,
                        self.now_ms.as_ref(),
                    ),
                };
                if let (Some(t0), Some(tel)) = (t_s2, telemetry.as_deref_mut()) {
                    tel.s2_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    tel.s2_pops += scratch.last_settled_pops + bwd_scratch.last_settled_pops;
                    tel.s2_tiles = graph.tiles.len();
                }
                res
            };
            scratch.put_peer(bwd_scratch);
            let outcome = winning_res?;
            let winning = match outcome {
                AstarOutcome::Found(g) => g,
                AstarOutcome::Island => {
                    return Err(RoutingError::NoTrackFound("__ISLAND__".into()));
                }
                AstarOutcome::NotFound | AstarOutcome::NodeLimitReached => {
                    return Err(RoutingError::NoTrackFound("bidir".into()));
                }
            };
            let t_rep = telemetry.is_some().then(std::time::Instant::now);
            let out = replay_guide_track(
                &winning,
                start_wp,
                end_wp,
                ref_track,
                &self.model,
                self.fkm.as_ref(),
                ctx,
                graph,
                &self.profile,
                eval_scratch,
            );
            if let (Some(t0), Some(tel)) = (t_rep, telemetry) {
                tel.replay_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            return out;
        }

        // ExactCompat / KinematicNoCost legacy 2-pass search
        if p1 >= 0.0 {
            match self.run_pass(
                start_wp,
                end_wp,
                p1,
                false,
                None,
                ref_track,
                None,
                ctx,
                graph,
                scratch,
                eval_scratch,
                island_pairs,
            )? {
                AstarOutcome::Found(g) => guide = Some(g),
                AstarOutcome::Island => {
                    return Err(RoutingError::NoTrackFound("__ISLAND__".into()));
                }
                AstarOutcome::NotFound | AstarOutcome::NodeLimitReached => {
                    return Err(RoutingError::NoTrackFound("pass 0".into()));
                }
            }
        }
        // Pass 2 (exact refinement pass with cost-cutting against Pass 1)
        if p2 >= 0.0 {
            let (eff_p2, early_stop) = match self.policy {
                SearchPolicy::ExactCompat => (p2, p2 == 0.0),
                SearchPolicy::Fast => {
                    if p2 == 0.0 && !is_kin_nocost {
                        let h = if certified_min_cf > 0.0 {
                            certified_min_cf
                        } else {
                            1.0
                        };
                        (h, true)
                    } else {
                        (p2, p2 == 0.0)
                    }
                }
            };
            match self.run_pass(
                start_wp,
                end_wp,
                eff_p2,
                early_stop,
                guide.as_ref(),
                ref_track,
                None,
                ctx,
                graph,
                scratch,
                eval_scratch,
                island_pairs,
            )? {
                AstarOutcome::Found(g) => guide = Some(g),
                AstarOutcome::Island => {
                    return Err(RoutingError::NoTrackFound("__ISLAND__".into()));
                }
                AstarOutcome::NotFound | AstarOutcome::NodeLimitReached => {
                    return Err(RoutingError::NoTrackFound("pass 1".into()));
                }
            }
        }

        let winning = guide.ok_or_else(|| RoutingError::NoTrackFound("no guide track".into()))?;

        // Linear O(path_len) detail replay — ZERO graph wipe, ZERO tile re-decode, ZERO A*!
        replay_guide_track(
            &winning,
            start_wp,
            end_wp,
            ref_track,
            &self.model,
            self.fkm.as_ref(),
            ctx,
            graph,
            &self.profile,
            eval_scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pass(
        &self,
        start_wp: &MatchedWaypoint,
        end_wp: &MatchedWaypoint,
        air_factor: f64,
        early_stop_on_f: bool,
        cost_cutting: Option<&GuidePath>,
        ref_track: Option<&OsmTrack>,
        node_limit: Option<usize>,
        ctx: &mut SearchContext,
        graph: &mut QueryGraph<'_>,
        scratch: &mut SearchScratch,
        eval_scratch: &mut EvalScratch,
        island_pairs: &mut NodePairSet,
    ) -> Result<AstarOutcome> {
        match &self.fkm {
            None => run_astar_std(
                start_wp,
                end_wp,
                air_factor,
                early_stop_on_f,
                cost_cutting,
                ref_track,
                node_limit,
                ctx,
                graph,
                &self.profile,
                scratch,
                eval_scratch,
                island_pairs,
                &self.cancel,
                self.now_ms.as_ref(),
            ),
            Some(fkm) => run_astar_kin(
                start_wp,
                end_wp,
                air_factor,
                early_stop_on_f,
                cost_cutting,
                ref_track,
                node_limit,
                fkm,
                ctx,
                graph,
                &self.profile,
                scratch,
                eval_scratch,
                island_pairs,
                &self.cancel,
                self.now_ms.as_ref(),
            ),
        }
    }
}

fn build_beeline_segment(
    start_wp: &MatchedWaypoint,
    end_wp: &MatchedWaypoint,
    seg_num: usize,
) -> OsmTrack {
    let c1 = start_wp.crosspoint.unwrap_or(start_wp.waypoint);
    let c2 = end_wp.crosspoint.unwrap_or(end_wp.waypoint);
    let dist = distance(c1.ilon, c1.ilat, c2.ilon, c2.ilat)
        .round()
        .max(1.0) as i32;

    let msg = MessageData {
        linkdist: dist,
        way_key_values: Some(format!("direct_segment={seg_num}")),
        lon: c2.ilon,
        lat: c2.ilat,
        ele: i16::MIN,
        time: 1.0,
        ..Default::default()
    };

    let mut t = OsmTrack::new("beeline");
    t.nodes.push(PathElement::new(c1, i16::MIN, 0, None));
    t.nodes.push(PathElement::new(c2, i16::MIN, 0, Some(msg)));
    t.cost = 0;
    t.build_indices();
    t
}
