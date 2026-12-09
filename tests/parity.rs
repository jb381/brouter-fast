//! End-to-end parity & feature integration tests comparing `brouter-fast` against `brouter-core`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use brouter_core::{
    EngineMode, NogoArea, OutputFormat, RoutingEngine, RoutingError, RoutingRequest,
    TurnInstructionMode, WaypointInput,
};
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::{FastRoutingEngine, SearchPolicy};
use brouter_mapaccess::{FileSegmentSource, SegmentSource};
use brouter_util::RawCoord;

fn workspace_paths() -> Option<(PathBuf, PathBuf)> {
    let seg = ["segments-full", "../segments-full"]
        .into_iter()
        .map(PathBuf::from)
        .find(|d| d.join("E5_N50.rd5").exists())?;
    let prof = ["fixtures/profiles2", "../fixtures/profiles2"]
        .into_iter()
        .map(PathBuf::from)
        .find(|d| d.join("lookups.dat").exists())?;
    Some((seg, prof))
}

fn load_profile(
    profiles_dir: &Path,
    name: &str,
    overrides: &[(&str, &str)],
) -> Arc<CompiledProfile> {
    let lookups = Arc::new(
        LookupMetadata::from_file(profiles_dir.join("lookups.dat")).expect("load lookups.dat"),
    );
    let ovr: HashMap<String, String> = overrides
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    Arc::new(
        CompiledProfile::from_file(profiles_dir.join(format!("{name}.brf")), lookups, &ovr)
            .expect("compile profile"),
    )
}

fn req_from_coords(coords: &[(f64, f64)]) -> RoutingRequest {
    let wps = coords
        .iter()
        .enumerate()
        .map(|(i, &(lon, lat))| WaypointInput::from_lon_lat(format!("wp{i}"), lon, lat))
        .collect();
    RoutingRequest::new(wps)
}

fn assert_route_parity(
    core: &RoutingEngine,
    fast: &FastRoutingEngine,
    req: &RoutingRequest,
    label: &str,
    exact: bool,
) {
    let c_out = core.route(req).expect("core route");
    let f_out = fast.route(req).expect("fast route");
    let ct = c_out.track.as_ref().expect("core track");
    let ft = f_out.track.as_ref().expect("fast track");
    if exact {
        assert_eq!(ct.cost, ft.cost, "{label}: exact cost mismatch");
        assert_eq!(ct.distance, ft.distance, "{label}: exact distance mismatch");
        assert_eq!(ct.ascend, ft.ascend, "{label}: exact ascend mismatch");
    } else {
        let cost_pct = if ct.cost > 0 {
            ((ft.cost - ct.cost).abs() as f64 / ct.cost as f64) * 100.0
        } else {
            0.0
        };
        let dist_pct = if ct.distance > 0 {
            ((ft.distance - ct.distance).abs() as f64 / ct.distance as f64) * 100.0
        } else {
            0.0
        };
        // Either strictly lower cost or within 0.5% parity tolerance
        assert!(
            ft.cost <= ct.cost || (cost_pct <= 0.5 && dist_pct <= 0.5),
            "{label}: core(cost={}, dist={}) vs fast(cost={}, dist={}) diff=({cost_pct:.2}%, {dist_pct:.2}%)",
            ct.cost,
            ct.distance,
            ft.cost,
            ft.distance,
        );
    }
}

#[test]
fn exact_compat_and_fast_parity_urban_and_features() {
    let Some((seg, prof_dir)) = workspace_paths() else {
        return;
    };
    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&seg));
    let trekking = load_profile(&prof_dir, "trekking", &[]);
    let core = RoutingEngine::new(Arc::clone(&source), Arc::clone(&trekking));
    let fast = FastRoutingEngine::new(Arc::clone(&source), Arc::clone(&trekking));
    let compat = FastRoutingEngine::new(Arc::clone(&source), Arc::clone(&trekking))
        .with_policy(SearchPolicy::ExactCompat);

    // 1. Short urban route: both Fast and ExactCompat should match bit-exact
    let base_req = req_from_coords(&[(8.6821, 50.1109), (8.6512, 50.1155)]);
    assert_route_parity(&core, &compat, &base_req, "urban ExactCompat", true);
    assert_route_parity(&core, &fast, &base_req, "urban Fast", true);

    // 2. Cold (uncached) engine must also match bit-exact
    let cold = FastRoutingEngine::new_uncached(Arc::clone(&source), Arc::clone(&trekking));
    assert_route_parity(&core, &cold, &base_req, "urban Cold", true);

    // 3. Multi-via 3 waypoints
    let via_req = req_from_coords(&[(8.6821, 50.1109), (8.6700, 50.1250), (8.6512, 50.1155)]);
    assert_route_parity(&core, &fast, &via_req, "via 3pts", true);

    // 4. Direct beeline leg
    let mut direct_req =
        req_from_coords(&[(8.6821, 50.1109), (8.6650, 50.1140), (8.6512, 50.1155)]);
    direct_req.waypoints[0].is_direct = true;
    assert_route_parity(&core, &fast, &direct_req, "direct leg", true);

    // 5. Alternatives 1 & 2
    for alt in [1u8, 2u8] {
        let mut alt_req = req_from_coords(&[(8.6821, 50.1109), (8.6100, 50.1100)]);
        alt_req.alternative_idx = alt;
        assert_route_parity(&core, &fast, &alt_req, &format!("alt {alt}"), false);
    }

    // 6. Nogos: circle, polygon, polyline
    let mut nogo_c = base_req.clone();
    nogo_c.nogos.push(NogoArea::circle(
        "nc",
        RawCoord::from_lon_lat(8.6680, 50.1135),
        350.0,
        None,
    ));
    assert_route_parity(&core, &fast, &nogo_c, "nogo circle", true);

    let mut nogo_p = base_req.clone();
    nogo_p.nogos.push(NogoArea::polygon(
        "np",
        vec![
            RawCoord::from_lon_lat(8.664, 50.111),
            RawCoord::from_lon_lat(8.672, 50.111),
            RawCoord::from_lon_lat(8.672, 50.116),
            RawCoord::from_lon_lat(8.664, 50.116),
        ],
        true,
        None,
    ));
    assert_route_parity(&core, &fast, &nogo_p, "nogo polygon", true);

    let mut nogo_l = base_req.clone();
    nogo_l.nogos.push(NogoArea::polygon(
        "nl",
        vec![
            RawCoord::from_lon_lat(8.668, 50.108),
            RawCoord::from_lon_lat(8.668, 50.118),
        ],
        false,
        None,
    ));
    assert_route_parity(&core, &fast, &nogo_l, "nogo polyline", true);

    // 7. Voice hints parity
    let mut vh_req = base_req.clone();
    vh_req.turn_instruction_mode = Some(TurnInstructionMode::OsmAndStyle);
    let c_vh = core.route(&vh_req).expect("core vh");
    let f_vh = fast.route(&vh_req).expect("fast vh");
    let ct = c_vh.track.as_ref().unwrap();
    let ft = f_vh.track.as_ref().unwrap();
    assert_eq!(ct.cost, ft.cost, "voice hints cost");
    let c_vhs = ct.voice_hints.as_ref().map(|v| &v.list);
    let f_vhs = ft.voice_hints.as_ref().map(|v| &v.list);
    assert_eq!(
        c_vhs.map(|v| v.len()),
        f_vhs.map(|v| v.len()),
        "voice hints count"
    );

    // 8. All 4 output formats (GPX, GeoJSON, KML, CSV)
    for fmt in [
        OutputFormat::Gpx,
        OutputFormat::GeoJson,
        OutputFormat::Kml,
        OutputFormat::Csv,
    ] {
        let mut r = base_req.clone();
        r.format = fmt;
        let co = core.route(&r).expect("core fmt");
        let fo = fast.route(&r).expect("fast fmt");
        assert_eq!(co.mime_type, fo.mime_type, "mime type for {fmt:?}");
        assert!(!fo.formatted.is_empty(), "formatted output for {fmt:?}");
    }
}

#[test]
fn engine_modes_roundtrip_info_elev_cancel_and_kinematic() {
    let Some((seg, prof_dir)) = workspace_paths() else {
        return;
    };
    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&seg));
    let trekking = load_profile(&prof_dir, "trekking", &[]);
    let core = RoutingEngine::new(Arc::clone(&source), Arc::clone(&trekking));
    let fast = FastRoutingEngine::new(Arc::clone(&source), Arc::clone(&trekking));

    // Roundtrip
    let mut rt_req = req_from_coords(&[(8.6821, 50.1109)]);
    rt_req.engine_mode = EngineMode::Roundtrip;
    rt_req.roundtrip_distance_m = Some(1200.0);
    let rt_out = fast.route(&rt_req).expect("roundtrip");
    let rt_track = rt_out.track.as_ref().expect("roundtrip track");
    assert!(rt_track.distance > 1500, "roundtrip distance too short");

    // GetElev & GetInfo & point_info
    for mode in [EngineMode::GetElev, EngineMode::GetInfo] {
        let mut info_req = req_from_coords(&[(8.6821, 50.1109)]);
        info_req.engine_mode = mode;
        info_req.format = OutputFormat::GeoJson;
        let co = core.route(&info_req).expect("core info");
        let fo = fast.route(&info_req).expect("fast info");
        assert_eq!(co.formatted, fo.formatted, "mode {mode:?} output parity");
    }

    let coord = RawCoord::from_lon_lat(8.6821, 50.1109);
    let c_pi = core.point_info(coord, 250.0).expect("core point_info");
    let f_pi = fast.point_info(coord, 250.0).expect("fast point_info");
    assert_eq!(c_pi.snapped, f_pi.snapped, "point_info snapped");
    assert_eq!(
        c_pi.elevation_m(),
        f_pi.elevation_m(),
        "point_info elevation"
    );

    // Kinematic & KinematicNoCost profiles
    for prof_name in [
        "car-vario",
        "car-vario-nocost",
        "vm-forum-velomobil-schnell",
    ] {
        let p = load_profile(&prof_dir, prof_name, &[]);
        let c_eng = RoutingEngine::new(Arc::clone(&source), Arc::clone(&p));
        let f_eng = FastRoutingEngine::new(Arc::clone(&source), Arc::clone(&p));
        let req = req_from_coords(&[(8.6821, 50.1109), (8.9169, 50.1328)]);
        assert_route_parity(&c_eng, &f_eng, &req, prof_name, false);
    }

    // Cancellation
    let cancel_eng = FastRoutingEngine::new(Arc::clone(&source), Arc::clone(&trekking));
    cancel_eng.cancel_handle().store(true, Ordering::Relaxed);
    let req = req_from_coords(&[(8.6821, 50.1109), (8.6512, 50.1155)]);
    assert!(matches!(
        cancel_eng.route(&req),
        Err(RoutingError::Cancelled)
    ));
}

#[test]
fn heldout_island_recovery_regressions() {
    let Some((seg, prof_dir)) = workspace_paths() else {
        return;
    };
    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&seg));
    let cases = [
        (
            "s_0085_car-vario",
            "car-vario",
            (7.14630, 49.74583),
            (7.15672, 49.72868),
            0.5,
        ),
        (
            "r_0377_trekking",
            "trekking",
            (9.57752, 53.64305),
            (9.69909, 53.75733),
            0.5,
        ),
        (
            "s_0051_mtb",
            "mtb",
            (11.26445, 51.17396),
            (11.26043, 51.11697),
            0.5,
        ),
    ];
    for (name, prof, a, b, max_pct) in cases {
        let p = load_profile(&prof_dir, prof, &[]);
        let c_eng = RoutingEngine::new(Arc::clone(&source), Arc::clone(&p));
        let f_eng = FastRoutingEngine::new(Arc::clone(&source), Arc::clone(&p));
        let req = req_from_coords(&[a, b]);
        let ct = c_eng.route(&req).expect("core").track.unwrap();
        let ft = f_eng
            .route(&req)
            .unwrap_or_else(|e| panic!("[{name}] fast route failed: {e:?}"))
            .track
            .unwrap();
        let pct = (ft.cost - ct.cost) as f64 / ct.cost.max(1) as f64 * 100.0;
        assert!(
            pct <= max_pct,
            "[{name}] cost delta {pct:+.2}% exceeded {max_pct:.2}% (fast={} vs core={})",
            ft.cost,
            ct.cost
        );
    }
}
