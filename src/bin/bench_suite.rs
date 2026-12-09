//! Sophisticated profiling, parity, RSS, and iteration-tracking benchmark suite for `brouter-fast`.
//!
//! Compares `brouter-fast` (cold & warm) against `brouter-core` (in-process) and optional
//! upstream Java BRouter 1.7.10 baselines (`--java-json`), records granular per-stage telemetry
//! (`match`, `s1`, `s2`, `replay`, settled pops, `ns/pop`, tile counts, RSS), diffs against a
//! previous iteration snapshot (`--baseline`), and logs every run to `bench_history.jsonl`.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use brouter_core::{
    NogoArea, OutputFormat, RoutingEngine, RoutingRequest, TurnInstructionMode, WaypointInput,
};
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::{
    CompiledFastProfile, FastRd5Store, FastRoutingEngine, FastTileStore, SearchPolicy,
    SearchScratch, alloc_profile_cache_id,
};
use brouter_mapaccess::{FileSegmentSource, SegmentSource};
use brouter_util::RawCoord;
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Debug, Parser)]
#[command(
    name = "bench_suite",
    about = "Comprehensive profiling, parity, and regression-tracking benchmark suite"
)]
struct Args {
    #[arg(long, default_value = "segments-full")]
    segments: PathBuf,
    #[arg(long, default_value = "fixtures/profiles2")]
    profiles: PathBuf,
    /// Number of timed warm runs per route
    #[arg(long, default_value_t = 3)]
    runs: usize,
    /// Skip `brouter-core` execution (fast iteration mode; uses `--baseline` core timings)
    #[arg(long, default_value_t = false)]
    skip_core: bool,
    /// Skip cold uncached runs (warm-only fast iteration mode)
    #[arg(long, default_value_t = false)]
    skip_cold: bool,
    /// Include all 36 routes/profiles/features (default: 15 core speed routes)
    #[arg(long, default_value_t = false)]
    full: bool,
    /// Filter cases by substring on name or category
    #[arg(long)]
    filter: Option<String>,
    /// Optional Java BRouter 1.7.10 JSON report from `scripts/bench_vs_java.py`
    #[arg(long)]
    java_json: Option<PathBuf>,
    /// Optional previous `bench_suite` JSON snapshot to diff against
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Save full JSON snapshot to this path
    #[arg(long)]
    save: Option<PathBuf>,
    /// Label for this iteration (appended to `bench_history.jsonl` if `--history` is set)
    #[arg(long, default_value = "run")]
    tag: String,
    /// Path to JSONL iteration history log
    #[arg(long)]
    history: Option<PathBuf>,
    /// Cache budget in MiB for raw & overlay caches each (default: store defaults)
    #[arg(long)]
    cache_mb: Option<usize>,
    /// Optional directory containing prebuilt `<profile>.bfidx` acceleration indexes (ALT + MLD)
    #[arg(long)]
    index_dir: Option<PathBuf>,
}

#[derive(Clone)]
struct SuiteCase {
    name: &'static str,
    java_name: &'static str,
    category: &'static str,
    lonlats: &'static str,
    profile: &'static str,
    alt_idx: u8,
    nogo_circle: Option<(f64, f64, f64, Option<f64>)>,
    nogo_poly: Option<&'static [(f64, f64)]>,
    nogo_polyline: Option<&'static [(f64, f64)]>,
    ti_mode: Option<TurnInstructionMode>,
    direct_leg: Option<usize>,
    overrides: &'static [(&'static str, &'static str)],
    in_speed_suite: bool,
}

impl SuiteCase {
    const fn basic(
        name: &'static str,
        java_name: &'static str,
        category: &'static str,
        lonlats: &'static str,
        profile: &'static str,
        in_speed_suite: bool,
    ) -> Self {
        Self {
            name,
            java_name,
            category,
            lonlats,
            profile,
            alt_idx: 0,
            nogo_circle: None,
            nogo_poly: None,
            nogo_polyline: None,
            ti_mode: None,
            direct_leg: None,
            overrides: &[],
            in_speed_suite,
        }
    }
}

fn all_cases() -> Vec<SuiteCase> {
    let mut cases = vec![
        // --- Short urban (2-6 km) ---
        SuiteCase::basic(
            "frankfurt_city_3km",
            "frankfurt_city",
            "short",
            "8.6821,50.1109|8.6512,50.1155",
            "trekking",
            true,
        ),
        SuiteCase::basic(
            "munich_city_3km",
            "munich_city",
            "short",
            "11.5755,48.1372|11.5400,48.1490",
            "trekking",
            true,
        ),
        SuiteCase::basic(
            "zurich_city_3km",
            "zurich_city",
            "short",
            "8.5417,47.3769|8.5170,47.3905",
            "trekking",
            true,
        ),
        SuiteCase::basic(
            "cologne_city_3km",
            "cologne_city",
            "short",
            "6.9570,50.9375|6.9250,50.9350",
            "fastbike",
            true,
        ),
        SuiteCase::basic(
            "basel_city_3km",
            "basel_city",
            "short",
            "7.5886,47.5596|7.6150,47.5480",
            "trekking",
            false,
        ),
        // --- Medium regional & hilly (20-55 km) ---
        SuiteCase::basic(
            "frankfurt_wiesbaden_35km",
            "frankfurt_wiesbaden",
            "medium",
            "8.6821,50.1109|8.2398,50.0782",
            "trekking",
            true,
        ),
        SuiteCase::basic(
            "munich_starnberg_25km",
            "munich_starnberg",
            "medium",
            "11.5755,48.1372|11.3404,47.9972",
            "fastbike",
            true,
        ),
        SuiteCase::basic(
            "zurich_winterthur_25km",
            "zurich_winterthur",
            "medium",
            "8.5417,47.3769|8.7241,47.4988",
            "trekking",
            true,
        ),
        SuiteCase::basic(
            "freiburg_titisee_35km_mtb",
            "freiburg_titisee",
            "medium",
            "7.8421,47.9990|8.1558,47.9022",
            "mtb",
            true,
        ),
        SuiteCase::basic(
            "heidelberg_mannheim_20km",
            "heidelberg_mannheim",
            "medium",
            "8.6724,49.3988|8.4660,49.4875",
            "fastbike",
            false,
        ),
        // --- Long & cross-border / Alpine / motorway (120-380 km) ---
        SuiteCase::basic(
            "frankfurt_cologne_180km",
            "frankfurt_cologne",
            "long",
            "8.6821,50.1109|6.9570,50.9375",
            "fastbike",
            true,
        ),
        SuiteCase::basic(
            "frankfurt_nuremberg_220km_car",
            "frankfurt_nuremberg_xtile",
            "long",
            "8.6821,50.1109|11.0767,49.4521",
            "car-vario",
            true,
        ),
        SuiteCase::basic(
            "munich_innsbruck_alps_140km",
            "munich_innsbruck_alps",
            "long",
            "11.5755,48.1372|11.3928,47.2692",
            "trekking",
            true,
        ),
        SuiteCase::basic(
            "zurich_interlaken_120km",
            "zurich_interlaken",
            "long",
            "8.5417,47.3769|7.8632,46.6863",
            "trekking",
            true,
        ),
        SuiteCase::basic(
            "basel_strasbourg_130km",
            "basel_strasbourg",
            "long",
            "7.5886,47.5596|7.7521,48.5734",
            "fastbike",
            true,
        ),
        SuiteCase::basic(
            "frankfurt_munich_380km_car",
            "",
            "long",
            "8.6821,50.1109|11.5755,48.1372",
            "car-vario",
            true,
        ),
        SuiteCase::basic(
            "stuttgart_zurich_210km",
            "",
            "long",
            "9.1829,48.7758|8.5417,47.3769",
            "fastbike",
            true,
        ),
        // --- Multi-profile matrix ---
        SuiteCase::basic(
            "profile_trekking",
            "profile_trekking",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "trekking",
            false,
        ),
        SuiteCase::basic(
            "profile_fastbike",
            "profile_fastbike",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "fastbike",
            false,
        ),
        SuiteCase::basic(
            "profile_gravel",
            "profile_gravel",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "gravel",
            false,
        ),
        SuiteCase::basic(
            "profile_mtb",
            "profile_mtb",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "mtb",
            false,
        ),
        SuiteCase::basic(
            "profile_car_vario",
            "profile_car_vario",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "car-vario",
            false,
        ),
        SuiteCase::basic(
            "profile_shortest",
            "profile_shortest",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "shortest",
            false,
        ),
        SuiteCase::basic(
            "profile_hiking_mtn",
            "profile_hiking_mtn",
            "profile",
            "7.8421,47.9990|7.9100,47.9750",
            "hiking-mountain",
            false,
        ),
        SuiteCase::basic(
            "profile_velomobil",
            "profile_velomobil",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "vm-forum-velomobil-schnell",
            false,
        ),
        SuiteCase::basic(
            "profile_car_nocost",
            "",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "car-vario-nocost",
            false,
        ),
    ];

    // --- Feature matrix ---
    cases.push(SuiteCase::basic(
        "feat_via_3pts",
        "feat_via_3pts",
        "feature",
        "8.6821,50.1109|8.6700,50.1250|8.6512,50.1155",
        "trekking",
        false,
    ));
    cases.push(SuiteCase::basic(
        "feat_via_5pts",
        "",
        "feature",
        "8.6821,50.1109|8.6700,50.1250|8.6512,50.1155|8.6300,50.1050|8.6100,50.1100",
        "trekking",
        false,
    ));

    for (idx, jn) in [(1u8, "feat_alt_1"), (2u8, "feat_alt_2"), (3u8, "")] {
        let mut c = SuiteCase::basic(
            match idx {
                1 => "feat_alt_1",
                2 => "feat_alt_2",
                _ => "feat_alt_3",
            },
            jn,
            "feature",
            "8.6821,50.1109|8.6100,50.1100",
            "trekking",
            false,
        );
        c.alt_idx = idx;
        cases.push(c);
    }

    let mut nogo_c = SuiteCase::basic(
        "feat_nogo_circle",
        "feat_nogo_circle",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    nogo_c.nogo_circle = Some((8.6680, 50.1135, 350.0, None));
    cases.push(nogo_c);

    let mut nogo_soft = SuiteCase::basic(
        "feat_nogo_soft",
        "",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    nogo_soft.nogo_circle = Some((8.6680, 50.1135, 350.0, Some(50.0)));
    cases.push(nogo_soft);

    static POLY_PTS: &[(f64, f64)] = &[
        (8.664, 50.111),
        (8.672, 50.111),
        (8.672, 50.116),
        (8.664, 50.116),
    ];
    let mut nogo_p = SuiteCase::basic(
        "feat_nogo_polygon",
        "feat_nogo_polygon",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    nogo_p.nogo_poly = Some(POLY_PTS);
    cases.push(nogo_p);

    static LINE_PTS: &[(f64, f64)] = &[(8.668, 50.108), (8.668, 50.118)];
    let mut nogo_l = SuiteCase::basic(
        "feat_nogo_polyline",
        "feat_nogo_polyline",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    nogo_l.nogo_polyline = Some(LINE_PTS);
    cases.push(nogo_l);

    let mut vh = SuiteCase::basic(
        "feat_voice_hints",
        "feat_voice_hints",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    vh.ti_mode = Some(TurnInstructionMode::OsmAndStyle);
    cases.push(vh);

    let mut direct = SuiteCase::basic(
        "feat_direct_leg",
        "feat_direct_leg",
        "feature",
        "8.6821,50.1109|8.6650,50.1140|8.6512,50.1155",
        "trekking",
        false,
    );
    direct.direct_leg = Some(0);
    cases.push(direct);

    static OVR: &[(&str, &str)] = &[("avoid_unsafe", "1"), ("stick_to_cycleroutes", "1")];
    let mut param_ovr = SuiteCase::basic(
        "feat_param_override",
        "feat_param_override",
        "feature",
        "8.6821,50.1109|8.5600,50.1100",
        "trekking",
        false,
    );
    param_ovr.overrides = OVR;
    cases.push(param_ovr);

    cases
}

fn build_request(case: &SuiteCase) -> RoutingRequest {
    let mut wps = Vec::new();
    for (i, part) in case.lonlats.split('|').enumerate() {
        let mut it = part.split(',');
        let lon: f64 = it.next().unwrap().parse().unwrap();
        let lat: f64 = it.next().unwrap().parse().unwrap();
        let mut wp = WaypointInput::from_lon_lat(format!("wp{i}"), lon, lat);
        if case.direct_leg == Some(i) {
            wp.is_direct = true;
        }
        wps.push(wp);
    }
    let mut req = RoutingRequest::new(wps);
    req.format = OutputFormat::GeoJson;
    req.alternative_idx = case.alt_idx;
    req.turn_instruction_mode = case.ti_mode;
    if let Some((lon, lat, rad, w)) = case.nogo_circle {
        req.nogos.push(NogoArea::circle(
            "nogo_c",
            RawCoord::from_lon_lat(lon, lat),
            rad,
            w,
        ));
    }
    if let Some(pts) = case.nogo_poly {
        let coords = pts
            .iter()
            .map(|&(lo, la)| RawCoord::from_lon_lat(lo, la))
            .collect();
        req.nogos
            .push(NogoArea::polygon("nogo_p", coords, true, None));
    }
    if let Some(pts) = case.nogo_polyline {
        let coords = pts
            .iter()
            .map(|&(lo, la)| RawCoord::from_lon_lat(lo, la))
            .collect();
        req.nogos
            .push(NogoArea::polygon("nogo_l", coords, false, None));
    }
    req
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CaseRecord {
    name: String,
    category: String,
    in_speed_suite: bool,
    core_ms: f64,
    java_ms: Option<f64>,
    cold_ms: Option<f64>,
    warm_ms: f64,
    match_ms: f64,
    s1_ms: f64,
    s1_pops: usize,
    s2_ms: f64,
    s2_pops: usize,
    replay_ms: f64,
    ns_per_pop: f64,
    tiles: usize,
    arcs: usize,
    core_cost: i32,
    fast_cost: i32,
    core_dist: i32,
    fast_dist: i32,
    core_asc: i32,
    fast_asc: i32,
    cost_diff_pct: f64,
    flag: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SuiteSummary {
    tag: String,
    speed_routes: usize,
    warm_vs_core_geomean: f64,
    warm_vs_core_min: f64,
    warm_vs_java_geomean: Option<f64>,
    warm_vs_java_min: Option<f64>,
    cold_vs_core_geomean: Option<f64>,
    median_ns_per_pop: f64,
    total_warm_ms: f64,
    parity_diffs: usize,
    rss_mb: f64,
    hwm_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SuiteSnapshot {
    summary: SuiteSummary,
    cases: Vec<CaseRecord>,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let s: f64 = vals.iter().map(|x| x.max(1e-6).ln()).sum();
    (s / vals.len() as f64).exp()
}

fn read_rss_mb() -> (f64, f64) {
    let mut rss = 0.0;
    let mut hwm = 0.0;
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
            {
                rss = kb / 1024.0;
            } else if let Some(rest) = line.strip_prefix("VmHWM:")
                && let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
            {
                hwm = kb / 1024.0;
            }
        }
    }
    (rss, hwm)
}

fn load_java_warm_ms(path: &Path) -> HashMap<String, f64> {
    let mut map = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return map;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return map;
    };
    if let Some(arr) = v.get("warm_latency").and_then(|x| x.as_array()) {
        for item in arr {
            if let (Some(name), Some(ms)) = (
                item.get("case").and_then(|x| x.as_str()),
                item.get("java_median_ms").and_then(|x| x.as_f64()),
            ) {
                map.insert(name.to_owned(), ms);
            }
        }
    }
    map
}

fn main() {
    let args = Args::parse();
    let lookups = Arc::new(
        LookupMetadata::from_file(args.profiles.join("lookups.dat")).expect("load lookups.dat"),
    );

    let java_warm: HashMap<String, f64> = args
        .java_json
        .as_deref()
        .map(load_java_warm_ms)
        .unwrap_or_default();

    let baseline_map: HashMap<String, CaseRecord> = args
        .baseline
        .as_deref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<SuiteSnapshot>(&s).ok())
        .map(|snap| {
            snap.cases
                .into_iter()
                .map(|c| (c.name.clone(), c))
                .collect()
        })
        .unwrap_or_default();

    let core_source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&args.segments));
    let fast_rd5 = FastRd5Store::new(Arc::clone(&core_source), lookups.lookup_version);
    let warm_store = match args.cache_mb {
        Some(mb) => Arc::new(FastTileStore::new(
            fast_rd5,
            mb * 1024 * 1024,
            mb * 1024 * 1024,
        )),
        None => Arc::new(FastTileStore::with_defaults(fast_rd5)),
    };

    let segments_hash = args
        .index_dir
        .as_ref()
        .and_then(|_| brouter_fast::index::scan::fingerprint_segments_dir(&args.segments).ok())
        .map(|(h, _, _)| h);
    let mut index_cache: HashMap<String, Option<Arc<brouter_fast::RoutingIndex>>> = HashMap::new();

    let mut profile_cache: HashMap<String, (Arc<CompiledProfile>, Arc<CompiledFastProfile>, u64)> =
        HashMap::new();

    let cases: Vec<SuiteCase> = all_cases()
        .into_iter()
        .filter(|c| args.full || c.in_speed_suite)
        .filter(|c| {
            args.filter
                .as_deref()
                .is_none_or(|f| c.name.contains(f) || c.category.contains(f))
        })
        .collect();

    println!(
        "{:<29} {:>7} {:>7} {:>7} {:>6} {:>6} | {:>5}/{:<5} {:>6} {:>4}t {:>5}ns | {:>6} {:>6}",
        "Case",
        "Core",
        "Warm",
        "Cold",
        "vsCore",
        "vsJava",
        "s1",
        "s2",
        "Pops",
        "Tile",
        "ns/p",
        "CostΔ",
        "ΔBase"
    );
    println!("{}", "-".repeat(126));

    let mut records = Vec::with_capacity(cases.len());
    let mut warm_vs_core = Vec::new();
    let mut warm_vs_java = Vec::new();
    let mut cold_vs_core = Vec::new();
    let mut ns_per_pops = Vec::new();
    let mut parity_diffs = 0usize;
    let mut total_warm_ms = 0.0;

    for case in &cases {
        let pkey = if case.overrides.is_empty() {
            case.profile.to_owned()
        } else {
            format!("{}:{:?}", case.profile, case.overrides)
        };
        let (prof, fast_prof, pid) = profile_cache.entry(pkey).or_insert_with(|| {
            let ovr: HashMap<String, String> = case
                .overrides
                .iter()
                .map(|&(k, v)| (k.to_owned(), v.to_owned()))
                .collect();
            let p = Arc::new(
                CompiledProfile::from_file(
                    args.profiles.join(format!("{}.brf", case.profile)),
                    Arc::clone(&lookups),
                    &ovr,
                )
                .expect("compile profile"),
            );
            let fp = Arc::new(CompiledFastProfile::compile(Arc::clone(&p)));
            (p, fp, alloc_profile_cache_id())
        });
        let prof = Arc::clone(prof);
        let fast_prof = Arc::clone(fast_prof);
        let pid = *pid;

        let loaded_index: Option<Arc<brouter_fast::RoutingIndex>> =
            if let (Some(idx_dir), Some(seg_hash)) = (&args.index_dir, segments_hash)
                && case.overrides.is_empty()
            {
                index_cache
                    .entry(case.profile.to_owned())
                    .or_insert_with(|| {
                        let p = idx_dir.join(format!("{}.bfidx", case.profile));
                        let idx = brouter_fast::RoutingIndex::load(&p).ok()?;
                        let expected = brouter_fast::IndexFingerprint::new(
                            lookups.lookup_version,
                            seg_hash,
                            brouter_fast::index::metric::fingerprint_profile(&fast_prof),
                        );
                        idx.matches(&expected).then(|| Arc::new(idx))
                    })
                    .clone()
            } else {
                None
            };

        let req = build_request(case);
        let base_rec = baseline_map.get(case.name);

        // 1. Baseline brouter-core
        let (core_ms, core_cost, core_dist, core_asc) = if args.skip_core {
            if let Some(b) = base_rec {
                (b.core_ms, b.core_cost, b.core_dist, b.core_asc)
            } else {
                (0.0, 0, 0, 0)
            }
        } else {
            let core_engine = RoutingEngine::new(Arc::clone(&core_source), Arc::clone(&prof));
            let core_out = core_engine.route(&req).expect("core warmup");
            let mut times = Vec::with_capacity(args.runs);
            for _ in 0..args.runs {
                let t0 = Instant::now();
                let _ = core_engine.route(&req).expect("core timed");
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let ct = core_out.track.as_ref().unwrap();
            (median(times), ct.cost, ct.distance, ct.ascend)
        };

        // 2. brouter-fast COLD (0 cache)
        let cold_ms = if args.skip_cold {
            None
        } else {
            let cold_src: Arc<dyn SegmentSource> =
                Arc::new(FileSegmentSource::new(&args.segments).with_tile_cache_bytes(0));
            let cold_rd5 = FastRd5Store::new(cold_src, lookups.lookup_version);
            let cold_store = Arc::new(FastTileStore::uncached(cold_rd5));
            let mut cold_engine =
                FastRoutingEngine::with_store_and_compiled(cold_store, Arc::clone(&fast_prof), pid)
                    .with_policy(SearchPolicy::Fast);
            if let Some(ref idx) = loaded_index {
                cold_engine = cold_engine.with_index(Arc::clone(idx));
            }
            let t0 = Instant::now();
            let _ = cold_engine.route(&req).expect("fast cold");
            Some(t0.elapsed().as_secs_f64() * 1000.0)
        };

        // 3. brouter-fast WARM (shared store + reusable scratch + telemetry)
        let mut warm_engine = FastRoutingEngine::with_store_and_compiled(
            Arc::clone(&warm_store),
            Arc::clone(&fast_prof),
            pid,
        )
        .with_policy(SearchPolicy::Fast);
        if let Some(ref idx) = loaded_index {
            warm_engine = warm_engine.with_index(Arc::clone(idx));
        }
        let mut scratch = SearchScratch::new();
        let mut eval_scratch = fast_prof.new_scratch();
        let (fast_out, _) = warm_engine
            .route_with_telemetry(&req, &mut scratch, &mut eval_scratch)
            .expect("fast warm warmup");

        let mut warm_times = Vec::with_capacity(args.runs);
        let mut last_tel = brouter_fast::RouteTelemetry::default();
        for _ in 0..args.runs {
            let t0 = Instant::now();
            let (_, tel) = warm_engine
                .route_with_telemetry(&req, &mut scratch, &mut eval_scratch)
                .expect("fast warm timed");
            warm_times.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_tel = tel;
        }
        let warm_ms = median(warm_times);

        let ft = fast_out.track.as_ref().unwrap();
        let java_ms = if !case.java_name.is_empty() {
            java_warm.get(case.java_name).copied()
        } else {
            None
        };

        let cost_diff_pct = if core_cost > 0 {
            ((ft.cost - core_cost) as f64 / core_cost as f64) * 100.0
        } else {
            0.0
        };
        let flag = if core_cost == 0 {
            "N/A"
        } else if ft.cost == core_cost && ft.distance == core_dist {
            "EXACT"
        } else if ft.cost < core_cost {
            "BETTER"
        } else if cost_diff_pct.abs() <= 0.5 {
            "~OK"
        } else {
            parity_diffs += 1;
            "!DIFF"
        };

        let vs_core = if core_ms > 0.0 {
            core_ms / warm_ms
        } else {
            0.0
        };
        let vs_java = java_ms.map(|j| j / warm_ms);
        if case.in_speed_suite {
            total_warm_ms += warm_ms;
            if vs_core > 0.0 {
                warm_vs_core.push(vs_core);
            }
            if let Some(vj) = vs_java {
                warm_vs_java.push(vj);
            }
            if let Some(cm) = cold_ms
                && core_ms > 0.0
            {
                cold_vs_core.push(core_ms / cm);
            }
            if last_tel.total_pops() > 0 {
                ns_per_pops.push(last_tel.ns_per_pop());
            }
        }

        let delta_base = base_rec.map_or_else(
            || "  -   ".to_owned(),
            |b| {
                let pct = (warm_ms - b.warm_ms) / b.warm_ms.max(1e-6) * 100.0;
                format!("{pct:+5.1}%")
            },
        );
        let cold_str = cold_ms.map_or_else(|| "   -   ".to_owned(), |c| format!("{c:7.1}"));
        let vs_java_str = vs_java.map_or_else(|| "  -   ".to_owned(), |v| format!("{v:5.1}x"));
        let vs_core_str = if vs_core > 0.0 {
            format!("{vs_core:5.1}x")
        } else {
            "  -   ".to_owned()
        };

        println!(
            "{:<29} {:>7.1} {:>7.1} {:>7} {:>6} {:>6} | {:>5.1}/{:<5.1} {:>6} {:>4}t {:>5.0}ns | {:>+5.2}% {:>6} {}",
            case.name,
            core_ms,
            warm_ms,
            cold_str,
            vs_core_str,
            vs_java_str,
            last_tel.s1_ms,
            last_tel.s2_ms,
            last_tel.total_pops(),
            last_tel.total_tiles,
            last_tel.ns_per_pop(),
            cost_diff_pct,
            delta_base,
            flag,
        );

        records.push(CaseRecord {
            name: case.name.to_owned(),
            category: case.category.to_owned(),
            in_speed_suite: case.in_speed_suite,
            core_ms,
            java_ms,
            cold_ms,
            warm_ms,
            match_ms: last_tel.match_ms,
            s1_ms: last_tel.s1_ms,
            s1_pops: last_tel.s1_pops,
            s2_ms: last_tel.s2_ms,
            s2_pops: last_tel.s2_pops,
            replay_ms: last_tel.replay_ms,
            ns_per_pop: last_tel.ns_per_pop(),
            tiles: last_tel.total_tiles,
            arcs: last_tel.total_arcs,
            core_cost,
            fast_cost: ft.cost,
            core_dist,
            fast_dist: ft.distance,
            core_asc,
            fast_asc: ft.ascend,
            cost_diff_pct,
            flag: flag.to_owned(),
        });
    }

    let (rss_mb, hwm_mb) = read_rss_mb();
    let summary = SuiteSummary {
        tag: args.tag.clone(),
        speed_routes: warm_vs_core.len(),
        warm_vs_core_geomean: geomean(&warm_vs_core),
        warm_vs_core_min: warm_vs_core.iter().copied().fold(f64::INFINITY, f64::min),
        warm_vs_java_geomean: (!warm_vs_java.is_empty()).then(|| geomean(&warm_vs_java)),
        warm_vs_java_min: (!warm_vs_java.is_empty())
            .then(|| warm_vs_java.iter().copied().fold(f64::INFINITY, f64::min)),
        cold_vs_core_geomean: (!cold_vs_core.is_empty()).then(|| geomean(&cold_vs_core)),
        median_ns_per_pop: median(ns_per_pops),
        total_warm_ms,
        parity_diffs,
        rss_mb,
        hwm_mb,
    };

    println!("{}", "-".repeat(126));
    println!(
        "SUMMARY [{}]: vsCore WARM={:.2}x (min={:.2}x) | vsJava WARM={} | COLD={} | total_warm={:.1}ms | med={:.0}ns/pop | RSS={:.1}/{:.1} MiB | diffs={}",
        summary.tag,
        summary.warm_vs_core_geomean,
        if summary.warm_vs_core_min.is_finite() {
            summary.warm_vs_core_min
        } else {
            0.0
        },
        summary.warm_vs_java_geomean.map_or_else(
            || "-".to_owned(),
            |g| format!(
                "{g:.2}x (min={:.2}x)",
                summary.warm_vs_java_min.unwrap_or(0.0)
            )
        ),
        summary
            .cold_vs_core_geomean
            .map_or_else(|| "-".to_owned(), |g| format!("{g:.2}x")),
        summary.total_warm_ms,
        summary.median_ns_per_pop,
        summary.rss_mb,
        summary.hwm_mb,
        summary.parity_diffs,
    );

    let snapshot = SuiteSnapshot {
        summary: summary.clone(),
        cases: records,
    };
    if let Some(path) = &args.save {
        let json = serde_json::to_string_pretty(&snapshot).expect("serialize snapshot");
        std::fs::write(path, json).expect("write snapshot");
    }
    if let Some(hist) = &args.history {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(hist)
            .expect("open history");
        let line = serde_json::to_string(&summary).expect("serialize history line");
        let _ = writeln!(f, "{line}");
    }
}
