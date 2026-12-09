//! Head-to-head parity & performance benchmark: `brouter-core` vs `brouter-fast`
//! compiled in the exact same release binary against the exact same `.rd5` segments and `.brf` profiles.

use std::collections::HashMap;
use std::path::PathBuf;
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

#[derive(Debug, Parser)]
#[command(
    name = "bench_compare",
    about = "Compare brouter-core vs brouter-fast latency and parity"
)]
struct Args {
    #[arg(long, default_value = "segments-full")]
    segments: PathBuf,
    #[arg(long, default_value = "fixtures/profiles2")]
    profiles: PathBuf,
    /// Number of timed warm runs per case
    #[arg(long, default_value_t = 3)]
    runs: usize,
    /// Include ExactCompat policy alongside Fast policy
    #[arg(long, default_value_t = false)]
    compat: bool,
    /// Filter cases by substring
    #[arg(long)]
    filter: Option<String>,
    /// Run full 30-case parity matrix (including feature & multi-profile cases)
    #[arg(long, default_value_t = false)]
    full_parity: bool,
}

#[derive(Clone)]
struct BenchCase {
    name: &'static str,
    category: &'static str,
    lonlats: &'static str,
    profile: &'static str,
    alt_idx: u8,
    nogo_circle: Option<(f64, f64, f64)>,
    nogo_poly: Option<&'static [(f64, f64)]>,
    nogo_polyline: Option<&'static [(f64, f64)]>,
    ti_mode: Option<TurnInstructionMode>,
    direct_leg: Option<usize>,
    overrides: &'static [(&'static str, &'static str)],
    in_speed_suite: bool,
}

impl BenchCase {
    const fn basic(
        name: &'static str,
        category: &'static str,
        lonlats: &'static str,
        profile: &'static str,
        in_speed_suite: bool,
    ) -> Self {
        Self {
            name,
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

fn all_cases() -> Vec<BenchCase> {
    let mut cases = vec![
        // Short urban (2-6 km)
        BenchCase::basic(
            "frankfurt_city_3km",
            "short",
            "8.6821,50.1109|8.6512,50.1155",
            "trekking",
            true,
        ),
        BenchCase::basic(
            "munich_city_3km",
            "short",
            "11.5755,48.1372|11.5400,48.1490",
            "trekking",
            true,
        ),
        BenchCase::basic(
            "zurich_city_3km",
            "short",
            "8.5417,47.3769|8.5170,47.3905",
            "trekking",
            true,
        ),
        BenchCase::basic(
            "cologne_city_3km",
            "short",
            "6.9570,50.9375|6.9250,50.9350",
            "fastbike",
            true,
        ),
        // Medium regional & hilly (20-55 km)
        BenchCase::basic(
            "frankfurt_wiesbaden_35km",
            "medium",
            "8.6821,50.1109|8.2398,50.0782",
            "trekking",
            true,
        ),
        BenchCase::basic(
            "munich_starnberg_25km",
            "medium",
            "11.5755,48.1372|11.3404,47.9972",
            "fastbike",
            true,
        ),
        BenchCase::basic(
            "zurich_winterthur_25km",
            "medium",
            "8.5417,47.3769|8.7241,47.4988",
            "trekking",
            true,
        ),
        BenchCase::basic(
            "freiburg_titisee_35km_mtb",
            "medium",
            "7.8421,47.9990|8.1558,47.9022",
            "mtb",
            true,
        ),
        // Long & cross-tile (120-230 km)
        BenchCase::basic(
            "frankfurt_cologne_180km",
            "long",
            "8.6821,50.1109|6.9570,50.9375",
            "fastbike",
            true,
        ),
        BenchCase::basic(
            "frankfurt_nuremberg_220km_car",
            "long",
            "8.6821,50.1109|11.0767,49.4521",
            "car-vario",
            true,
        ),
        BenchCase::basic(
            "munich_innsbruck_alps_140km",
            "long",
            "11.5755,48.1372|11.3928,47.2692",
            "trekking",
            true,
        ),
        BenchCase::basic(
            "zurich_interlaken_120km",
            "long",
            "8.5417,47.3769|7.8632,46.6863",
            "trekking",
            true,
        ),
        BenchCase::basic(
            "basel_strasbourg_130km",
            "long",
            "7.5886,47.5596|7.7521,48.5734",
            "fastbike",
            true,
        ),
        // Multi-profile corridor
        BenchCase::basic(
            "profile_gravel",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "gravel",
            false,
        ),
        BenchCase::basic(
            "profile_shortest",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "shortest",
            false,
        ),
        BenchCase::basic(
            "profile_hiking_mtn",
            "profile",
            "7.8421,47.9990|7.9100,47.9750",
            "hiking-mountain",
            false,
        ),
        BenchCase::basic(
            "profile_velomobil",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "vm-forum-velomobil-schnell",
            false,
        ),
        BenchCase::basic(
            "profile_car_nocost",
            "profile",
            "8.6821,50.1109|8.9169,50.1328",
            "car-vario-nocost",
            false,
        ),
    ];

    // Feature parity cases
    cases.push(BenchCase::basic(
        "feat_via_3pts",
        "feature",
        "8.6821,50.1109|8.6700,50.1250|8.6512,50.1155",
        "trekking",
        false,
    ));
    let mut alt1 = BenchCase::basic(
        "feat_alt_1",
        "feature",
        "8.6821,50.1109|8.6100,50.1100",
        "trekking",
        false,
    );
    alt1.alt_idx = 1;
    cases.push(alt1);

    let mut alt2 = BenchCase::basic(
        "feat_alt_2",
        "feature",
        "8.6821,50.1109|8.6100,50.1100",
        "trekking",
        false,
    );
    alt2.alt_idx = 2;
    cases.push(alt2);

    let mut nogo_c = BenchCase::basic(
        "feat_nogo_circle",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    nogo_c.nogo_circle = Some((8.6680, 50.1135, 350.0));
    cases.push(nogo_c);

    static POLY_PTS: &[(f64, f64)] = &[
        (8.664, 50.111),
        (8.672, 50.111),
        (8.672, 50.116),
        (8.664, 50.116),
    ];
    let mut nogo_p = BenchCase::basic(
        "feat_nogo_polygon",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    nogo_p.nogo_poly = Some(POLY_PTS);
    cases.push(nogo_p);

    static LINE_PTS: &[(f64, f64)] = &[(8.668, 50.108), (8.668, 50.118)];
    let mut nogo_l = BenchCase::basic(
        "feat_nogo_polyline",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    nogo_l.nogo_polyline = Some(LINE_PTS);
    cases.push(nogo_l);

    let mut vh = BenchCase::basic(
        "feat_voice_hints",
        "feature",
        "8.6821,50.1109|8.6512,50.1155",
        "trekking",
        false,
    );
    vh.ti_mode = Some(TurnInstructionMode::OsmAndStyle);
    cases.push(vh);

    let mut direct = BenchCase::basic(
        "feat_direct_leg",
        "feature",
        "8.6821,50.1109|8.6650,50.1140|8.6512,50.1155",
        "trekking",
        false,
    );
    direct.direct_leg = Some(0);
    cases.push(direct);

    static OVR: &[(&str, &str)] = &[("avoid_unsafe", "1"), ("stick_to_cycleroutes", "1")];
    let mut param_ovr = BenchCase::basic(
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

fn build_request(case: &BenchCase) -> RoutingRequest {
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
    if let Some((lon, lat, rad)) = case.nogo_circle {
        req.nogos.push(NogoArea::circle(
            "nogo_c",
            RawCoord::from_lon_lat(lon, lat),
            rad,
            None,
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

fn main() {
    let args = Args::parse();
    let lookups = Arc::new(
        LookupMetadata::from_file(args.profiles.join("lookups.dat")).expect("load lookups.dat"),
    );

    let core_source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&args.segments));
    let fast_rd5 = FastRd5Store::new(Arc::clone(&core_source), lookups.lookup_version);
    let warm_store = Arc::new(FastTileStore::with_defaults(fast_rd5));

    let mut profile_cache: HashMap<String, (Arc<CompiledProfile>, Arc<CompiledFastProfile>, u64)> =
        HashMap::new();

    let cases: Vec<BenchCase> = all_cases()
        .into_iter()
        .filter(|c| args.full_parity || c.in_speed_suite)
        .filter(|c| {
            args.filter
                .as_deref()
                .is_none_or(|f| c.name.contains(f) || c.category.contains(f))
        })
        .collect();

    println!(
        "{:<30} {:>9} {:>9} {:>7} {:>9} {:>7} | {:>14} {:>12} {:>7}",
        "Case",
        "Core(ms)",
        "Cold(ms)",
        "Cold x",
        "Warm(ms)",
        "Warm x",
        "Cost (C/F)",
        "Dist (C/F)",
        "Asc C/F"
    );
    println!("{}", "-".repeat(122));

    let mut cold_ratios = Vec::new();
    let mut warm_ratios = Vec::new();
    let mut parity_mismatches = 0usize;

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

        let req = build_request(case);

        // 1. Baseline brouter-core (warm FileSegmentSource micro-tile cache)
        let mut core_times = Vec::with_capacity(args.runs);
        let core_engine = RoutingEngine::new(Arc::clone(&core_source), Arc::clone(&prof));
        let core_out = core_engine.route(&req).expect("core warmup route");
        for _ in 0..args.runs {
            let t0 = Instant::now();
            let _ = core_engine.route(&req).expect("core timed route");
            core_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let core_ms = median(core_times);

        // 2. brouter-fast COLD (uncached store, decodes every touched tile fresh per request!)
        let cold_src: Arc<dyn SegmentSource> =
            Arc::new(FileSegmentSource::new(&args.segments).with_tile_cache_bytes(0));
        let cold_rd5 = FastRd5Store::new(cold_src, lookups.lookup_version);
        let cold_store = Arc::new(FastTileStore::uncached(cold_rd5));
        let cold_engine =
            FastRoutingEngine::with_store_and_compiled(cold_store, Arc::clone(&fast_prof), pid)
                .with_policy(if args.compat {
                    SearchPolicy::ExactCompat
                } else {
                    SearchPolicy::Fast
                });
        let t0 = Instant::now();
        let fast_out = cold_engine.route(&req).expect("fast cold route");
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 3. brouter-fast WARM (shared persistent FastTileStore + reusable SearchScratch!)
        let warm_engine = FastRoutingEngine::with_store_and_compiled(
            Arc::clone(&warm_store),
            Arc::clone(&fast_prof),
            pid,
        )
        .with_policy(if args.compat {
            SearchPolicy::ExactCompat
        } else {
            SearchPolicy::Fast
        });
        let mut scratch = SearchScratch::new();
        let mut eval_scratch = fast_prof.new_scratch();
        let _ = warm_engine
            .route_with_scratch(&req, &mut scratch, &mut eval_scratch)
            .expect("fast warm warmup");
        let mut warm_times = Vec::with_capacity(args.runs);
        for _ in 0..args.runs {
            let t0 = Instant::now();
            let _ = warm_engine
                .route_with_scratch(&req, &mut scratch, &mut eval_scratch)
                .expect("fast warm timed");
            warm_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let warm_ms = median(warm_times);

        let ct = core_out.track.as_ref().unwrap();
        let ft = fast_out.track.as_ref().unwrap();

        let cold_x = core_ms / cold_ms.max(1e-6);
        let warm_x = core_ms / warm_ms.max(1e-6);
        if case.in_speed_suite {
            cold_ratios.push(cold_x);
            warm_ratios.push(warm_x);
        }

        let cost_diff_pct = if ct.cost > 0 {
            ((ft.cost - ct.cost).abs() as f64 / ct.cost as f64) * 100.0
        } else {
            0.0
        };
        let flag = if ct.cost == ft.cost && ct.distance == ft.distance {
            " EXACT"
        } else if ft.cost < ct.cost {
            " BETTER"
        } else if cost_diff_pct <= 0.5 {
            " ~OK"
        } else {
            parity_mismatches += 1;
            " !DIFF"
        };

        println!(
            "{:<30} {:>9.2} {:>9.2} {:>6.2}x {:>9.2} {:>6.2}x | {:>6}/{:<7} {:>5}/{:<6} {:>3}/{:<3}{}",
            case.name,
            core_ms,
            cold_ms,
            cold_x,
            warm_ms,
            warm_x,
            ct.cost,
            ft.cost,
            ct.distance,
            ft.distance,
            ct.ascend,
            ft.ascend,
            flag,
        );
    }

    println!("{}", "-".repeat(122));
    if !cold_ratios.is_empty() {
        let cold_geo = cold_ratios.iter().map(|x| x.ln()).sum::<f64>() / cold_ratios.len() as f64;
        let warm_geo = warm_ratios.iter().map(|x| x.ln()).sum::<f64>() / warm_ratios.len() as f64;
        let cold_min = cold_ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let warm_min = warm_ratios.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "Speed suite summary ({} routes): COLD geomean={:.2}x (min={:.2}x) | WARM geomean={:.2}x (min={:.2}x) | parity_diffs={}",
            cold_ratios.len(),
            cold_geo.exp(),
            cold_min,
            warm_geo.exp(),
            warm_min,
            parity_mismatches,
        );
    }
}
