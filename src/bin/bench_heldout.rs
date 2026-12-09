//! Industrial-grade held-out differential verification, 1,500+ route corpus builder/evaluator,
//! and 10,000-route concurrent soak & invariant harness for `brouter-fast`.
//!
//! Workflow:
//! 1. Build a reusable ground-truth corpus once (parallelized across CPU cores):
//!    `bench_heldout --build-corpus /tmp/corpus_1500.json --workers 6`
//! 2. Evaluate `brouter-fast` (Default, `--index-dir` MLD, or `--exact-compat`) against the entire
//!    1,500-route corpus in ~15-60 seconds, with per-bucket, per-profile, per-feature, and
//!    parity-histogram analytics plus `--baseline` diffing:
//!    `bench_heldout --corpus /tmp/corpus_1500.json --threads 1 --save /tmp/eval_default.json`
//! 3. Run a 10,000-route concurrent stress, invariant, determinism, and RSS-ceiling soak test:
//!    `bench_heldout --soak 10000 --threads 6 --raw-cache-mb 64 --overlay-cache-mb 128`

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use brouter_core::{
    NogoArea, OutputFormat, RoutingEngine, RoutingRequest, TurnInstructionMode, WaypointInput,
};
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::index::discover_segments;
use brouter_fast::rd5::SubTileRead;
use brouter_fast::tile::raw::decode_raw_tile;
use brouter_fast::{
    CompiledFastProfile, FastRd5Store, FastRoutingEngine, FastTileStore, IndexFingerprint,
    RoutingIndex, SearchPolicy, SearchScratch, alloc_profile_cache_id,
};
use brouter_mapaccess::{FileSegmentSource, SegmentSource};
use brouter_util::RawCoord;
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Debug, Parser)]
#[command(
    name = "bench_heldout",
    about = "1,500+ route held-out differential corpus builder/evaluator and 10,000-route soak harness"
)]
struct Args {
    #[arg(long, default_value = "segments-full")]
    segments: PathBuf,
    #[arg(long, default_value = "fixtures/profiles2")]
    profiles: PathBuf,
    /// Optional directory containing prebuilt `<profile>.bfidx` acceleration indexes
    #[arg(long)]
    index_dir: Option<PathBuf>,
    /// Deterministic PRNG seed for reproducible held-out sampling
    #[arg(long, default_value_t = 2026_1209)]
    seed: u64,
    /// Build and save a reusable `brouter-core` ground-truth corpus JSON at this path
    #[arg(long)]
    build_corpus: Option<PathBuf>,
    /// Evaluate `brouter-fast` against a previously built ground-truth corpus JSON
    #[arg(long)]
    corpus: Option<PathBuf>,
    /// Target route counts per bucket when building a corpus (default: 450/450/400/200 = 1,500)
    #[arg(long, default_value_t = 450)]
    short: usize,
    #[arg(long, default_value_t = 450)]
    regional: usize,
    #[arg(long, default_value_t = 400)]
    long_routes: usize,
    #[arg(long, default_value_t = 200)]
    ultra: usize,
    /// Comma-separated list of profile names to sample/evaluate
    #[arg(
        long,
        default_value = "trekking,fastbike,mtb,gravel,car-vario,car-vario-nocost,hiking-mountain,vm-forum-velomobil-schnell"
    )]
    profiles_list: String,
    /// Optional filter on profile name(s) when evaluating an existing `--corpus` (comma-separated)
    #[arg(long)]
    filter_profiles: Option<String>,
    /// Inject randomized nogos, multi-via legs, alternatives, and voice hints (~25% of cases)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    include_features: bool,
    /// Number of worker threads (used for `--build-corpus`, `--corpus` fast sweeps, and `--soak`)
    #[arg(long, default_value_t = 1)]
    threads: usize,
    /// Number of timed warm runs per route when evaluating (`--corpus`)
    #[arg(long, default_value_t = 1)]
    runs: usize,
    /// Evaluate using `SearchPolicy::ExactCompat` instead of `SearchPolicy::Fast`
    #[arg(long, default_value_t = false)]
    exact_compat: bool,
    /// Optional previous `bench_heldout` evaluation report JSON to diff against
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Save full evaluation report JSON to this path
    #[arg(long)]
    save: Option<PathBuf>,
    /// Label for this evaluation run
    #[arg(long, default_value = "heldout")]
    tag: String,
    /// Raw tile cache budget in MiB
    #[arg(long, default_value_t = 96)]
    raw_cache_mb: usize,
    /// Overlay cache budget in MiB
    #[arg(long, default_value_t = 256)]
    overlay_cache_mb: usize,
    /// Parity cost-diff threshold (%) above which a route is flagged `!DIFF`
    #[arg(long, default_value_t = 0.50)]
    max_diff_pct: f64,
    /// Exit non-zero if any route fails or exceeds `--max-diff-pct`
    #[arg(long, default_value_t = false)]
    fail_on_diff: bool,
    /// If > 0, run a concurrent memory-ceiling soak & invariant test of N requests
    #[arg(long, default_value_t = 0)]
    soak: usize,
    /// Verbose per-route output during `--corpus` evaluation (prints every route instead of only `!DIFF`/progress)
    #[arg(long, default_value_t = false)]
    verbose: bool,
}

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn gen_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
enum Bucket {
    Short,
    Regional,
    Long,
    Ultra,
}

impl Bucket {
    const ALL: [Bucket; 4] = [Bucket::Short, Bucket::Regional, Bucket::Long, Bucket::Ultra];

    fn name(self) -> &'static str {
        match self {
            Bucket::Short => "short(2-10km)",
            Bucket::Regional => "regional(10-40km)",
            Bucket::Long => "long(40-150km)",
            Bucket::Ultra => "ultra(150-360km)",
        }
    }

    fn code(self) -> &'static str {
        match self {
            Bucket::Short => "s",
            Bucket::Regional => "r",
            Bucket::Long => "l",
            Bucket::Ultra => "u",
        }
    }

    fn range_m(self) -> (f64, f64) {
        match self {
            Bucket::Short => (2_000.0, 10_000.0),
            Bucket::Regional => (10_000.0, 40_000.0),
            Bucket::Long => (40_000.0, 150_000.0),
            Bucket::Ultra => (150_000.0, 360_000.0),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum FeatureKind {
    None,
    HardNogo {
        lon: f64,
        lat: f64,
        radius_m: f64,
    },
    SoftNogo {
        lon: f64,
        lat: f64,
        radius_m: f64,
        weight: f64,
    },
    PolyNogo {
        pts: Vec<(f64, f64)>,
    },
    Via3 {
        via_lon: f64,
        via_lat: f64,
    },
    Alt1,
    VoiceHints,
}

impl FeatureKind {
    fn tag(&self) -> &'static str {
        match self {
            FeatureKind::None => "plain",
            FeatureKind::HardNogo { .. } => "hard_nogo",
            FeatureKind::SoftNogo { .. } => "soft_nogo",
            FeatureKind::PolyNogo { .. } => "poly_nogo",
            FeatureKind::Via3 { .. } => "via3",
            FeatureKind::Alt1 => "alt1",
            FeatureKind::VoiceHints => "voice",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HeldoutCaseSpec {
    id: String,
    bucket: Bucket,
    profile: String,
    from_lon: f64,
    from_lat: f64,
    to_lon: f64,
    to_lat: f64,
    airdist_km: f64,
    feature: FeatureKind,
}

impl HeldoutCaseSpec {
    fn build_request(&self) -> RoutingRequest {
        let mut wps = vec![WaypointInput::from_lon_lat(
            "from",
            self.from_lon,
            self.from_lat,
        )];
        if let FeatureKind::Via3 { via_lon, via_lat } = self.feature {
            wps.push(WaypointInput::from_lon_lat("via", via_lon, via_lat));
        }
        wps.push(WaypointInput::from_lon_lat("to", self.to_lon, self.to_lat));
        let mut req = RoutingRequest::new(wps);
        req.format = OutputFormat::GeoJson;
        req.timeout_ms = Some(25_000);
        match &self.feature {
            FeatureKind::HardNogo { lon, lat, radius_m } => {
                req.nogos.push(NogoArea::circle(
                    "nogo_hard",
                    RawCoord::from_lon_lat(*lon, *lat),
                    *radius_m,
                    None,
                ));
            }
            FeatureKind::SoftNogo {
                lon,
                lat,
                radius_m,
                weight,
            } => {
                req.nogos.push(NogoArea::circle(
                    "nogo_soft",
                    RawCoord::from_lon_lat(*lon, *lat),
                    *radius_m,
                    Some(*weight),
                ));
            }
            FeatureKind::PolyNogo { pts } => {
                let coords = pts
                    .iter()
                    .map(|&(lo, la)| RawCoord::from_lon_lat(lo, la))
                    .collect();
                req.nogos
                    .push(NogoArea::polygon("nogo_poly", coords, true, None));
            }
            FeatureKind::Alt1 => {
                req.alternative_idx = 1;
            }
            FeatureKind::VoiceHints => {
                req.turn_instruction_mode = Some(TurnInstructionMode::OsmAndStyle);
            }
            FeatureKind::None | FeatureKind::Via3 { .. } => {}
        }
        req
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CorpusEntry {
    spec: HeldoutCaseSpec,
    core_ms: f64,
    core_cost: i32,
    core_dist: i32,
    core_asc: i32,
    /// Subsampled track coordinates `(ilon, ilat)` (up to ~128 points) for fast median geo distance.
    core_pts: Vec<(i32, i32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CorpusFile {
    seed: u64,
    segments_hash: u64,
    entries: Vec<CorpusEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HeldoutRecord {
    spec: HeldoutCaseSpec,
    core_ms: f64,
    fast_ms: f64,
    speedup: f64,
    match_ms: f64,
    s1_ms: f64,
    s1_pops: usize,
    s2_ms: f64,
    s2_pops: usize,
    replay_ms: f64,
    tiles: usize,
    core_cost: i32,
    fast_cost: i32,
    core_dist: i32,
    fast_dist: i32,
    core_asc: i32,
    fast_asc: i32,
    cost_diff_pct: f64,
    med_geo_m: f64,
    flag: String,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HeldoutReport {
    tag: String,
    seed: u64,
    total_cases: usize,
    warm_geomean: f64,
    p50_ms: f64,
    p95_ms: f64,
    total_fast_ms: f64,
    total_core_ms: f64,
    exact_count: usize,
    better_count: usize,
    ok_count: usize,
    diff_count: usize,
    fail_count: usize,
    worst_cost_diff_pct: f64,
    rss_mb: f64,
    hwm_mb: f64,
    cases: Vec<HeldoutRecord>,
}

struct ProfileBundle {
    compiled: Arc<CompiledProfile>,
    fast: Arc<CompiledFastProfile>,
    pid: u64,
    index: Option<Arc<RoutingIndex>>,
}

type ProfileMap = HashMap<String, ProfileBundle>;
type FastProfileMap = HashMap<String, (Arc<CompiledFastProfile>, u64, Option<Arc<RoutingIndex>>)>;

fn read_proc_mem_mb() -> (f64, f64) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (0.0, 0.0);
    };
    let mut rss_kb = 0.0;
    let mut hwm_kb = 0.0;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
        }
    }
    (rss_kb / 1024.0, hwm_kb / 1024.0)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn geomean(xs: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for &x in xs {
        if x > 0.0 && x.is_finite() {
            sum += x.ln();
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (sum / n as f64).exp() }
}

fn subsample_coords(pts: &[RawCoord], max_pts: usize) -> Vec<(i32, i32)> {
    if pts.is_empty() {
        return Vec::new();
    }
    let step = (pts.len() / max_pts).max(1);
    let mut out: Vec<(i32, i32)> = pts.iter().step_by(step).map(|p| (p.ilon, p.ilat)).collect();
    if let Some(last) = pts.last()
        && out.last() != Some(&(last.ilon, last.ilat))
    {
        out.push((last.ilon, last.ilat));
    }
    out
}

fn median_track_geo_m(a: &[RawCoord], b: &[(i32, i32)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let step_a = (a.len() / 160).max(1);
    let mut dists = Vec::with_capacity(a.len() / step_a + 1);
    for pa in a.iter().step_by(step_a) {
        let mut best = f64::INFINITY;
        for &(ilon, ilat) in b {
            let d = pa.distance_to(RawCoord::new(ilon, ilat));
            if d < best {
                best = d;
                if best == 0.0 {
                    break;
                }
            }
        }
        dists.push(best);
    }
    dists.sort_by(|x, y| x.total_cmp(y));
    percentile(&dists, 0.5)
}

/// Spatial tile sampler that picks real interior road nodes directly from any populated tile
/// on demand, enabling exact ring sampling across `[2 km, 360 km]` in O(1) time.
struct TileRoadSampler {
    tile_map: HashMap<(i32, i32), (brouter_fast::index::TileJob, i32)>,
    tile_keys: Vec<(i32, i32)>,
    cached_nodes: HashMap<(i32, i32), Vec<RawCoord>>,
}

impl TileRoadSampler {
    fn new(segments_dir: &Path, rd5: &FastRd5Store) -> (Self, u64) {
        let inv = discover_segments(segments_dir, rd5).expect("discover segments");
        let mut tile_map = HashMap::with_capacity(inv.tiles.len());
        let mut tile_keys = Vec::with_capacity(inv.tiles.len());
        for job in inv.tiles {
            let sub = job.key.sub_idx as i32;
            let tx = job.key.lon_degree * job.divisor + (sub % job.divisor);
            let ty = job.key.lat_degree * job.divisor + (sub / job.divisor);
            // Keep a ~0.2° margin inside the 4-tile Central Europe bbox so routes don't clip borders.
            let lon = (tx as f64 + 0.5) / job.divisor as f64 - 180.0;
            let lat = (ty as f64 + 0.5) / job.divisor as f64 - 90.0;
            if (5.2..=14.8).contains(&lon) && (45.2..=54.8).contains(&lat) {
                tile_map.insert((tx, ty), (job, job.divisor));
                tile_keys.push((tx, ty));
            }
        }
        assert!(
            !tile_keys.is_empty(),
            "no interior tiles found in {}",
            segments_dir.display()
        );
        (
            Self {
                tile_map,
                tile_keys,
                cached_nodes: HashMap::new(),
            },
            inv.segments_hash,
        )
    }

    fn sample_node_in_tile(
        &mut self,
        tile: (i32, i32),
        rd5: &FastRd5Store,
        io_buf: &mut Vec<u8>,
        rng: &mut SplitMix64,
    ) -> Option<RawCoord> {
        if let Some(nodes) = self.cached_nodes.get(&tile) {
            return (!nodes.is_empty()).then(|| nodes[rng.gen_range(nodes.len())]);
        }
        let &(job, divisor) = self.tile_map.get(&tile)?;
        let Ok(SubTileRead::Data {
            len,
            elevation_type,
            divisor: d2,
        }) = rd5.read_sub_tile(
            job.key.lon_degree,
            job.key.lat_degree,
            job.key.sub_idx as usize,
            io_buf,
        )
        else {
            self.cached_nodes.insert(tile, Vec::new());
            return None;
        };
        let Ok(raw) = decode_raw_tile(&io_buf[..len], job.key, tile.0, tile.1, d2, elevation_type)
        else {
            self.cached_nodes.insert(tile, Vec::new());
            return None;
        };
        let _ = divisor;
        if raw.nodes.len() < 16 || raw.links.is_empty() {
            self.cached_nodes.insert(tile, Vec::new());
            return None;
        }
        // Sample up to 32 distinct routable nodes from this tile.
        let mut pts = Vec::with_capacity(32);
        let step = (raw.links.len() / 32).max(1);
        for link in raw.links.iter().step_by(step).take(32) {
            pts.push(raw.nodes[link.n1 as usize].coord);
        }
        let chosen = pts[rng.gen_range(pts.len())];
        self.cached_nodes.insert(tile, pts);
        Some(chosen)
    }

    /// Samples a random road node pair `(a, b)` whose air distance falls strictly in `[lo_m, hi_m]`.
    fn sample_pair(
        &mut self,
        lo_m: f64,
        hi_m: f64,
        rd5: &FastRd5Store,
        io_buf: &mut Vec<u8>,
        rng: &mut SplitMix64,
    ) -> Option<(RawCoord, RawCoord, f64)> {
        for _ in 0..48 {
            let t1 = self.tile_keys[rng.gen_range(self.tile_keys.len())];
            let Some(a) = self.sample_node_in_tile(t1, rd5, io_buf, rng) else {
                continue;
            };
            // Pick a target angle and distance uniformly in [lo_m, hi_m], then map to tile t2.
            let target_m = lo_m + rng.gen_f64() * (hi_m - lo_m);
            let angle = rng.gen_f64() * std::f64::consts::TAU;
            let lat_rad = a.lat_deg().to_radians();
            let dlat_deg = (target_m * angle.sin()) / 111_111.0;
            let dlon_deg = (target_m * angle.cos()) / (111_111.0 * lat_rad.cos().max(0.2));
            let b_lon = a.lon_deg() + dlon_deg;
            let b_lat = a.lat_deg() + dlat_deg;
            let tx2 = ((b_lon + 180.0) * 32.0).floor() as i32;
            let ty2 = ((b_lat + 90.0) * 32.0).floor() as i32;
            let Some(b) = self.sample_node_in_tile((tx2, ty2), rd5, io_buf, rng) else {
                continue;
            };
            let dist_m = a.distance_to(b);
            if dist_m >= lo_m && dist_m <= hi_m {
                return Some((a, b, dist_m));
            }
        }
        None
    }

    fn sample_near(
        &mut self,
        center: RawCoord,
        rd5: &FastRd5Store,
        io_buf: &mut Vec<u8>,
        rng: &mut SplitMix64,
    ) -> Option<RawCoord> {
        let tx = ((center.lon_deg() + 180.0) * 32.0).floor() as i32;
        let ty = ((center.lat_deg() + 90.0) * 32.0).floor() as i32;
        for dx in [0, -1, 1] {
            for dy in [0, -1, 1] {
                if let Some(p) = self.sample_node_in_tile((tx + dx, ty + dy), rd5, io_buf, rng) {
                    return Some(p);
                }
            }
        }
        None
    }
}

fn load_profiles(
    profiles_dir: &Path,
    lookups: &Arc<LookupMetadata>,
    names: &[String],
    index_dir: Option<&Path>,
    segments_hash: Option<u64>,
) -> ProfileMap {
    let mut map = HashMap::new();
    for name in names {
        let path = profiles_dir.join(format!("{name}.brf"));
        let compiled = Arc::new(
            CompiledProfile::from_file(&path, Arc::clone(lookups), &HashMap::new())
                .unwrap_or_else(|e| panic!("compile profile {name}: {e}")),
        );
        let fast = Arc::new(CompiledFastProfile::compile(Arc::clone(&compiled)));
        let pid = alloc_profile_cache_id();
        let idx = if let (Some(dir), Some(seg_hash)) = (index_dir, segments_hash) {
            let idx_path = dir.join(format!("{name}.bfidx"));
            if idx_path.exists() {
                let expected = IndexFingerprint::new(
                    lookups.lookup_version,
                    seg_hash,
                    brouter_fast::index::metric::fingerprint_profile(&fast),
                );
                match RoutingIndex::load(&idx_path) {
                    Ok(loaded) if loaded.matches(&expected) => Some(Arc::new(loaded)),
                    Ok(_) => {
                        eprintln!(
                            "[warn] ignoring mismatched index {} for {name}",
                            idx_path.display()
                        );
                        None
                    }
                    Err(e) => {
                        eprintln!("[warn] failed loading {}: {e}", idx_path.display());
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        map.insert(
            name.clone(),
            ProfileBundle {
                compiled,
                fast,
                pid,
                index: idx,
            },
        );
    }
    map
}

fn generate_candidate_specs(
    args: &Args,
    profile_names: &[String],
    sampler: &mut TileRoadSampler,
    rd5: &FastRd5Store,
    rng: &mut SplitMix64,
) -> Vec<HeldoutCaseSpec> {
    let bucket_targets = [
        (Bucket::Short, args.short),
        (Bucket::Regional, args.regional),
        (Bucket::Long, args.long_routes),
        (Bucket::Ultra, args.ultra),
    ];
    let mut io_buf = Vec::with_capacity(256 * 1024);
    let mut specs = Vec::new();
    let non_hike: Vec<&String> = profile_names
        .iter()
        .filter(|p| p.as_str() != "hiking-mountain")
        .collect();
    // Oversample by 25% so even if a few random points land on disconnected islands, we hit target counts.
    for (bucket, target) in bucket_targets {
        let (lo, hi) = bucket.range_m();
        let want = (target * 5) / 4 + 10;
        for idx in 0..want {
            let Some((a, b, dist_m)) = sampler.sample_pair(lo, hi, rd5, &mut io_buf, rng) else {
                continue;
            };
            let mut prof = profile_names[idx % profile_names.len()].clone();
            if matches!(bucket, Bucket::Long | Bucket::Ultra)
                && prof == "hiking-mountain"
                && !non_hike.is_empty()
            {
                prof = non_hike[rng.gen_range(non_hike.len())].clone();
            }
            // Keep ultra-long routes focused on profiles that finish quickly in brouter-core
            // (mtb/gravel 350km in single-thread brouter-core can take >25s; still include them in long 40-150km!).
            let feature = if args.include_features && idx % 4 == 3 {
                let mid_lon = 0.5 * (a.lon_deg() + b.lon_deg());
                let mid_lat = 0.5 * (a.lat_deg() + b.lat_deg());
                match (idx / 4) % 6 {
                    0 => FeatureKind::HardNogo {
                        lon: mid_lon,
                        lat: mid_lat,
                        radius_m: (dist_m * 0.04).clamp(250.0, 2_500.0),
                    },
                    1 => FeatureKind::SoftNogo {
                        lon: mid_lon,
                        lat: mid_lat,
                        radius_m: (dist_m * 0.05).clamp(300.0, 3_000.0),
                        weight: 5_000.0,
                    },
                    2 if matches!(bucket, Bucket::Short | Bucket::Regional) => {
                        let d = (dist_m * 0.025 / 111_111.0).clamp(0.002, 0.015);
                        FeatureKind::PolyNogo {
                            pts: vec![
                                (mid_lon - d, mid_lat - d),
                                (mid_lon + d, mid_lat - d),
                                (mid_lon + d, mid_lat + d),
                                (mid_lon - d, mid_lat + d),
                            ],
                        }
                    }
                    3 if matches!(bucket, Bucket::Short | Bucket::Regional) => {
                        let via = sampler
                            .sample_near(
                                RawCoord::from_lon_lat(mid_lon, mid_lat),
                                rd5,
                                &mut io_buf,
                                rng,
                            )
                            .unwrap_or_else(|| RawCoord::from_lon_lat(mid_lon, mid_lat));
                        FeatureKind::Via3 {
                            via_lon: via.lon_deg(),
                            via_lat: via.lat_deg(),
                        }
                    }
                    4 if matches!(bucket, Bucket::Short | Bucket::Regional) => FeatureKind::Alt1,
                    _ => FeatureKind::VoiceHints,
                }
            } else {
                FeatureKind::None
            };
            specs.push(HeldoutCaseSpec {
                id: format!(
                    "{}_{:04}_{}_{}",
                    bucket.code(),
                    idx + 1,
                    prof,
                    feature.tag()
                ),
                bucket,
                profile: prof,
                from_lon: a.lon_deg(),
                from_lat: a.lat_deg(),
                to_lon: b.lon_deg(),
                to_lat: b.lat_deg(),
                airdist_km: dist_m / 1000.0,
                feature,
            });
        }
    }
    specs
}

fn build_ground_truth_corpus(
    args: &Args,
    out_path: &Path,
    profile_names: &[String],
    profiles: &ProfileMap,
    core_source: Arc<dyn SegmentSource>,
    rd5: &FastRd5Store,
) {
    let mut rng = SplitMix64::new(args.seed);
    let (mut sampler, segments_hash) = TileRoadSampler::new(&args.segments, rd5);
    let candidates = generate_candidate_specs(args, profile_names, &mut sampler, rd5, &mut rng);
    let targets = HashMap::from([
        (Bucket::Short, args.short),
        (Bucket::Regional, args.regional),
        (Bucket::Long, args.long_routes),
        (Bucket::Ultra, args.ultra),
    ]);
    let workers = args.threads.max(1);
    println!(
        "=== Building Ground-Truth Corpus ({} short / {} regional / {} long / {} ultra = {} target) using {} workers ===",
        args.short,
        args.regional,
        args.long_routes,
        args.ultra,
        args.short + args.regional + args.long_routes + args.ultra,
        workers
    );

    let compiled_map: Arc<HashMap<String, Arc<CompiledProfile>>> = Arc::new(
        profiles
            .iter()
            .map(|(k, b)| (k.clone(), Arc::clone(&b.compiled)))
            .collect(),
    );
    let candidates = Arc::new(candidates);
    let cursor = Arc::new(AtomicUsize::new(0));
    let done_counts: Arc<[AtomicUsize; 4]> = Arc::new([
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ]);
    let targets_arr = [args.short, args.regional, args.long_routes, args.ultra];
    let skipped = Arc::new(AtomicUsize::new(0));
    let total_target = targets_arr.iter().sum::<usize>();
    let t0 = Instant::now();

    let mut handles = Vec::new();
    for _ in 0..workers {
        let candidates = Arc::clone(&candidates);
        let cursor = Arc::clone(&cursor);
        let done_counts = Arc::clone(&done_counts);
        let skipped = Arc::clone(&skipped);
        let compiled_map = Arc::clone(&compiled_map);
        let core_source = Arc::clone(&core_source);
        handles.push(std::thread::spawn(move || {
            let mut engines: HashMap<String, RoutingEngine> = HashMap::new();
            let mut local_entries = Vec::new();
            loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= candidates.len() {
                    break;
                }
                let spec = &candidates[idx];
                let bi = match spec.bucket {
                    Bucket::Short => 0,
                    Bucket::Regional => 1,
                    Bucket::Long => 2,
                    Bucket::Ultra => 3,
                };
                if done_counts[bi].load(Ordering::Relaxed) >= targets_arr[bi] {
                    continue;
                }
                let Some(compiled) = compiled_map.get(&spec.profile) else {
                    continue;
                };
                let eng = engines.entry(spec.profile.clone()).or_insert_with(|| {
                    RoutingEngine::new(Arc::clone(&core_source), Arc::clone(compiled))
                });
                let req = spec.build_request();
                let ts = Instant::now();
                match eng.route(&req) {
                    Ok(out) => {
                        let Some(track) = out.track.as_ref() else {
                            skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        let prev = done_counts[bi].fetch_add(1, Ordering::Relaxed);
                        if prev >= targets_arr[bi] {
                            done_counts[bi].fetch_sub(1, Ordering::Relaxed);
                            continue;
                        }
                        let ms = ts.elapsed().as_secs_f64() * 1000.0;
                        let pts: Vec<RawCoord> = track.nodes.iter().map(|n| n.coord).collect();
                        local_entries.push((
                            idx,
                            CorpusEntry {
                                spec: spec.clone(),
                                core_ms: ms,
                                core_cost: track.cost,
                                core_dist: track.distance,
                                core_asc: track.ascend,
                                core_pts: subsample_coords(&pts, 128),
                            },
                        ));
                        let total_now: usize = done_counts
                            .iter()
                            .map(|c| c.load(Ordering::Relaxed))
                            .sum();
                        if total_now.is_multiple_of(50) || total_now == total_target {
                            eprintln!(
                                "[corpus] {total_now}/{total_target} valid ({:.1}s elapsed, {} skipped) [s={} r={} l={} u={}]",
                                t0.elapsed().as_secs_f64(),
                                skipped.load(Ordering::Relaxed),
                                done_counts[0].load(Ordering::Relaxed),
                                done_counts[1].load(Ordering::Relaxed),
                                done_counts[2].load(Ordering::Relaxed),
                                done_counts[3].load(Ordering::Relaxed),
                            );
                        }
                    }
                    Err(_) => {
                        skipped.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            local_entries
        }));
    }

    let mut all: Vec<(usize, CorpusEntry)> = Vec::with_capacity(total_target);
    for h in handles {
        all.extend(h.join().expect("corpus builder thread panicked"));
    }
    all.sort_by_key(|(idx, _)| *idx);
    let mut by_bucket_cnt = HashMap::new();
    let mut entries = Vec::with_capacity(all.len());
    for (_, e) in all {
        let c = by_bucket_cnt.entry(e.spec.bucket).or_insert(0usize);
        if *c < targets[&e.spec.bucket] {
            *c += 1;
            entries.push(e);
        }
    }

    let corpus = CorpusFile {
        seed: args.seed,
        segments_hash,
        entries,
    };
    let json = serde_json::to_string(&corpus).expect("serialize corpus");
    std::fs::write(out_path, json).expect("write corpus JSON");
    println!(
        "Built and saved {} ground-truth routes to {} in {:.1}s ({} skipped)",
        corpus.entries.len(),
        out_path.display(),
        t0.elapsed().as_secs_f64(),
        skipped.load(Ordering::Relaxed)
    );
}

struct SoakJob {
    profile: String,
    req: RoutingRequest,
    hard_nogo: Option<(RawCoord, f64)>,
}

fn run_soak(
    args: &Args,
    store: Arc<FastTileStore>,
    profiles: &ProfileMap,
    profile_names: &[String],
    rd5: &FastRd5Store,
) {
    println!(
        "=== Concurrent Soak & Invariant Stress: {} routes, {} threads, raw={} MiB, overlay={} MiB ===",
        args.soak, args.threads, args.raw_cache_mb, args.overlay_cache_mb
    );
    let mut rng = SplitMix64::new(args.seed ^ 0x5041_4B00);
    let (mut sampler, _) = TileRoadSampler::new(&args.segments, rd5);
    let mut io_buf = Vec::with_capacity(256 * 1024);
    let mut jobs: Vec<SoakJob> = Vec::with_capacity(args.soak);
    while jobs.len() < args.soak {
        let bucket = match rng.gen_range(20) {
            0..=9 => Bucket::Short,
            10..=15 => Bucket::Regional,
            16..=18 => Bucket::Long,
            _ => Bucket::Ultra,
        };
        let (lo, hi) = bucket.range_m();
        let Some((a, b, dist_m)) = sampler.sample_pair(lo, hi, rd5, &mut io_buf, &mut rng) else {
            continue;
        };
        let prof = profile_names[rng.gen_range(profile_names.len())].clone();
        let mut req = RoutingRequest::new(vec![
            WaypointInput::from_lon_lat("from", a.lon_deg(), a.lat_deg()),
            WaypointInput::from_lon_lat("to", b.lon_deg(), b.lat_deg()),
        ]);
        req.format = OutputFormat::GeoJson;
        req.timeout_ms = Some(15_000);
        let mut hard_nogo = None;
        if jobs.len().is_multiple_of(8) {
            let mid = RawCoord::from_lon_lat(
                0.5 * (a.lon_deg() + b.lon_deg()),
                0.5 * (a.lat_deg() + b.lat_deg()),
            );
            let rad = (dist_m * 0.04).clamp(250.0, 1_500.0);
            req.nogos
                .push(NogoArea::circle("soak_nogo", mid, rad, None));
            hard_nogo = Some((mid, rad));
        }
        jobs.push(SoakJob {
            profile: prof,
            req,
            hard_nogo,
        });
    }

    let jobs = Arc::new(jobs);
    let cursor = Arc::new(AtomicUsize::new(0));
    let ok_count = Arc::new(AtomicUsize::new(0));
    let err_count = Arc::new(AtomicUsize::new(0));
    let invariant_violations = Arc::new(AtomicUsize::new(0));
    let rss_samples: Arc<parking_lot::Mutex<Vec<(usize, f64, f64)>>> =
        Arc::new(parking_lot::Mutex::new(Vec::new()));
    let prof_map: Arc<FastProfileMap> = Arc::new(
        profiles
            .iter()
            .map(|(k, b)| (k.clone(), (Arc::clone(&b.fast), b.pid, b.index.clone())))
            .collect(),
    );

    let t0 = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..args.threads.max(1) {
        let jobs = Arc::clone(&jobs);
        let cursor = Arc::clone(&cursor);
        let ok_count = Arc::clone(&ok_count);
        let err_count = Arc::clone(&err_count);
        let invariant_violations = Arc::clone(&invariant_violations);
        let rss_samples = Arc::clone(&rss_samples);
        let store = Arc::clone(&store);
        let prof_map = Arc::clone(&prof_map);
        handles.push(std::thread::spawn(move || {
            let mut scratch = SearchScratch::new();
            let mut eval_scratches: HashMap<String, brouter_fast::EvalScratch> = HashMap::new();
            let mut latencies = Vec::new();
            loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let SoakJob {
                    profile: ref prof_name,
                    ref req,
                    hard_nogo,
                } = jobs[idx];
                let (ref fast_prof, pid, ref ridx) = prof_map[prof_name];
                let es = eval_scratches
                    .entry(prof_name.clone())
                    .or_insert_with(|| fast_prof.new_scratch());
                let mut engine = FastRoutingEngine::with_store_and_compiled(
                    Arc::clone(&store),
                    Arc::clone(fast_prof),
                    pid,
                )
                .with_policy(SearchPolicy::Fast);
                if let Some(ri) = ridx {
                    engine = engine.with_index(Arc::clone(ri));
                }
                let ts = Instant::now();
                match engine.route_with_scratch(req, &mut scratch, es) {
                    Ok(out) => {
                        ok_count.fetch_add(1, Ordering::Relaxed);
                        if let Some(track) = out.track.as_ref() {
                            if track.cost < 0 || track.distance < 0 || track.nodes.is_empty() {
                                invariant_violations.fetch_add(1, Ordering::Relaxed);
                            }
                            // Check hard nogo interior avoidance (with 15m tolerance for endpoints snapped near rim).
                            if let Some((center, rad)) = hard_nogo {
                                let inner_rad = (rad - 25.0).max(0.0);
                                let start_end_clear = req
                                    .waypoints
                                    .iter()
                                    .all(|w| w.coord.distance_to(center) > rad + 250.0);
                                if start_end_clear
                                    && track
                                        .nodes
                                        .iter()
                                        .any(|n| n.coord.distance_to(center) < inner_rad)
                                {
                                    invariant_violations.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    Err(_) => {
                        err_count.fetch_add(1, Ordering::Relaxed);
                    }
                }
                latencies.push(ts.elapsed().as_secs_f64() * 1000.0);
                scratch.trim_after_query();
                if idx > 0 && idx.is_multiple_of(250) {
                    let (rss, hwm) = read_proc_mem_mb();
                    rss_samples.lock().push((idx, rss, hwm));
                    if idx.is_multiple_of(1000) {
                        eprintln!(
                            "[soak] {idx}/{} ({:.1} req/s) RSS={:.1} MiB HWM={:.1} MiB violations={}",
                            jobs.len(),
                            idx as f64 / t0.elapsed().as_secs_f64(),
                            rss,
                            hwm,
                            invariant_violations.load(Ordering::Relaxed)
                        );
                    }
                }
            }
            latencies
        }));
    }

    let mut all_lats = Vec::with_capacity(args.soak);
    for h in handles {
        all_lats.extend(h.join().expect("soak worker panicked!"));
    }
    let elapsed = t0.elapsed().as_secs_f64();
    all_lats.sort_by(|a, b| a.total_cmp(b));
    let (final_rss, final_hwm) = read_proc_mem_mb();
    let mut samples = rss_samples.lock().clone();
    samples.sort_by_key(|(i, _, _)| *i);
    let rss_25 = samples
        .iter()
        .find(|(i, _, _)| *i >= args.soak / 4)
        .map(|(_, r, _)| *r)
        .unwrap_or(final_rss);
    let rss_50 = samples
        .iter()
        .find(|(i, _, _)| *i >= args.soak / 2)
        .map(|(_, r, _)| *r)
        .unwrap_or(final_rss);
    let stats = store.stats();
    println!(
        "Soak complete: {} routes in {:.2}s ({:.1} req/s) | ok={} err={} invariant_violations={} | p50={:.1}ms p95={:.1}ms p99={:.1}ms",
        args.soak,
        elapsed,
        args.soak as f64 / elapsed,
        ok_count.load(Ordering::Relaxed),
        err_count.load(Ordering::Relaxed),
        invariant_violations.load(Ordering::Relaxed),
        percentile(&all_lats, 0.50),
        percentile(&all_lats, 0.95),
        percentile(&all_lats, 0.99),
    );
    println!(
        "Memory stability: RSS@25%={:.1} -> RSS@50%={:.1} -> RSS@100%={:.1} MiB (25->100 delta {:+.1} MiB) | VmHWM={:.1} MiB | cache raw={:.1} MiB, ov={:.1} MiB",
        rss_25,
        rss_50,
        final_rss,
        final_rss - rss_25,
        final_hwm,
        stats.raw_bytes as f64 / (1024.0 * 1024.0),
        stats.overlay_bytes as f64 / (1024.0 * 1024.0),
    );
    if invariant_violations.load(Ordering::Relaxed) > 0 {
        std::process::exit(1);
    }
}

fn evaluate_corpus(
    args: &Args,
    corpus: CorpusFile,
    store: Arc<FastTileStore>,
    profiles: &ProfileMap,
) {
    let filter_set: Option<Vec<String>> = args.filter_profiles.as_ref().map(|s| {
        s.split(',')
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
            .collect()
    });
    let entries: Vec<CorpusEntry> = corpus
        .entries
        .into_iter()
        .filter(|e| {
            filter_set
                .as_ref()
                .is_none_or(|fs| fs.contains(&e.spec.profile))
        })
        .collect();

    let baseline_by_id: HashMap<String, HeldoutRecord> = args
        .baseline
        .as_ref()
        .map(|p| {
            let s = std::fs::read_to_string(p).expect("read baseline");
            let r: HeldoutReport = serde_json::from_str(&s).expect("parse baseline");
            r.cases
                .into_iter()
                .map(|c| (c.spec.id.clone(), c))
                .collect()
        })
        .unwrap_or_default();

    let policy = if args.exact_compat {
        SearchPolicy::ExactCompat
    } else {
        SearchPolicy::Fast
    };
    let workers = args.threads.max(1);
    let runs = args.runs.max(1);
    let max_diff_pct = args.max_diff_pct;
    let verbose = args.verbose;

    let prof_map: Arc<FastProfileMap> = Arc::new(
        profiles
            .iter()
            .map(|(k, b)| (k.clone(), (Arc::clone(&b.fast), b.pid, b.index.clone())))
            .collect(),
    );
    let entries = Arc::new(entries);
    let cursor = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    let total = entries.len();
    let t_start = Instant::now();

    let mut handles = Vec::new();
    for _ in 0..workers {
        let entries = Arc::clone(&entries);
        let cursor = Arc::clone(&cursor);
        let completed = Arc::clone(&completed);
        let store = Arc::clone(&store);
        let prof_map = Arc::clone(&prof_map);
        handles.push(std::thread::spawn(move || {
            let mut scratch = SearchScratch::new();
            let mut eval_scratches: HashMap<String, brouter_fast::EvalScratch> = HashMap::new();
            let mut out_recs = Vec::new();
            loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= entries.len() {
                    break;
                }
                let entry = &entries[idx];
                let Some((fast_prof, pid, ridx)) = prof_map.get(&entry.spec.profile) else {
                    continue;
                };
                let req = entry.spec.build_request();
                let es = eval_scratches
                    .entry(entry.spec.profile.clone())
                    .or_insert_with(|| fast_prof.new_scratch());
                let mut engine = FastRoutingEngine::with_store_and_compiled(
                    Arc::clone(&store),
                    Arc::clone(fast_prof),
                    *pid,
                )
                .with_policy(policy);
                if let Some(ri) = ridx {
                    engine = engine.with_index(Arc::clone(ri));
                }

                // Warmup + parity capture
                let first_res = engine.route_with_telemetry(&req, &mut scratch, es);
                scratch.trim_after_query();
                let rec = match first_res {
                    Err(err) => HeldoutRecord {
                        spec: entry.spec.clone(),
                        core_ms: entry.core_ms,
                        fast_ms: 0.0,
                        speedup: 0.0,
                        match_ms: 0.0,
                        s1_ms: 0.0,
                        s1_pops: 0,
                        s2_ms: 0.0,
                        s2_pops: 0,
                        replay_ms: 0.0,
                        tiles: 0,
                        core_cost: entry.core_cost,
                        fast_cost: 0,
                        core_dist: entry.core_dist,
                        fast_dist: 0,
                        core_asc: entry.core_asc,
                        fast_asc: 0,
                        cost_diff_pct: 100.0,
                        med_geo_m: 999_999.0,
                        flag: "FAIL".to_owned(),
                        error: Some(format!("{err}")),
                    },
                    Ok((out, mut best_tel)) => {
                        let mut times = Vec::with_capacity(runs);
                        for _ in 0..runs {
                            let t0 = Instant::now();
                            if let Ok((_, tel)) =
                                engine.route_with_telemetry(&req, &mut scratch, es)
                            {
                                times.push(t0.elapsed().as_secs_f64() * 1000.0);
                                best_tel = tel;
                            }
                            scratch.trim_after_query();
                        }
                        times.sort_by(|a, b| a.total_cmp(b));
                        let fast_ms = percentile(&times, 0.5);
                        let speedup = if fast_ms > 0.0 {
                            entry.core_ms / fast_ms
                        } else {
                            0.0
                        };
                        let Some(fast_track) = out.track.as_ref() else {
                            continue;
                        };
                        let fast_cost = fast_track.cost;
                        let fast_dist = fast_track.distance;
                        let fast_asc = fast_track.ascend;
                        let cost_diff_pct = if entry.core_cost > 0 {
                            (fast_cost - entry.core_cost) as f64 * 100.0 / entry.core_cost as f64
                        } else {
                            0.0
                        };
                        let fast_pts: Vec<RawCoord> =
                            fast_track.nodes.iter().map(|n| n.coord).collect();
                        let med_geo_m = median_track_geo_m(&fast_pts, &entry.core_pts);
                        let flag = if fast_cost == entry.core_cost && fast_dist == entry.core_dist {
                            "EXACT"
                        } else if fast_cost < entry.core_cost {
                            "BETTER"
                        } else if cost_diff_pct <= max_diff_pct {
                            "~OK"
                        } else {
                            "!DIFF"
                        };
                        HeldoutRecord {
                            spec: entry.spec.clone(),
                            core_ms: entry.core_ms,
                            fast_ms,
                            speedup,
                            match_ms: best_tel.match_ms,
                            s1_ms: best_tel.s1_ms,
                            s1_pops: best_tel.s1_pops,
                            s2_ms: best_tel.s2_ms,
                            s2_pops: best_tel.s2_pops,
                            replay_ms: best_tel.replay_ms,
                            tiles: best_tel.total_tiles,
                            core_cost: entry.core_cost,
                            fast_cost,
                            core_dist: entry.core_dist,
                            fast_dist,
                            core_asc: entry.core_asc,
                            fast_asc,
                            cost_diff_pct,
                            med_geo_m,
                            flag: flag.to_owned(),
                            error: None,
                        }
                    }
                };
                if verbose || rec.flag == "FAIL" {
                    println!(
                        "{:<34} {:>5.1}km core={:>7.1} fast={:>6.1} ({:>5.1}x) s1={:>5.1}/s2={:<5.1} {:>4}t Δ={:>+6.2}% geo={:>6.1}m {}",
                        rec.spec.id,
                        rec.spec.airdist_km,
                        rec.core_ms,
                        rec.fast_ms,
                        rec.speedup,
                        rec.s1_ms,
                        rec.s2_ms,
                        rec.tiles,
                        rec.cost_diff_pct,
                        rec.med_geo_m,
                        rec.flag
                    );
                }
                let c = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if !verbose && (c.is_multiple_of(150) || c == total) {
                    eprintln!("[eval] {c}/{total} ({:.1}s)", t_start.elapsed().as_secs_f64());
                }
                out_recs.push((idx, rec));
            }
            out_recs
        }));
    }

    let mut indexed: Vec<(usize, HeldoutRecord)> = Vec::with_capacity(total);
    for h in handles {
        indexed.extend(h.join().expect("eval worker panicked"));
    }
    indexed.sort_by_key(|(idx, _)| *idx);
    let records: Vec<HeldoutRecord> = indexed.into_iter().map(|(_, r)| r).collect();

    // Rich analytics summary
    println!("{}", "=".repeat(122));
    println!("=== Per-Bucket Summary [{}] ===", args.tag);
    for bucket in Bucket::ALL {
        let sub: Vec<&HeldoutRecord> = records
            .iter()
            .filter(|r| r.spec.bucket == bucket && r.error.is_none())
            .collect();
        if sub.is_empty() {
            continue;
        }
        let ratios: Vec<f64> = sub.iter().map(|r| r.speedup).collect();
        let mut lats: Vec<f64> = sub.iter().map(|r| r.fast_ms).collect();
        lats.sort_by(|a, b| a.total_cmp(b));
        let exact = sub
            .iter()
            .filter(|r| r.flag == "EXACT" || r.flag == "BETTER")
            .count();
        let diffs = sub.iter().filter(|r| r.flag == "!DIFF").count();
        let over2 = sub.iter().filter(|r| r.cost_diff_pct > 2.0).count();
        let worst = sub
            .iter()
            .map(|r| r.cost_diff_pct)
            .fold(f64::NEG_INFINITY, f64::max);
        let s1_sum: f64 = sub.iter().map(|r| r.s1_ms).sum();
        let s2_sum: f64 = sub.iter().map(|r| r.s2_ms).sum();
        println!(
            "  {:<18} n={:<4} gm={:>5.2}x | p50={:>6.1}ms p95={:>6.1}ms | s1={:>6.0}ms s2={:>6.0}ms | exact/bet={:>4} !DIFF={:<3} (>2%:{:<2}) maxΔ={:>+6.2}%",
            bucket.name(),
            sub.len(),
            geomean(&ratios),
            percentile(&lats, 0.50),
            percentile(&lats, 0.95),
            s1_sum,
            s2_sum,
            exact,
            diffs,
            over2,
            worst
        );
    }

    println!("=== Per-Profile Summary ===");
    let mut prof_names: Vec<String> = records.iter().map(|r| r.spec.profile.clone()).collect();
    prof_names.sort();
    prof_names.dedup();
    for pname in prof_names {
        let sub: Vec<&HeldoutRecord> = records
            .iter()
            .filter(|r| r.spec.profile == pname && r.error.is_none())
            .collect();
        if sub.is_empty() {
            continue;
        }
        let ratios: Vec<f64> = sub.iter().map(|r| r.speedup).collect();
        let mut lats: Vec<f64> = sub.iter().map(|r| r.fast_ms).collect();
        lats.sort_by(|a, b| a.total_cmp(b));
        let diffs = sub.iter().filter(|r| r.flag == "!DIFF").count();
        let over2 = sub.iter().filter(|r| r.cost_diff_pct > 2.0).count();
        let worst = sub
            .iter()
            .map(|r| r.cost_diff_pct)
            .fold(f64::NEG_INFINITY, f64::max);
        let s1_sum: f64 = sub.iter().map(|r| r.s1_ms).sum();
        let s2_sum: f64 = sub.iter().map(|r| r.s2_ms).sum();
        println!(
            "  {:<28} n={:<4} gm={:>5.2}x | p50={:>5.1}ms p95={:>6.1}ms | s1={:>6.0}ms s2={:>6.0}ms | !DIFF={:<3} (>2%:{:<2}) maxΔ={:>+6.2}%",
            pname,
            sub.len(),
            geomean(&ratios),
            percentile(&lats, 0.50),
            percentile(&lats, 0.95),
            s1_sum,
            s2_sum,
            diffs,
            over2,
            worst
        );
    }

    println!("=== Per-Feature Summary ===");
    for ftag in [
        "plain",
        "hard_nogo",
        "soft_nogo",
        "poly_nogo",
        "via3",
        "alt1",
        "voice",
    ] {
        let sub: Vec<&HeldoutRecord> = records
            .iter()
            .filter(|r| r.spec.feature.tag() == ftag && r.error.is_none())
            .collect();
        if sub.is_empty() {
            continue;
        }
        let ratios: Vec<f64> = sub.iter().map(|r| r.speedup).collect();
        let diffs = sub.iter().filter(|r| r.flag == "!DIFF").count();
        let worst = sub
            .iter()
            .map(|r| r.cost_diff_pct)
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "  {:<14} n={:<4} gm={:>5.2}x | !DIFF={:<3} maxΔ={:>+6.2}%",
            ftag,
            sub.len(),
            geomean(&ratios),
            diffs,
            worst
        );
    }

    let ok_recs: Vec<&HeldoutRecord> = records.iter().filter(|r| r.error.is_none()).collect();
    let h_exact = ok_recs
        .iter()
        .filter(|r| r.cost_diff_pct <= 0.000_001)
        .count();
    let h_01 = ok_recs
        .iter()
        .filter(|r| r.cost_diff_pct > 0.000_001 && r.cost_diff_pct <= 0.1)
        .count();
    let h_05 = ok_recs
        .iter()
        .filter(|r| r.cost_diff_pct > 0.1 && r.cost_diff_pct <= 0.5)
        .count();
    let h_10 = ok_recs
        .iter()
        .filter(|r| r.cost_diff_pct > 0.5 && r.cost_diff_pct <= 1.0)
        .count();
    let h_30 = ok_recs
        .iter()
        .filter(|r| r.cost_diff_pct > 1.0 && r.cost_diff_pct <= 3.0)
        .count();
    let h_gt3 = ok_recs.iter().filter(|r| r.cost_diff_pct > 3.0).count();
    let fail_count = records.iter().filter(|r| r.flag == "FAIL").count();
    println!(
        "=== Parity Histogram (n={}) ===\n  <=0%: {} ({:.1}%) | 0..0.1%: {} | 0.1..0.5%: {} | 0.5..1.0%: {} | 1.0..3.0%: {} | >3.0%: {} | FAIL: {}",
        records.len(),
        h_exact,
        100.0 * h_exact as f64 / records.len().max(1) as f64,
        h_01,
        h_05,
        h_10,
        h_30,
        h_gt3,
        fail_count
    );

    let mut by_diff = ok_recs.clone();
    by_diff.sort_by(|a, b| b.cost_diff_pct.total_cmp(&a.cost_diff_pct));
    println!("=== Top-10 Largest Cost Deltas ===");
    for r in by_diff.iter().take(10) {
        println!(
            "  {:<34} {:>5.1}km Δ={:>+6.2}% ({} vs {}) geo={:>6.1}m s1={:>5.1}/s2={:<5.1} {:>4}t [{}]",
            r.spec.id,
            r.spec.airdist_km,
            r.cost_diff_pct,
            r.fast_cost,
            r.core_cost,
            r.med_geo_m,
            r.s1_ms,
            r.s2_ms,
            r.tiles,
            r.flag
        );
    }

    let mut by_slow = ok_recs.clone();
    by_slow.sort_by(|a, b| a.speedup.total_cmp(&b.speedup));
    println!("=== Top-10 Slowest Relative Routes ===");
    for r in by_slow.iter().take(10) {
        println!(
            "  {:<34} {:>5.1}km {:>5.2}x (fast={:>6.1}ms core={:>7.1}ms s1={:>5.1} s2={:>5.1} pops={:>7} {:>4}t)",
            r.spec.id,
            r.spec.airdist_km,
            r.speedup,
            r.fast_ms,
            r.core_ms,
            r.s1_ms,
            r.s2_ms,
            r.s1_pops + r.s2_pops,
            r.tiles
        );
    }

    if !baseline_by_id.is_empty() {
        let mut prev_ms = 0.0;
        let mut curr_ms = 0.0;
        let mut prev_diffs = 0usize;
        let mut curr_diffs = 0usize;
        for r in &records {
            if let Some(p) = baseline_by_id.get(&r.spec.id) {
                prev_ms += p.fast_ms;
                curr_ms += r.fast_ms;
                if p.flag == "!DIFF" || p.flag == "FAIL" {
                    prev_diffs += 1;
                }
                if r.flag == "!DIFF" || r.flag == "FAIL" {
                    curr_diffs += 1;
                }
            }
        }
        println!(
            "=== vs Baseline ===\n  total_fast_ms: {:.0}ms -> {:.0}ms ({:+.1}%) | diffs: {} -> {}",
            prev_ms,
            curr_ms,
            if prev_ms > 0.0 {
                (curr_ms - prev_ms) * 100.0 / prev_ms
            } else {
                0.0
            },
            prev_diffs,
            curr_diffs
        );
    }

    let all_ratios: Vec<f64> = ok_recs.iter().map(|r| r.speedup).collect();
    let mut all_lats: Vec<f64> = ok_recs.iter().map(|r| r.fast_ms).collect();
    all_lats.sort_by(|a, b| a.total_cmp(b));
    let total_fast_ms: f64 = ok_recs.iter().map(|r| r.fast_ms).sum();
    let total_core_ms: f64 = ok_recs.iter().map(|r| r.core_ms).sum();
    let exact_count = records.iter().filter(|r| r.flag == "EXACT").count();
    let better_count = records.iter().filter(|r| r.flag == "BETTER").count();
    let ok_count = records.iter().filter(|r| r.flag == "~OK").count();
    let diff_count = records.iter().filter(|r| r.flag == "!DIFF").count();
    let worst_cost_diff_pct = ok_recs
        .iter()
        .map(|r| r.cost_diff_pct)
        .fold(f64::NEG_INFINITY, f64::max);
    let (rss_mb, hwm_mb) = read_proc_mem_mb();

    let report = HeldoutReport {
        tag: args.tag.clone(),
        seed: corpus.seed,
        total_cases: records.len(),
        warm_geomean: geomean(&all_ratios),
        p50_ms: percentile(&all_lats, 0.50),
        p95_ms: percentile(&all_lats, 0.95),
        total_fast_ms,
        total_core_ms,
        exact_count,
        better_count,
        ok_count,
        diff_count,
        fail_count,
        worst_cost_diff_pct,
        rss_mb,
        hwm_mb,
        cases: records,
    };

    println!(
        "OVERALL [{}]: n={} | geomean={:.2}x | total={:.0}ms vs {:.0}ms ({:.1}x) | p50={:.1}ms p95={:.1}ms | <=0.5%: {:.1}% (!DIFF={} FAIL={} maxΔ={:+.2}%) | RSS={:.1}/{:.1} MiB",
        report.tag,
        report.total_cases,
        report.warm_geomean,
        report.total_fast_ms,
        report.total_core_ms,
        if report.total_fast_ms > 0.0 {
            report.total_core_ms / report.total_fast_ms
        } else {
            0.0
        },
        report.p50_ms,
        report.p95_ms,
        100.0 * (report.exact_count + report.better_count + report.ok_count) as f64
            / report.total_cases.max(1) as f64,
        report.diff_count,
        report.fail_count,
        report.worst_cost_diff_pct,
        report.rss_mb,
        report.hwm_mb
    );

    if let Some(path) = &args.save {
        let json = serde_json::to_string(&report).expect("serialize report");
        std::fs::write(path, json).expect("write report JSON");
        println!("Saved evaluation report to {}", path.display());
    }

    if args.fail_on_diff && (report.diff_count > 0 || report.fail_count > 0) {
        std::process::exit(1);
    }
}

fn main() {
    let args = Args::parse();
    let profile_names: Vec<String> = args
        .profiles_list
        .split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    assert!(!profile_names.is_empty(), "empty --profiles-list");

    let lookups = Arc::new(
        LookupMetadata::from_file(args.profiles.join("lookups.dat")).expect("load lookups.dat"),
    );
    let core_source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&args.segments));
    let rd5 = FastRd5Store::new(Arc::clone(&core_source), lookups.lookup_version);
    let seg_hash = brouter_fast::index::scan::fingerprint_segments_dir(&args.segments)
        .ok()
        .map(|(h, _, _)| h);
    let profiles = load_profiles(
        &args.profiles,
        &lookups,
        &profile_names,
        args.index_dir.as_deref(),
        seg_hash,
    );

    if let Some(out_path) = &args.build_corpus {
        build_ground_truth_corpus(
            &args,
            out_path,
            &profile_names,
            &profiles,
            core_source,
            &rd5,
        );
        return;
    }

    let store = Arc::new(FastTileStore::new(
        FastRd5Store::new(Arc::clone(&core_source), lookups.lookup_version),
        args.raw_cache_mb * 1024 * 1024,
        args.overlay_cache_mb * 1024 * 1024,
    ));

    if args.soak > 0 {
        run_soak(&args, store, &profiles, &profile_names, &rd5);
        return;
    }

    if let Some(corpus_path) = &args.corpus {
        let s = std::fs::read_to_string(corpus_path).expect("read corpus JSON");
        let corpus: CorpusFile = serde_json::from_str(&s).expect("parse corpus JSON");
        evaluate_corpus(&args, corpus, store, &profiles);
        return;
    }

    eprintln!(
        "Specify one of: --build-corpus <path>, --corpus <path>, or --soak <N>. Run with --help for details."
    );
    std::process::exit(2);
}
