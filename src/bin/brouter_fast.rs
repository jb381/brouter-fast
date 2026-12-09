//! Standalone CLI for the `brouter-fast` routing engine.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use brouter_core::{OutputFormat, RoutingRequest, WaypointInput};
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::{FastRoutingEngine, SearchPolicy};
use brouter_mapaccess::{FileSegmentSource, SegmentSource};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "brouter-fast",
    version,
    about = "High-performance BRouter routing engine CLI"
)]
struct Cli {
    /// Directory containing 5°×5° `.rd5` segment files
    #[arg(long)]
    segments: PathBuf,
    /// Path to `.brf` profile
    #[arg(long)]
    profile: PathBuf,
    /// Path to `lookups.dat` (defaults to sibling of `--profile`)
    #[arg(long)]
    lookups: Option<PathBuf>,
    /// Waypoints as `lon,lat|lon,lat|...`
    #[arg(long)]
    lonlats: String,
    /// Output format (`gpx`, `geojson`, `kml`, `csv`)
    #[arg(long, default_value = "geojson")]
    format: String,
    /// Alternative route index (`0..=3`)
    #[arg(long, default_value_t = 0)]
    alternative: u8,
    /// Use exact legacy Pass-2 queue compatibility mode
    #[arg(long, default_value_t = false)]
    exact_compat: bool,
    /// Print timing summary to stderr
    #[arg(long, default_value_t = false)]
    stats: bool,
}

fn main() {
    let cli = Cli::parse();
    let t_total = Instant::now();

    let lookups_path = cli
        .lookups
        .unwrap_or_else(|| cli.profile.parent().unwrap().join("lookups.dat"));
    let lookups = Arc::new(LookupMetadata::from_file(&lookups_path).expect("load lookups.dat"));
    let profile = Arc::new(
        CompiledProfile::from_file(&cli.profile, Arc::clone(&lookups), &HashMap::new())
            .expect("compile profile"),
    );

    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&cli.segments));
    let engine = FastRoutingEngine::new(source, profile).with_policy(if cli.exact_compat {
        SearchPolicy::ExactCompat
    } else {
        SearchPolicy::Fast
    });

    let mut wps = Vec::new();
    for (i, part) in cli.lonlats.split('|').enumerate() {
        let mut it = part.split(',');
        let lon: f64 = it.next().expect("lon").parse().expect("valid lon");
        let lat: f64 = it.next().expect("lat").parse().expect("valid lat");
        wps.push(WaypointInput::from_lon_lat(format!("wp{i}"), lon, lat));
    }
    let mut req = RoutingRequest::new(wps);
    req.format = OutputFormat::parse(&cli.format);
    req.alternative_idx = cli.alternative;

    let t_route = Instant::now();
    let out = engine.route(&req).expect("route");
    let route_ms = t_route.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    if cli.stats
        && let Some(t) = &out.track
    {
        eprintln!(
            "brouter-fast: route={route_ms:.2}ms total={total_ms:.2}ms dist={}m cost={} ascend={}m nodes={}",
            t.distance,
            t.cost,
            t.ascend,
            t.nodes.len()
        );
    }
    print!("{}", out.formatted);
}
