//! Offline & background index builder for `brouter-fast` (`.bfidx`):
//! builds Tier-2 1/16° Coarse ALT Landmarks and Tier-3 Multi-Level CRP / MLD overlays.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use brouter_core::model::PathModel;
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::index::metric::fingerprint_profile;
use brouter_fast::index::{AltIndex, IndexFingerprint, MldIndex, RoutingIndex, discover_segments};
use brouter_fast::search::FastKinematicParams;
use brouter_fast::{CompiledFastProfile, FastRd5Store};
use brouter_mapaccess::{FileSegmentSource, SegmentSource};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "brouter_fast_index",
    about = "Build .bfidx acceleration indexes (Coarse ALT + Multi-Level CRP/MLD) for brouter-fast"
)]
struct Cli {
    #[arg(long, default_value = "segments-full")]
    segments: PathBuf,
    #[arg(long, default_value = "fixtures/profiles2")]
    profiles_dir: PathBuf,
    /// Comma-separated profile names (without `.brf`), e.g. `trekking,car-vario,mtb,fastbike`
    #[arg(long, default_value = "trekking")]
    profiles: String,
    /// Output directory for `<profile>.bfidx` files
    #[arg(long, default_value = "indexes")]
    out_dir: PathBuf,
    /// Build Tier-2 1/16° Coarse ALT landmark index
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    alt: bool,
    /// Build the experimental 3-level MLD / CRP guide index
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    mld: bool,
    /// Worker thread count (default: available parallelism)
    #[arg(long)]
    workers: Option<usize>,
}

fn main() {
    let cli = Cli::parse();
    let workers = cli.workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });

    let t0 = Instant::now();
    let lookups = Arc::new(
        LookupMetadata::from_file(cli.profiles_dir.join("lookups.dat")).expect("load lookups.dat"),
    );
    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&cli.segments));
    let rd5 = FastRd5Store::new(source, lookups.lookup_version);
    let inventory = discover_segments(&cli.segments, &rd5).expect("discover .rd5 segments");
    eprintln!(
        "Discovered {} .rd5 files ({:.1} MiB), {} populated micro-tiles in {:.1} ms (workers={})",
        inventory.rd5_file_count,
        inventory.total_rd5_bytes as f64 / (1024.0 * 1024.0),
        inventory.tiles.len(),
        t0.elapsed().as_secs_f64() * 1000.0,
        workers
    );

    std::fs::create_dir_all(&cli.out_dir).expect("create out_dir");

    for raw_name in cli.profiles.split(',') {
        let name = raw_name.trim();
        if name.is_empty() {
            continue;
        }
        let prof_path = cli.profiles_dir.join(format!("{name}.brf"));
        let compiled = Arc::new(
            CompiledProfile::from_file(&prof_path, Arc::clone(&lookups), &HashMap::new())
                .unwrap_or_else(|e| panic!("compile {name}: {e}")),
        );
        let model = PathModel::from_profile(&compiled);
        let fkm = match &model {
            PathModel::Std => None,
            PathModel::Kinematic(km) => Some(FastKinematicParams::new(km.clone(), false)),
            PathModel::KinematicNoCost(km) => Some(FastKinematicParams::new(km.clone(), true)),
        };
        let fast_prof = CompiledFastProfile::compile(compiled);
        let fp = IndexFingerprint::new(
            lookups.lookup_version,
            inventory.segments_hash,
            fingerprint_profile(&fast_prof),
        );

        let tp = Instant::now();
        let alt = if cli.alt {
            let ta = Instant::now();
            let a = AltIndex::build(&inventory, &rd5, &fast_prof, workers).expect("build ALT");
            eprintln!(
                "  [{name}] ALT built in {:.2} s: {} cells ({}x{}), certified={}, {:.2} MiB",
                ta.elapsed().as_secs_f64(),
                a.num_cells,
                a.width,
                a.height,
                a.certified,
                (a.grid.len() * 4 + (a.from_lm.len() + a.to_lm.len()) * 4) as f64
                    / (1024.0 * 1024.0)
            );
            Some(Arc::new(a))
        } else {
            None
        };

        let mld = if cli.mld {
            let tm = Instant::now();
            let m = MldIndex::build(&inventory, &rd5, &fast_prof, fkm.as_ref(), workers)
                .expect("build MLD");
            if m.num_levels > 0 {
                eprintln!(
                    "  [{name}] MLD built in {:.2} s: {} levels, {} leaves, {} cut arcs, {} matrix entries",
                    tm.elapsed().as_secs_f64(),
                    m.num_levels,
                    m.num_leaves,
                    m.num_cut_arcs,
                    m.total_matrix_entries
                );
                Some(Arc::new(m))
            } else {
                None
            }
        } else {
            None
        };

        let idx = RoutingIndex::new(fp, alt, mld);
        let out_path = cli.out_dir.join(format!("{name}.bfidx"));
        idx.save(&out_path).expect("save .bfidx");
        let file_mb = std::fs::metadata(&out_path)
            .map(|m| m.len() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        eprintln!(
            "  [{name}] wrote {} ({:.2} MiB) in {:.2} s total",
            out_path.display(),
            file_mb,
            tp.elapsed().as_secs_f64()
        );
    }
}
