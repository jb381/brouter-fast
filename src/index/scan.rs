//! Deterministic discovery and parallel enumeration of populated `.rd5` tiles in a segment folder.

use std::path::Path;

use brouter_mapaccess::MapAccessError;

use crate::index::metric::fnv1a_64;
use crate::rd5::FastRd5Store;
use crate::types::TileKey;

/// One populated micro-tile to scan during index construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileJob {
    pub key: TileKey,
    pub divisor: i32,
    pub elevation_type: u8,
}

/// Complete inventory of all `.rd5` files and populated micro-tiles in a segments directory.
#[derive(Debug, Clone)]
pub struct SegmentInventory {
    /// Deterministic fingerprint of all `.rd5` filenames and file sizes.
    pub segments_hash: u64,
    pub rd5_file_count: usize,
    pub total_rd5_bytes: u64,
    pub tiles: Vec<TileJob>,
}

/// Parses a BRouter `.rd5` filename like `E5_N45.rd5` or `W10_S20.rd5` into its base
/// `(lon_degree, lat_degree)` in BRouter's `[0, 360) x [0, 180)` integer degree coordinates.
pub fn parse_rd5_filename(name: &str) -> Option<(i32, i32)> {
    let stem = name.strip_suffix(".rd5")?;
    let (lon_part, lat_part) = stem.split_once('_')?;
    let lon_deg = if let Some(v) = lon_part.strip_prefix('E') {
        180 + v.parse::<i32>().ok()?
    } else {
        let v = lon_part.strip_prefix('W')?;
        180 - v.parse::<i32>().ok()?
    };
    let lat_deg = if let Some(v) = lat_part.strip_prefix('N') {
        90 + v.parse::<i32>().ok()?
    } else {
        let v = lat_part.strip_prefix('S')?;
        90 - v.parse::<i32>().ok()?
    };
    if (0..360).contains(&lon_deg) && (0..180).contains(&lat_deg) {
        Some((lon_deg, lat_deg))
    } else {
        None
    }
}

/// Computes a fast fingerprint of all `.rd5` files in `segments_dir` without reading payloads.
pub fn fingerprint_segments_dir(segments_dir: &Path) -> Result<(u64, usize, u64), MapAccessError> {
    let mut entries: Vec<(String, u64)> = Vec::new();
    let rd = std::fs::read_dir(segments_dir).map_err(MapAccessError::Io)?;
    for entry in rd.flatten() {
        let fname = entry.file_name().to_string_lossy().into_owned();
        if parse_rd5_filename(&fname).is_some()
            && let Ok(meta) = entry.metadata()
        {
            entries.push((fname, meta.len()));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut buf = Vec::with_capacity(entries.len() * 24);
    let mut total_bytes = 0u64;
    for (name, len) in &entries {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&len.to_le_bytes());
        total_bytes = total_bytes.saturating_add(*len);
    }
    Ok((fnv1a_64(&buf), entries.len(), total_bytes))
}

/// Discovers all `.rd5` files in `segments_dir` and enumerates every populated micro-tile
/// using `FastRd5Store`'s directory headers (zero tile payload decoding).
pub fn discover_segments(
    segments_dir: &Path,
    rd5: &FastRd5Store,
) -> Result<SegmentInventory, MapAccessError> {
    let (segments_hash, rd5_file_count, total_rd5_bytes) = fingerprint_segments_dir(segments_dir)?;
    let mut blocks: Vec<(i32, i32)> = Vec::new();
    let rd = std::fs::read_dir(segments_dir).map_err(MapAccessError::Io)?;
    for entry in rd.flatten() {
        let fname = entry.file_name().to_string_lossy().into_owned();
        if let Some(base) = parse_rd5_filename(&fname) {
            blocks.push(base);
        }
    }
    blocks.sort_unstable();

    let mut tiles = Vec::new();
    for (base_lon, base_lat) in blocks {
        for dlon in 0..5 {
            for dlat in 0..5 {
                let lon_degree = base_lon + dlon;
                let lat_degree = base_lat + dlat;
                if let Some((divisor, elevation_type, subs)) =
                    rd5.populated_sub_tiles(lon_degree, lat_degree)?
                {
                    for sub_idx in subs {
                        tiles.push(TileJob {
                            key: TileKey {
                                lon_degree,
                                lat_degree,
                                sub_idx,
                            },
                            divisor,
                            elevation_type,
                        });
                    }
                }
            }
        }
    }

    Ok(SegmentInventory {
        segments_hash,
        rd5_file_count,
        total_rd5_bytes,
        tiles,
    })
}
