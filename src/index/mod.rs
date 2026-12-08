//! Optional precomputed routing acceleration indexes (`.bfidx`):
//! - **Tier 2 (`alt`)**: 1/16° directed Coarse ALT landmarks with certified admissible lower bounds.
//! - **Tier 3 (`mld`)**: Multi-Level Partitioning / CRP overlay with nogo dirty-cell invalidation.

pub mod alt;
pub mod metric;
pub mod mld;
pub mod scan;

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

pub use alt::{ALT_CELL_DIVISOR, ALT_CELL_SIZE, AltIndex, LegAlt, NUM_LANDMARKS};
pub use metric::{
    IndexFingerprint, certified_std_arc_lb, guide_kin_arc_cost, guide_std_arc_cost,
};
pub use mld::{MldIndex, MldQueryResult};
pub use scan::{SegmentInventory, TileJob, discover_segments};

const BFIDX_MAGIC: &[u8; 8] = b"BFIDX001";
const SECTION_ALT: u8 = 1;
const SECTION_MLD: u8 = 2;

/// Combined per-profile precomputed routing index (Coarse ALT + Multi-Level CRP overlay).
///
/// Immutable and thread-safe (`Send + Sync`); shared via `Arc<RoutingIndex>` across HTTP workers.
#[derive(Debug)]
pub struct RoutingIndex {
    pub fingerprint: IndexFingerprint,
    pub alt: Option<Arc<AltIndex>>,
    pub mld: Option<Arc<MldIndex>>,
}

impl RoutingIndex {
    pub fn new(
        fingerprint: IndexFingerprint,
        alt: Option<Arc<AltIndex>>,
        mld: Option<Arc<MldIndex>>,
    ) -> Self {
        Self {
            fingerprint,
            alt,
            mld,
        }
    }

    /// Saves this index atomically to `path` with CRC32 integrity verification.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut payload = Vec::with_capacity(4 * 1024 * 1024);
        self.fingerprint.write_to(&mut payload)?;

        let mut flags = 0u8;
        if self.alt.is_some() {
            flags |= SECTION_ALT;
        }
        if self.mld.is_some() {
            flags |= SECTION_MLD;
        }
        payload.push(flags);

        if let Some(alt) = &self.alt {
            alt.write_to(&mut payload)?;
        }
        if let Some(mld) = &self.mld {
            mld.write_to(&mut payload)?;
        }

        let crc = crc32fast::hash(&payload);
        let tmp_path = path.with_extension("bfidx.tmp");
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(256 * 1024, file);
            w.write_all(BFIDX_MAGIC)?;
            w.write_all(&crc.to_le_bytes())?;
            w.write_all(&(payload.len() as u64).to_le_bytes())?;
            w.write_all(&payload)?;
            w.flush()?;
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Loads and integrity-checks a `.bfidx` file from disk.
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(256 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != BFIDX_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bfidx magic header",
            ));
        }
        let mut crc_bytes = [0u8; 4];
        r.read_exact(&mut crc_bytes)?;
        let expected_crc = u32::from_le_bytes(crc_bytes);
        let mut len_bytes = [0u8; 8];
        r.read_exact(&mut len_bytes)?;
        let payload_len = u64::from_le_bytes(len_bytes) as usize;
        if payload_len > 1024 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oversized .bfidx payload",
            ));
        }
        let mut payload = vec![0u8; payload_len];
        r.read_exact(&mut payload)?;
        let actual_crc = crc32fast::hash(&payload);
        if actual_crc != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corrupt .bfidx CRC (expected {expected_crc:#x}, got {actual_crc:#x})"),
            ));
        }

        let mut cursor: &[u8] = &payload;
        let fingerprint = IndexFingerprint::read_from(&mut cursor)?;
        let mut flag_buf = [0u8; 1];
        cursor.read_exact(&mut flag_buf)?;
        let flags = flag_buf[0];

        let alt = if (flags & SECTION_ALT) != 0 {
            Some(Arc::new(AltIndex::read_from(&mut cursor)?))
        } else {
            None
        };
        let mld = if (flags & SECTION_MLD) != 0 {
            Some(Arc::new(MldIndex::read_from(&mut cursor)?))
        } else {
            None
        };

        Ok(Self {
            fingerprint,
            alt,
            mld,
        })
    }

    /// Returns `true` if this index matches the active segment inventory and profile fingerprint.
    pub fn matches(&self, expected: &IndexFingerprint) -> bool {
        self.fingerprint == *expected
    }
}
