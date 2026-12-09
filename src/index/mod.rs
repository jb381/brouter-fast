//! Optional precomputed routing acceleration indexes (`.bfidx`):
//! - **Tier 2 (`alt`)**: 1/16° directed Coarse ALT landmarks with certified admissible lower bounds.
//! - **Tier 3 (`mld`)**: Multi-Level Partitioning / CRP overlay with nogo dirty-cell invalidation.

pub mod alt;
pub mod metric;
pub mod mld;
pub mod scan;

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

pub use alt::{ALT_CELL_DIVISOR, ALT_CELL_SIZE, AltIndex, LegAlt, NUM_LANDMARKS};
pub use metric::{IndexFingerprint, certified_std_arc_lb, guide_kin_arc_cost, guide_std_arc_cost};
pub use mld::{MldIndex, MldQueryResult};
pub use scan::{SegmentInventory, TileJob, discover_segments};

const BFIDX_MAGIC_V1: &[u8; 8] = b"BFIDX001";
const BFIDX_MAGIC_V2: &[u8; 8] = b"BFIDX002";
const SECTION_ALT: u8 = 1;
const SECTION_MLD: u8 = 2;

/// Read-only little-endian `u32` array backed either by owned heap memory (freshly built)
/// or by a validated zero-copy byte range inside an `Arc<Mmap>` (demand-paged by the OS).
#[derive(Clone)]
pub enum U32Slice {
    Owned(Box<[u32]>),
    Mapped {
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl Default for U32Slice {
    fn default() -> Self {
        Self::Owned(Box::new([]))
    }
}

impl fmt::Debug for U32Slice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("U32Slice")
            .field("len", &self.len())
            .field("mapped", &matches!(self, Self::Mapped { .. }))
            .finish()
    }
}

impl U32Slice {
    pub fn from_vec(v: Vec<u32>) -> Self {
        Self::Owned(v.into_boxed_slice())
    }

    pub fn from_mmap(mmap: Arc<Mmap>, offset: usize, len: usize) -> io::Result<Self> {
        let byte_len = len
            .checked_mul(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "u32 slice overflow"))?;
        let end = offset.checked_add(byte_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "u32 slice offset overflow")
        })?;
        if end > mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "u32 slice out of mmap bounds",
            ));
        }
        Ok(Self::Mapped { mmap, offset, len })
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(b) => b.len(),
            Self::Mapped { len, .. } => *len,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> u32 {
        match self {
            Self::Owned(b) => b[i],
            Self::Mapped { mmap, offset, len } => {
                debug_assert!(i < *len);
                let off = *offset + i * 4;
                u32::from_le_bytes(mmap[off..off + 4].try_into().unwrap())
            }
        }
    }

    /// Binary searches a sorted `U32Slice` for `needle`.
    #[inline]
    pub fn binary_search(&self, needle: u32) -> Result<usize, usize> {
        match self {
            Self::Owned(b) => b.binary_search(&needle),
            Self::Mapped { mmap, offset, len } => {
                let mut lo = 0usize;
                let mut hi = *len;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let off = *offset + mid * 4;
                    let val = u32::from_le_bytes(mmap[off..off + 4].try_into().unwrap());
                    match val.cmp(&needle) {
                        std::cmp::Ordering::Less => lo = mid + 1,
                        std::cmp::Ordering::Greater => hi = mid,
                        std::cmp::Ordering::Equal => return Ok(mid),
                    }
                }
                Err(lo)
            }
        }
    }

    pub fn append_le_bytes(&self, out: &mut Vec<u8>) -> (usize, usize) {
        while out.len() & 3 != 0 {
            out.push(0);
        }
        let start = out.len();
        let len = self.len();
        out.reserve(len * 4);
        match self {
            Self::Owned(b) => {
                for &v in b.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Mapped { mmap, offset, len } => {
                out.extend_from_slice(&mmap[*offset..*offset + *len * 4]);
            }
        }
        (start, len)
    }
}

/// Read-only little-endian `u16` array backed either by owned heap memory or zero-copy `Arc<Mmap>`.
#[derive(Clone)]
pub enum U16Slice {
    Owned(Box<[u16]>),
    Mapped {
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl Default for U16Slice {
    fn default() -> Self {
        Self::Owned(Box::new([]))
    }
}

impl fmt::Debug for U16Slice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("U16Slice")
            .field("len", &self.len())
            .field("mapped", &matches!(self, Self::Mapped { .. }))
            .finish()
    }
}

impl U16Slice {
    pub fn from_vec(v: Vec<u16>) -> Self {
        Self::Owned(v.into_boxed_slice())
    }

    pub fn from_mmap(mmap: Arc<Mmap>, offset: usize, len: usize) -> io::Result<Self> {
        let byte_len = len
            .checked_mul(2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "u16 slice overflow"))?;
        let end = offset.checked_add(byte_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "u16 slice offset overflow")
        })?;
        if end > mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "u16 slice out of mmap bounds",
            ));
        }
        Ok(Self::Mapped { mmap, offset, len })
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(b) => b.len(),
            Self::Mapped { len, .. } => *len,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> u16 {
        match self {
            Self::Owned(b) => b[i],
            Self::Mapped { mmap, offset, len } => {
                debug_assert!(i < *len);
                let off = *offset + i * 2;
                u16::from_le_bytes(mmap[off..off + 2].try_into().unwrap())
            }
        }
    }

    pub fn append_le_bytes(&self, out: &mut Vec<u8>) -> (usize, usize) {
        while out.len() & 1 != 0 {
            out.push(0);
        }
        let start = out.len();
        let len = self.len();
        out.reserve(len * 2);
        match self {
            Self::Owned(b) => {
                for &v in b.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Mapped { mmap, offset, len } => {
                out.extend_from_slice(&mmap[*offset..*offset + *len * 2]);
            }
        }
        (start, len)
    }
}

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

    /// Saves this index atomically to `path` in zero-copy `BFIDX002` format (8-byte-aligned
    /// mmap-ready flat arrays for MLD base CSR, portals, and forward/backward shortcut matrices).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut meta = Vec::with_capacity(4 * 1024 * 1024);
        let mut blob = Vec::new();
        self.fingerprint.write_to(&mut meta)?;

        let mut flags = 0u8;
        if self.alt.is_some() {
            flags |= SECTION_ALT;
        }
        if self.mld.is_some() {
            flags |= SECTION_MLD;
        }
        meta.push(flags);

        if let Some(alt) = &self.alt {
            alt.write_to(&mut meta)?;
        }
        if let Some(mld) = &self.mld {
            mld.write_mmap_parts(&mut meta, &mut blob)?;
        }

        // Fixed 40-byte header:
        // [0..8]   magic "BFIDX002"
        // [8..12]  meta_crc (u32)
        // [12..16] blob_crc (u32)
        // [16..24] meta_offset (u64) = 40
        // [24..32] meta_len (u64)
        // [32..40] blob_len (u64); blob_offset = align8(40 + meta_len)
        const HEADER_LEN: usize = 40;
        let meta_crc = crc32fast::hash(&meta);
        let blob_crc = crc32fast::hash(&blob);
        let meta_len = meta.len();
        let pad_len = (8 - ((HEADER_LEN + meta_len) & 7)) & 7;
        let blob_len = blob.len();

        let tmp_path = path.with_extension("bfidx.tmp");
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(256 * 1024, file);
            w.write_all(BFIDX_MAGIC_V2)?;
            w.write_all(&meta_crc.to_le_bytes())?;
            w.write_all(&blob_crc.to_le_bytes())?;
            w.write_all(&(HEADER_LEN as u64).to_le_bytes())?;
            w.write_all(&(meta_len as u64).to_le_bytes())?;
            w.write_all(&(blob_len as u64).to_le_bytes())?;
            w.write_all(&meta)?;
            if pad_len > 0 {
                w.write_all(&[0u8; 8][..pad_len])?;
            }
            w.write_all(&blob)?;
            w.flush()?;
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Loads a `.bfidx` file from disk, using zero-copy `mmap` demand paging for `BFIDX002`
    /// (< 10 ms startup, zero heap allocation for MLD CSR/matrices) with legacy `BFIDX001` fallback.
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len() as usize;
        if file_len < 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bfidx file",
            ));
        }
        // SAFETY: `.bfidx` files are written atomically via temp-file rename and treated as
        // immutable read-only index snapshots. All slice ranges are bounds-checked before access.
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        if &mmap[..8] == BFIDX_MAGIC_V2 {
            return Self::load_v2_mmap(mmap);
        }
        if &mmap[..8] != BFIDX_MAGIC_V1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bfidx magic header",
            ));
        }
        drop(mmap);
        Self::load_v1_file(file)
    }

    fn load_v2_mmap(mmap: Arc<Mmap>) -> io::Result<Self> {
        const HEADER_LEN: usize = 40;
        if mmap.len() < HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated BFIDX002 header",
            ));
        }
        let expected_meta_crc = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        let _blob_crc = u32::from_le_bytes(mmap[12..16].try_into().unwrap());
        let meta_offset = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        let meta_len = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;
        let blob_len = u64::from_le_bytes(mmap[32..40].try_into().unwrap()) as usize;
        let meta_end = meta_offset
            .checked_add(meta_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "meta offset overflow"))?;
        let pad_len = (8 - (meta_end & 7)) & 7;
        let blob_offset = meta_end
            .checked_add(pad_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "blob offset overflow"))?;
        let expected_file_len = blob_offset
            .checked_add(blob_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "blob length overflow"))?;
        if meta_offset != HEADER_LEN || expected_file_len != mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt or truncated BFIDX002 section layout",
            ));
        }
        let meta_bytes = &mmap[meta_offset..meta_end];
        let actual_meta_crc = crc32fast::hash(meta_bytes);
        if actual_meta_crc != expected_meta_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corrupt BFIDX002 metadata CRC (expected {expected_meta_crc:#x}, got {actual_meta_crc:#x})"
                ),
            ));
        }

        let mut cursor: &[u8] = meta_bytes;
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
            Some(Arc::new(MldIndex::from_mmap(
                &mut cursor,
                Arc::clone(&mmap),
                blob_offset,
                blob_len,
            )?))
        } else {
            None
        };

        Ok(Self {
            fingerprint,
            alt,
            mld,
        })
    }

    fn load_v1_file(file: File) -> io::Result<Self> {
        let mut r = BufReader::with_capacity(256 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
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
