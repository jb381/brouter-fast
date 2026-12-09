//! Cached RD5 degree indices with direct reads into a caller-owned tile buffer.

use std::sync::Arc;

use brouter_mapaccess::{MapAccessError, SegmentReader, SegmentSource, segment_base_name};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;

use super::bits::brouter_crc32;

const DEGREE_COUNT: usize = 25;
const HEADER_SIZE: usize = DEGREE_COUNT * 8;
const TRAILER_SIZE: usize = 8 + (DEGREE_COUNT + 1) * 4;
const LEGACY_DIVISOR: i32 = 80;
const DEFAULT_ELEVATION_TYPE: u8 = 3;

// A cached None records a degree square whose segment is missing.
type DegreeCache = FxHashMap<(i32, i32), Option<Arc<CachedOsmFile>>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubTileRead {
    MissingFile {
        filename: String,
    },
    EmptyTile {
        elevation_type: u8,
        divisor: i32,
    },
    Data {
        len: usize,
        elevation_type: u8,
        divisor: i32,
    },
}

#[derive(Debug)]
pub struct FastRd5Store {
    source: Arc<dyn SegmentSource>,
    lookup_version: i16,
    files: RwLock<DegreeCache>,
}

impl FastRd5Store {
    pub fn new(source: Arc<dyn SegmentSource>, lookup_version: i16) -> Self {
        Self {
            source,
            lookup_version,
            files: RwLock::new(FxHashMap::default()),
        }
    }

    /// Reads the verified payload into `buf`, keeping its allocation for subsequent tiles.
    pub fn read_sub_tile(
        &self,
        lon_degree: i32,
        lat_degree: i32,
        sub_idx: usize,
        buf: &mut Vec<u8>,
    ) -> Result<SubTileRead, MapAccessError> {
        buf.clear();
        let Some(file) = self.osm_file(lon_degree, lat_degree)? else {
            let base = segment_base_name(lon_degree, lat_degree);
            return Ok(SubTileRead::MissingFile {
                filename: format!("{base}.rd5"),
            });
        };
        let result = file.read_sub_tile(sub_idx, buf);
        if result.is_err() {
            buf.clear();
        }
        result
    }

    pub fn elevation_type(&self, ilon: i32, ilat: i32) -> u8 {
        self.files
            .read()
            .get(&(ilon / 1_000_000, ilat / 1_000_000))
            .and_then(Option::as_deref)
            .map_or(DEFAULT_ELEVATION_TYPE, |file| file.elevation_type)
    }

    pub fn divisor_for(
        &self,
        lon_degree: i32,
        lat_degree: i32,
    ) -> Result<Option<(i32, u8)>, MapAccessError> {
        Ok(self
            .osm_file(lon_degree, lat_degree)?
            .map(|file| (file.divisor, file.elevation_type)))
    }

    /// Returns `(divisor, elevation_type, populated_sub_indices)` for a 1°×1° degree square
    /// without reading any tile payloads (reads only the cached degree offset table).
    pub fn populated_sub_tiles(
        &self,
        lon_degree: i32,
        lat_degree: i32,
    ) -> Result<Option<(i32, u8, Vec<u16>)>, MapAccessError> {
        let Some(file) = self.osm_file(lon_degree, lat_degree)? else {
            return Ok(None);
        };
        let mut out = Vec::new();
        for idx in 0..file.offsets.len().saturating_sub(1) {
            if file.offsets[idx + 1] > file.offsets[idx] {
                out.push(idx as u16);
            }
        }
        Ok(Some((file.divisor, file.elevation_type, out)))
    }

    fn osm_file(
        &self,
        lon_degree: i32,
        lat_degree: i32,
    ) -> Result<Option<Arc<CachedOsmFile>>, MapAccessError> {
        let key = (lon_degree, lat_degree);
        if let Some(file) = self.files.read().get(&key) {
            return Ok(file.clone());
        }

        // Serialize first opens so concurrent readers share the same validated index.
        // Payload reads use the cloned handle after releasing this lock.
        let mut files = self.files.write();
        if let Some(file) = files.get(&key) {
            return Ok(file.clone());
        }
        let base = segment_base_name(lon_degree, lat_degree);
        let Some(reader) = self.source.open_segment(&base)? else {
            files.insert(key, None);
            return Ok(None);
        };
        let degree_idx = (lon_degree.rem_euclid(5) * 5 + lat_degree.rem_euclid(5)) as usize;
        let file = Arc::new(CachedOsmFile::open(
            reader,
            degree_idx,
            self.lookup_version,
        )?);
        files.insert(key, Some(Arc::clone(&file)));
        Ok(Some(file))
    }
}

/// The degree index and its reader, retained together for positional payload reads.
#[derive(Debug)]
struct CachedOsmFile {
    reader: Arc<dyn SegmentReader>,
    file_offset: u64,
    offsets: Box<[u32]>,
    divisor: i32,
    elevation_type: u8,
}

impl CachedOsmFile {
    fn open(
        reader: Arc<dyn SegmentReader>,
        degree_idx: usize,
        lookup_version: i16,
    ) -> Result<Self, MapAccessError> {
        let mut header = [0; HEADER_SIZE];
        reader.read_exact_at(0, &mut header)?;

        let len = reader.len();
        let mut offsets = [0; DEGREE_COUNT];
        let mut prev = HEADER_SIZE as u64;
        for (i, &chunk) in header.as_chunks::<8>().0.iter().enumerate() {
            let packed = u64::from_be_bytes(chunk);
            let found = (packed >> 48) as i16;
            if i == 0 && lookup_version != -1 && found != lookup_version {
                return Err(MapAccessError::LookupVersionMismatch {
                    file: reader.name().to_owned(),
                    expected: lookup_version,
                    found,
                });
            }
            let offset = packed & 0x0000_ffff_ffff_ffff;
            if offset < prev || offset > len {
                return Err(corrupt(
                    &*reader,
                    format!(
                        "non-monotonic or out-of-bounds top index at {i}: {offset} (prev={prev}, len={len})"
                    ),
                ));
            }
            offsets[i] = offset;
            prev = offset;
        }

        let trailer_offset = offsets[DEGREE_COUNT - 1];
        let mut divisor = LEGACY_DIVISOR;
        let mut elevation_type = DEFAULT_ELEVATION_TYPE;
        let mut degree_crc = None;
        if trailer_offset != len {
            let has_elevation = len - trailer_offset > TRAILER_SIZE as u64;
            let trailer_len = TRAILER_SIZE + usize::from(has_elevation);
            if len - trailer_offset < trailer_len as u64 {
                return Err(corrupt(
                    &*reader,
                    format!(
                        "file size {len} too short, expected at least {}",
                        trailer_offset + trailer_len as u64
                    ),
                ));
            }

            let mut trailer = [0; TRAILER_SIZE + 1];
            reader.read_exact_at(trailer_offset, &mut trailer[..trailer_len])?;
            let crc = brouter_crc32(&header);
            match read_i32(&trailer[8..12]) ^ crc {
                0 => {}
                2 => divisor = 32,
                _ => return Err(checksum(&*reader, "top index checksum error".into())),
            }
            let crc_offset = 12 + degree_idx * 4;
            degree_crc = Some(read_i32(&trailer[crc_offset..crc_offset + 4]));
            if has_elevation {
                elevation_type = trailer[TRAILER_SIZE];
            }
        }

        let file_offset = if degree_idx == 0 {
            HEADER_SIZE as u64
        } else {
            offsets[degree_idx - 1]
        };
        let degree_len = offsets[degree_idx] - file_offset;
        let offsets = if degree_len == 0 {
            Box::default()
        } else {
            Self::read_degree_index(
                &*reader,
                file_offset,
                degree_len,
                divisor,
                degree_idx,
                degree_crc,
            )?
        };

        Ok(Self {
            reader,
            file_offset,
            offsets,
            divisor,
            elevation_type,
        })
    }

    fn read_degree_index(
        reader: &dyn SegmentReader,
        file_offset: u64,
        degree_len: u64,
        divisor: i32,
        degree_idx: usize,
        expected_crc: Option<i32>,
    ) -> Result<Box<[u32]>, MapAccessError> {
        let count = (divisor * divisor) as usize;
        let index_size = count * 4;
        if degree_len < index_size as u64 {
            return Err(corrupt(
                reader,
                format!("tile {degree_idx} shorter than subindex ({degree_len} < {index_size})"),
            ));
        }

        let mut scratch = [0; (LEGACY_DIVISOR * LEGACY_DIVISOR * 4) as usize];
        let index = &mut scratch[..index_size];
        reader.read_exact_at(file_offset, index)?;
        if expected_crc.is_some_and(|crc| crc != brouter_crc32(index)) {
            return Err(checksum(
                reader,
                format!("sub index checksum error at tile {degree_idx}"),
            ));
        }

        let mut offsets = Vec::with_capacity(count);
        let mut prev = index_size as u32;
        for (i, &chunk) in index.as_chunks::<4>().0.iter().enumerate() {
            let offset = u32::from_be_bytes(chunk);
            if offset < prev || u64::from(offset) > degree_len {
                return Err(corrupt(
                    reader,
                    format!(
                        "invalid subtile offset at {i}: {offset} (prev={prev}, tile_len={degree_len})"
                    ),
                ));
            }
            offsets.push(offset);
            prev = offset;
        }
        Ok(offsets.into_boxed_slice())
    }

    fn read_sub_tile(
        &self,
        sub_idx: usize,
        buf: &mut Vec<u8>,
    ) -> Result<SubTileRead, MapAccessError> {
        let divisor = self.divisor;
        let elevation_type = self.elevation_type;
        let empty = SubTileRead::EmptyTile {
            elevation_type,
            divisor,
        };
        if self.offsets.is_empty() {
            return Ok(empty);
        }
        let Some(&end) = self.offsets.get(sub_idx) else {
            return Err(corrupt(
                &*self.reader,
                format!(
                    "sub-tile index {sub_idx} out of bounds (len={})",
                    self.offsets.len()
                ),
            ));
        };
        let start = if sub_idx == 0 {
            (self.offsets.len() * 4) as u32
        } else {
            self.offsets[sub_idx - 1]
        };
        if start == end {
            return Ok(empty);
        }
        let size = (end - start) as usize;
        const MAX_SUBTILE_BYTES: usize = 64 * 1024 * 1024;
        if size > MAX_SUBTILE_BYTES {
            return Err(corrupt(
                &*self.reader,
                format!("micro-cache block exceeds maximum size ({size} bytes)"),
            ));
        }
        let Some(len) = size.checked_sub(4) else {
            return Err(corrupt(
                &*self.reader,
                "micro-cache block shorter than 4-byte CRC".into(),
            ));
        };

        buf.resize(size, 0);
        self.reader
            .read_exact_at(self.file_offset + u64::from(start), buf)?;
        let crc = brouter_crc32(&buf[..len]);
        match read_i32(&buf[len..]) ^ crc {
            0 => return Err(MapAccessError::UnsupportedFormat(self.reader.name().into())),
            2 => {}
            _ => return Err(checksum(&*self.reader, "micro-cache CRC mismatch".into())),
        }
        buf.truncate(len);
        Ok(SubTileRead::Data {
            len,
            elevation_type,
            divisor,
        })
    }
}

fn read_i32(bytes: &[u8]) -> i32 {
    i32::from_be_bytes(bytes.try_into().unwrap())
}

fn corrupt(reader: &dyn SegmentReader, detail: String) -> MapAccessError {
    MapAccessError::CorruptFile {
        file: reader.name().into(),
        detail,
    }
}

fn checksum(reader: &dyn SegmentReader, detail: String) -> MapAccessError {
    MapAccessError::Checksum {
        file: reader.name().into(),
        detail,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use brouter_mapaccess::{MemorySegmentSource, SegmentBounds};
    use brouter_util::crc32;

    use super::*;

    const LON: i32 = 185;
    const LAT: i32 = 140;
    const LOOKUP: i16 = 123;

    fn segment(divisor: i32, tile: &[u8], trailer: bool, elevation: Option<u8>) -> Vec<u8> {
        let index_len = (divisor * divisor * 4) as usize;
        let degree_end = index_len + tile.len();
        let file_end = HEADER_SIZE + degree_end;
        let mut bytes = Vec::new();
        for _ in 0..DEGREE_COUNT {
            let packed = ((LOOKUP as u64) << 48) | file_end as u64;
            bytes.extend_from_slice(&packed.to_be_bytes());
        }
        for _ in 0..index_len / 4 {
            bytes.extend_from_slice(&(degree_end as u32).to_be_bytes());
        }
        bytes.extend_from_slice(tile);
        if trailer {
            let index_crc = crc32(&bytes[HEADER_SIZE..HEADER_SIZE + index_len]);
            let header_crc = crc32(&bytes[..HEADER_SIZE]) ^ if divisor == 32 { 2 } else { 0 };
            bytes.extend_from_slice(&42i64.to_be_bytes());
            bytes.extend_from_slice(&header_crc.to_be_bytes());
            bytes.extend_from_slice(&index_crc.to_be_bytes());
            bytes.extend_from_slice(&[0; 24 * 4]);
            bytes.extend(elevation);
        }
        bytes
    }

    fn source(bytes: Vec<u8>) -> MemorySegmentSource {
        let mut source = MemorySegmentSource::new();
        source.insert("E5_N50", bytes);
        source
    }

    fn with_crc(payload: &[u8], xor: i32) -> Vec<u8> {
        let mut tile = payload.to_vec();
        tile.extend_from_slice(&(crc32(payload) ^ xor).to_be_bytes());
        tile
    }

    #[derive(Debug)]
    struct CountingSource {
        inner: MemorySegmentSource,
        opens: AtomicUsize,
    }

    impl SegmentSource for CountingSource {
        fn open_segment(
            &self,
            base_name: &str,
        ) -> Result<Option<Arc<dyn SegmentReader>>, MapAccessError> {
            self.opens.fetch_add(1, Ordering::Relaxed);
            self.inner.open_segment(base_name)
        }

        fn list_segments(&self) -> Vec<SegmentBounds> {
            self.inner.list_segments()
        }
    }

    #[test]
    fn degree_index_is_opened_once_and_payload_buffer_is_reused() {
        let payload = &[18, 19, 20, 21, 22];
        let source = Arc::new(CountingSource {
            inner: source(segment(32, &with_crc(payload, 2), true, Some(7))),
            opens: AtomicUsize::new(0),
        });
        let store = FastRd5Store::new(source.clone(), LOOKUP);
        let mut buf = Vec::with_capacity(80);
        let allocation = buf.as_ptr();
        assert_eq!(store.elevation_type(LON * 1_000_000, LAT * 1_000_000), 3);
        assert_eq!(store.divisor_for(LON, LAT).unwrap(), Some((32, 7)));
        for _ in 0..3 {
            assert_eq!(
                store.read_sub_tile(LON, LAT, 0, &mut buf).unwrap(),
                SubTileRead::Data {
                    len: payload.len(),
                    elevation_type: 7,
                    divisor: 32,
                }
            );
            assert_eq!(buf, payload);
            assert_eq!(buf.as_ptr(), allocation);
        }
        assert_eq!(store.elevation_type(LON * 1_000_000, LAT * 1_000_000), 7);
        assert_eq!(
            store.read_sub_tile(LON, LAT, 1, &mut buf).unwrap(),
            SubTileRead::EmptyTile {
                elevation_type: 7,
                divisor: 32,
            }
        );
        assert!(buf.is_empty());
        assert_eq!(source.opens.load(Ordering::Relaxed), 1);

        assert_eq!(
            store.read_sub_tile(LON, LAT + 1, 0, &mut buf).unwrap(),
            SubTileRead::EmptyTile {
                elevation_type: 7,
                divisor: 32,
            }
        );
        assert_eq!(
            store.read_sub_tile(LON - 1, LAT, 0, &mut buf).unwrap(),
            SubTileRead::MissingFile {
                filename: "E0_N50.rd5".into(),
            }
        );
        assert!(store.divisor_for(LON - 1, LAT).unwrap().is_none());
        assert_eq!(source.opens.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn legacy_divisor_and_optional_trailer_match_reference() {
        for (divisor, trailer, elevation) in [
            (80, false, None),
            (80, true, None),
            (32, true, None),
            (32, true, Some(9)),
        ] {
            let src = Arc::new(source(segment(
                divisor,
                &with_crc(b"payload", 2),
                trailer,
                elevation,
            )));
            let store = FastRd5Store::new(src.clone(), -1);
            let legacy = src.open_osm_file(LON, LAT, Some(LOOKUP)).unwrap().unwrap();
            assert_eq!(
                store.divisor_for(LON, LAT).unwrap(),
                Some((legacy.divisor, legacy.elevation_type))
            );
            let mut buf = Vec::new();
            assert_eq!(
                store.read_sub_tile(LON, LAT, 0, &mut buf).unwrap(),
                SubTileRead::Data {
                    len: 7,
                    elevation_type: elevation.unwrap_or(3),
                    divisor,
                }
            );
            assert_eq!(
                &buf[..],
                &*src.read_verified_sub_tile(&legacy, 0).unwrap().unwrap()
            );
        }
    }

    #[test]
    fn reports_lookup_mismatch_and_container_damage() {
        let tile = with_crc(b"sample", 2);
        let bytes = segment(32, &tile, true, None);
        let store = FastRd5Store::new(Arc::new(source(bytes.clone())), LOOKUP + 1);
        assert!(
            matches!(store.divisor_for(LON, LAT), Err(MapAccessError::LookupVersionMismatch {
            expected, found: LOOKUP, ..
        }) if expected == LOOKUP + 1)
        );

        let mut bad_top = bytes.clone();
        let top_crc = bad_top.len() - TRAILER_SIZE + 8;
        bad_top[top_crc] ^= 1;
        let mut bad_degree = bytes.clone();
        bad_degree[HEADER_SIZE] ^= 1;
        for (bytes, expected) in [
            (bad_top, "top index checksum error"),
            (bad_degree, "sub index checksum error at tile 0"),
        ] {
            let store = FastRd5Store::new(Arc::new(source(bytes)), LOOKUP);
            assert!(
                matches!(store.divisor_for(LON, LAT), Err(MapAccessError::Checksum { detail, .. }) if detail == expected)
            );
        }

        let mut bad_offset = segment(80, &tile, false, None);
        bad_offset[HEADER_SIZE..HEADER_SIZE + 4].copy_from_slice(&0u32.to_be_bytes());
        let store = FastRd5Store::new(Arc::new(source(bad_offset)), LOOKUP);
        assert!(matches!(
            store.divisor_for(LON, LAT),
            Err(MapAccessError::CorruptFile { .. })
        ));

        let mut short_trailer = bytes;
        short_trailer.pop();
        let store = FastRd5Store::new(Arc::new(source(short_trailer)), LOOKUP);
        assert!(matches!(
            store.divisor_for(LON, LAT),
            Err(MapAccessError::CorruptFile { .. })
        ));
    }

    #[test]
    fn distinguishes_legacy_payload_crc_bad_crc_and_short_payload() {
        let read = |tile: &[u8]| {
            let store = FastRd5Store::new(Arc::new(source(segment(32, tile, true, None))), LOOKUP);
            let mut buf = Vec::new();
            let err = store.read_sub_tile(LON, LAT, 0, &mut buf).unwrap_err();
            assert!(buf.is_empty());
            err
        };
        assert!(matches!(
            read(&with_crc(b"data", 0)),
            MapAccessError::UnsupportedFormat(_)
        ));
        assert!(matches!(
            read(&with_crc(b"data", 1)),
            MapAccessError::Checksum { .. }
        ));
        assert!(matches!(
            read(&[1, 2, 3]),
            MapAccessError::CorruptFile { .. }
        ));

        let store = FastRd5Store::new(Arc::new(source(segment(32, &[], true, None))), LOOKUP);
        assert!(matches!(
            store.read_sub_tile(LON, LAT, 1024, &mut Vec::new()),
            Err(MapAccessError::CorruptFile { .. })
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn real_degree_payloads_match_reference() {
        use brouter_mapaccess::FileSegmentSource;

        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let Some(dir) = [
            manifest.join("segments-full"),
            manifest.join("../segments-full"),
        ]
        .into_iter()
        .find(|d| d.join("E5_N50.rd5").is_file()) else {
            return;
        };
        let source = Arc::new(FileSegmentSource::new(dir).with_tile_cache_bytes(0));
        let store = FastRd5Store::new(source.clone(), -1);
        let (lon, lat) = (188, 140);
        let legacy = source.open_osm_file(lon, lat, None).unwrap().unwrap();
        assert_eq!(
            store.divisor_for(lon, lat).unwrap(),
            Some((legacy.divisor, legacy.elevation_type))
        );
        let mut buf = Vec::new();
        let mut nonempty = 0;
        for sub_idx in 0..(legacy.divisor * legacy.divisor) as usize {
            let fast = store.read_sub_tile(lon, lat, sub_idx, &mut buf).unwrap();
            let old = source.read_verified_sub_tile(&legacy, sub_idx).unwrap();
            match old {
                Some(payload) => {
                    assert!(matches!(fast, SubTileRead::Data { len, .. } if len == payload.len()));
                    assert_eq!(&buf[..], &*payload);
                    nonempty += 1;
                }
                None => {
                    assert!(matches!(fast, SubTileRead::EmptyTile { .. }));
                    assert!(buf.is_empty());
                }
            }
        }
        assert!(nonempty > 0);
    }
}
