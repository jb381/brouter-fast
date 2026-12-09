//! Bounded thread-safe tile & profile-overlay cache supporting both cold (zero-cache)
//! and warm (persistent multi-query) execution modes.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use brouter_mapaccess::MapAccessError;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::rd5::{FastRd5Store, SubTileRead};
use crate::tile::overlay::ProfileOverlay;
use crate::tile::raw::decode_raw_tile;
use crate::types::{RawTile, TileKey};

/// Default byte budget for cached profile-independent decoded `RawTile`s (96 MiB).
pub const DEFAULT_RAW_CACHE_BYTES: usize = 96 * 1024 * 1024;
/// Default byte budget for cached per-profile `ProfileOverlay`s (256 MiB — sized to avoid
/// multi-profile LRU thrashing on long corridors while staying well below 1 GiB RSS).
pub const DEFAULT_OVERLAY_CACHE_BYTES: usize = 256 * 1024 * 1024;

static NEXT_PROFILE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn alloc_profile_cache_id() -> u64 {
    NEXT_PROFILE_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug)]
struct LruEntry<V> {
    val: V,
    bytes: usize,
    access_gen: u64,
}

#[derive(Debug)]
struct ByteLru<K, V> {
    max_bytes: usize,
    used_bytes: usize,
    next_gen: u64,
    map: FxHashMap<K, LruEntry<V>>,
    order: VecDeque<(K, u64)>,
}

impl<K: Copy + Eq + std::hash::Hash, V: Clone> ByteLru<K, V> {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            next_gen: 1,
            map: FxHashMap::default(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: K) -> Option<V> {
        let val = {
            let entry = self.map.get_mut(&key)?;
            let g = self.next_gen;
            self.next_gen = self.next_gen.wrapping_add(1);
            entry.access_gen = g;
            self.order.push_back((key, g));
            entry.val.clone()
        };
        if self.order.len() > self.map.len().saturating_mul(4).max(1024) {
            self.compact();
        }
        Some(val)
    }

    fn insert(&mut self, key: K, val: V, bytes: usize) {
        if self.max_bytes == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }
        while self.used_bytes.saturating_add(bytes) > self.max_bytes {
            let Some((ev_key, ev_gen)) = self.order.pop_front() else {
                break;
            };
            if let Some(cur) = self.map.get(&ev_key)
                && cur.access_gen == ev_gen
                && let Some(rem) = self.map.remove(&ev_key)
            {
                self.used_bytes = self.used_bytes.saturating_sub(rem.bytes);
            }
        }
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.map.insert(
            key,
            LruEntry {
                val,
                bytes,
                access_gen: g,
            },
        );
        self.order.push_back((key, g));
        if self.order.len() > self.map.len().saturating_mul(4).max(1024) {
            self.compact();
        }
    }

    fn compact(&mut self) {
        let map = &self.map;
        self.order
            .retain(|(k, g)| map.get(k).is_some_and(|e| e.access_gen == *g));
    }
}

/// Current memory usage snapshot of a `FastTileStore`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TileStoreStats {
    pub raw_bytes: usize,
    pub overlay_bytes: usize,
    pub raw_entries: usize,
    pub overlay_entries: usize,
}

/// Outcome of loading a 1/32° tile overlay.
#[derive(Debug)]
pub enum TileLoadResult {
    MissingFile { filename: String },
    EmptyTile,
    Loaded(Arc<ProfileOverlay>),
}

type OverlayCache = Mutex<ByteLru<(u64, TileKey), Arc<ProfileOverlay>>>;

/// Sharded tile & overlay cache backed by `FastRd5Store`.
#[derive(Debug)]
pub struct FastTileStore {
    rd5: FastRd5Store,
    raw_cache: Option<Mutex<ByteLru<TileKey, Option<Arc<RawTile>>>>>,
    overlay_cache: Option<OverlayCache>,
}

impl FastTileStore {
    /// Creates a warm tile store with bounded caches for decoded `RawTile`s and `ProfileOverlay`s.
    pub fn new(rd5: FastRd5Store, raw_cache_bytes: usize, overlay_cache_bytes: usize) -> Self {
        Self {
            rd5,
            raw_cache: (raw_cache_bytes > 0).then(|| Mutex::new(ByteLru::new(raw_cache_bytes))),
            overlay_cache: (overlay_cache_bytes > 0)
                .then(|| Mutex::new(ByteLru::new(overlay_cache_bytes))),
        }
    }

    /// Creates a store with default warm cache budgets (96 MiB raw + 256 MiB overlays).
    pub fn with_defaults(rd5: FastRd5Store) -> Self {
        Self::new(rd5, DEFAULT_RAW_CACHE_BYTES, DEFAULT_OVERLAY_CACHE_BYTES)
    }

    /// Returns a snapshot of current cache memory usage and entry counts.
    pub fn stats(&self) -> TileStoreStats {
        let (raw_bytes, raw_entries) = self.raw_cache.as_ref().map_or((0, 0), |rc| {
            let g = rc.lock();
            (g.used_bytes, g.map.len())
        });
        let (overlay_bytes, overlay_entries) = self.overlay_cache.as_ref().map_or((0, 0), |oc| {
            let g = oc.lock();
            (g.used_bytes, g.map.len())
        });
        TileStoreStats {
            raw_bytes,
            overlay_bytes,
            raw_entries,
            overlay_entries,
        }
    }

    /// Creates a zero-cache cold store (decodes every touched tile fresh per query,
    /// still sharing it across match / island / pass 1 / pass 2 / detail within the query).
    pub fn uncached(rd5: FastRd5Store) -> Self {
        Self::new(rd5, 0, 0)
    }

    #[inline]
    pub fn rd5(&self) -> &FastRd5Store {
        &self.rd5
    }

    #[inline]
    pub fn is_cached(&self) -> bool {
        self.overlay_cache.is_some()
    }

    /// Returns true if the overlay for `(profile_cache_id, key)` is already warm in cache.
    #[inline]
    pub fn contains_overlay(&self, profile_cache_id: u64, key: TileKey) -> bool {
        self.overlay_cache
            .as_ref()
            .is_some_and(|oc| oc.lock().map.contains_key(&(profile_cache_id, key)))
    }

    #[inline]
    pub fn elevation_type(&self, ilon: i32, ilat: i32) -> u8 {
        self.rd5.elevation_type(ilon, ilat)
    }

    /// Loads or retrieves the `ProfileOverlay` for `(lon_degree, lat_degree, sub_idx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_overlay(
        &self,
        profile_cache_id: u64,
        profile: &CompiledFastProfile,
        lon_degree: i32,
        lat_degree: i32,
        sub_idx: u16,
        io_buf: &mut Vec<u8>,
        eval_scratch: &mut EvalScratch,
    ) -> Result<TileLoadResult, MapAccessError> {
        let key = TileKey {
            lon_degree,
            lat_degree,
            sub_idx,
        };

        if let Some(oc) = &self.overlay_cache
            && let Some(ov) = oc.lock().get((profile_cache_id, key))
        {
            return Ok(TileLoadResult::Loaded(ov));
        }

        // Check raw tile cache
        let raw_opt: Option<Arc<RawTile>> = if let Some(rc) = &self.raw_cache
            && let Some(hit) = rc.lock().get(key)
        {
            hit
        } else {
            match self
                .rd5
                .read_sub_tile(lon_degree, lat_degree, sub_idx as usize, io_buf)?
            {
                SubTileRead::MissingFile { filename } => {
                    return Ok(TileLoadResult::MissingFile { filename });
                }
                SubTileRead::EmptyTile { .. } => {
                    if let Some(rc) = &self.raw_cache {
                        rc.lock().insert(key, None, 64);
                    }
                    return Ok(TileLoadResult::EmptyTile);
                }
                SubTileRead::Data {
                    len,
                    elevation_type,
                    divisor,
                } => {
                    let sub = sub_idx as i32;
                    let lon_idx = lon_degree * divisor + (sub % divisor);
                    let lat_idx = lat_degree * divisor + (sub / divisor);
                    let tile = Arc::new(decode_raw_tile(
                        &io_buf[..len],
                        key,
                        lon_idx,
                        lat_idx,
                        divisor,
                        elevation_type,
                    )?);
                    let approx = tile.approx_bytes;
                    if let Some(rc) = &self.raw_cache {
                        rc.lock().insert(key, Some(Arc::clone(&tile)), approx);
                    }
                    Some(tile)
                }
            }
        };

        let Some(raw) = raw_opt else {
            return Ok(TileLoadResult::EmptyTile);
        };

        let overlay = Arc::new(ProfileOverlay::build(raw, profile, eval_scratch));
        let approx = if self.raw_cache.is_some() {
            overlay.approx_bytes
        } else {
            overlay
                .approx_bytes
                .saturating_add(overlay.raw.approx_bytes)
        };
        if let Some(oc) = &self.overlay_cache {
            oc.lock()
                .insert((profile_cache_id, key), Arc::clone(&overlay), approx);
        }
        Ok(TileLoadResult::Loaded(overlay))
    }
}
