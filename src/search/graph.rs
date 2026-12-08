//! Per-query slot-indexed multi-tile graph (`QueryGraph`) with zero internal node copying,
//! zero internal HashMap insertion, and exact lazy cross-tile boundary resolution.

use std::sync::Arc;

use brouter_mapaccess::MapAccessError;
use brouter_util::{RawCoord, distance};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::search::scratch::PackNode;
use crate::tile::{FastTileStore, ProfileOverlay, TileLoadResult};
use crate::types::{BiWayProps, RawLink, RawNode, TileKey, TransferPoint};

/// A single cross-tile boundary edge connecting two nodes in different micro-tiles.
#[derive(Debug, Clone, Copy)]
pub struct ExtEdge {
    /// Forward source node (`PackNode::NONE` until the forward-owning tile is loaded).
    pub n1: PackNode,
    pub n1_coord: RawCoord,
    /// Forward target node (`PackNode::NONE` until the target tile is loaded).
    pub n2: PackNode,
    pub n2_coord: RawCoord,
    /// Tile slot that owns the forward `RawLink` (`u16::MAX` if only a reverse stub was seen).
    pub owner_tile: u16,
    pub owner_raw_link: u32,
    /// Dense directed arc pair base (`dir_arc_base` = forward, `dir_arc_base ^ 1` = reverse).
    pub dir_arc_base: u32,
    /// Lazily cached straight-edge distance (`0` = uncomputed).
    pub cached_dist: i32,
}

impl ExtEdge {
    #[inline]
    pub const fn is_complete(self) -> bool {
        !self.n1.is_none() && !self.n2.is_none() && self.owner_tile != u16::MAX
    }

    #[inline]
    pub const fn target(self, src: PackNode) -> PackNode {
        if self.n1.0 == src.0 { self.n2 } else { self.n1 }
    }

    #[inline]
    pub const fn target_coord(self, src: PackNode) -> RawCoord {
        if self.n1.0 == src.0 {
            self.n2_coord
        } else {
            self.n1_coord
        }
    }

    #[inline]
    pub const fn is_reverse(self, src: PackNode) -> bool {
        self.n1.0 != src.0
    }

    #[inline]
    pub const fn dir_arc(self, src: PackNode) -> u32 {
        self.dir_arc_base | (self.is_reverse(src) as u32)
    }
}

/// One loaded tile slot inside a `QueryGraph`.
#[derive(Debug)]
pub struct LoadedTile {
    pub overlay: Arc<ProfileOverlay>,
    /// Starting directed arc ID for this tile's internal edges (`2 * num_internal_edges` IDs).
    pub base_dir_arc: u32,
}

/// Unified reference to either an internal or external directed arc (used by detail replay & kernels).
#[derive(Debug, Clone, Copy)]
pub struct ResolvedArc {
    pub source: PackNode,
    pub target: PackNode,
    pub dir_arc: u32,
    pub owner_tile: u16,
    pub raw_link_idx: u32,
    /// If `Some(edge_id)`, this is an internal active edge in `owner_tile`.
    /// If `None`, this is an external edge indexed by `ext_edge_idx`.
    pub internal_edge_id: Option<u32>,
    pub ext_edge_idx: u32,
    pub is_reverse: bool,
}

/// Per-query multi-tile graph assembling immutable `Arc<ProfileOverlay>`s on demand.
///
/// Interior nodes (98%+ of the graph) live untouched inside `Arc<ProfileOverlay>` with zero
/// copying and zero HashMap entries; only boundary links (~2%) are tracked in `ext_edges`.
#[derive(Debug)]
pub struct QueryGraph<'a> {
    store: &'a FastTileStore,
    profile_cache_id: u64,
    profile: &'a CompiledFastProfile,
    pub tiles: Vec<LoadedTile>,
    tile_by_key: FxHashMap<TileKey, u16>,
    empty_tiles: FxHashSet<TileKey>,
    pub ext_edges: Vec<ExtEdge>,
    /// Boundary adjacency ONLY for nodes that have at least one external link.
    ext_adj: FxHashMap<PackNode, SmallVec<[u32; 4]>>,
    /// Unresolved/matching boundary links keyed by `(fwd_src_id64, fwd_dst_id64)`.
    boundary_index: FxHashMap<(u64, u64), SmallVec<[u32; 2]>>,
    /// Reverse lookup from `dir_arc_base` (for external edges) -> index in `ext_edges`.
    ext_by_dir_arc: FxHashMap<u32, u32>,
    next_dir_arc: u32,
    pub first_file_access_failed: bool,
    pub first_file_access_name: Option<String>,
}

impl<'a> QueryGraph<'a> {
    pub fn new(
        store: &'a FastTileStore,
        profile_cache_id: u64,
        profile: &'a CompiledFastProfile,
    ) -> Self {
        Self {
            store,
            profile_cache_id,
            profile,
            tiles: Vec::with_capacity(64),
            tile_by_key: FxHashMap::default(),
            empty_tiles: FxHashSet::default(),
            ext_edges: Vec::with_capacity(1024),
            ext_adj: FxHashMap::default(),
            boundary_index: FxHashMap::default(),
            ext_by_dir_arc: FxHashMap::default(),
            next_dir_arc: 0,
            first_file_access_failed: false,
            first_file_access_name: None,
        }
    }

    #[inline]
    pub fn total_dir_arcs(&self) -> usize {
        self.next_dir_arc as usize
    }

    #[inline]
    pub fn is_cached(&self) -> bool {
        self.store.is_cached()
    }

    /// On uncached (cold) stores, decodes multiple distinct waypoint tiles in parallel
    /// and attaches them in deterministic order before waypoint matching runs.
    pub fn prefetch_coords_parallel(&mut self, coords: &[RawCoord]) -> Result<(), MapAccessError> {
        if self.store.is_cached() || coords.len() < 2 {
            return Ok(());
        }
        let mut keys: Vec<TileKey> = Vec::with_capacity(coords.len());
        for &c in coords {
            let ilon = c.ilon.rem_euclid(360_000_000);
            let ilat = c.ilat.clamp(0, 179_999_999);
            let lon_degree = ilon / 1_000_000;
            let lat_degree = ilat / 1_000_000;
            let Some((divisor, _)) = self.store.rd5().divisor_for(lon_degree, lat_degree)? else {
                continue;
            };
            let cell_size = 1_000_000 / divisor;
            let lon_idx = ilon / cell_size;
            let lat_idx = ilat / cell_size;
            let sub_idx = ((lat_idx - divisor * lat_degree) * divisor
                + (lon_idx - divisor * lon_degree)) as u16;
            let key = TileKey {
                lon_degree,
                lat_degree,
                sub_idx,
            };
            if !self.tile_by_key.contains_key(&key)
                && !self.empty_tiles.contains(&key)
                && !keys.contains(&key)
            {
                keys.push(key);
            }
        }
        if keys.len() < 2 {
            return Ok(());
        }
        let store = self.store;
        let profile_cache_id = self.profile_cache_id;
        let profile = self.profile;
        let max_workers = keys.len().min(4);
        let chunk_size = keys.len().div_ceil(max_workers);
        let mut loaded: Vec<(TileKey, Result<TileLoadResult, MapAccessError>)> =
            Vec::with_capacity(keys.len());

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(max_workers);
            let mut inline_chunks: Vec<&[TileKey]> = Vec::new();
            for chunk in keys.chunks(chunk_size) {
                match std::thread::Builder::new().spawn_scoped(s, move || {
                    let mut io_buf = Vec::with_capacity(65536);
                    let mut eval_scratch = profile.new_scratch();
                    let mut out = Vec::with_capacity(chunk.len());
                    for &key in chunk {
                        let res = store.load_overlay(
                            profile_cache_id,
                            profile,
                            key.lon_degree,
                            key.lat_degree,
                            key.sub_idx,
                            &mut io_buf,
                            &mut eval_scratch,
                        );
                        out.push((key, res));
                    }
                    out
                }) {
                    Ok(h) => handles.push(h),
                    Err(_) => inline_chunks.push(chunk),
                }
            }
            if !inline_chunks.is_empty() {
                let mut io_buf = Vec::with_capacity(65536);
                let mut eval_scratch = profile.new_scratch();
                for chunk in inline_chunks {
                    for &key in chunk {
                        let res = store.load_overlay(
                            profile_cache_id,
                            profile,
                            key.lon_degree,
                            key.lat_degree,
                            key.sub_idx,
                            &mut io_buf,
                            &mut eval_scratch,
                        );
                        loaded.push((key, res));
                    }
                }
            }
            for h in handles {
                if let Ok(part) = h.join() {
                    loaded.extend(part);
                }
            }
        });
        for (key, res) in loaded {
            match res? {
                TileLoadResult::MissingFile { filename } => {
                    if self.first_file_access_name.is_none() {
                        self.first_file_access_name = Some(filename);
                        self.first_file_access_failed = true;
                    }
                    self.empty_tiles.insert(key);
                }
                TileLoadResult::EmptyTile => {
                    self.empty_tiles.insert(key);
                }
                TileLoadResult::Loaded(overlay) => {
                    let _ = self.attach_overlay(key, overlay)?;
                }
            }
        }
        Ok(())
    }

    /// Prefetches uncached corridor cells `(cx, cy)` (at 1/32° resolution) across up to 4 worker
    /// threads before Stage 2 runs, accelerating cold and first-hit long routes with deterministic
    /// attachment order. Warm queries (0 uncached tiles) return immediately with zero thread spawns.
    pub fn prefetch_corridor_parallel(
        &mut self,
        corridor: &rustc_hash::FxHashSet<(i32, i32)>,
    ) -> Result<(), MapAccessError> {
        const CORRIDOR_CELL_SIZE: i32 = 1_000_000 / 32;
        if corridor.len() < 4 {
            return Ok(());
        }
        let mut keys: Vec<TileKey> = Vec::new();
        for &(cx, cy) in corridor {
            let ilon = (cx * CORRIDOR_CELL_SIZE + CORRIDOR_CELL_SIZE / 2).rem_euclid(360_000_000);
            let ilat = (cy * CORRIDOR_CELL_SIZE + CORRIDOR_CELL_SIZE / 2).clamp(0, 179_999_999);
            let lon_degree = ilon / 1_000_000;
            let lat_degree = ilat / 1_000_000;
            let Some((divisor, _)) = self.store.rd5().divisor_for(lon_degree, lat_degree)? else {
                continue;
            };
            let cell_size = 1_000_000 / divisor;
            let lon_idx = ilon / cell_size;
            let lat_idx = ilat / cell_size;
            let sub_idx = ((lat_idx - divisor * lat_degree) * divisor
                + (lon_idx - divisor * lon_degree)) as u16;
            let key = TileKey {
                lon_degree,
                lat_degree,
                sub_idx,
            };
            if !self.tile_by_key.contains_key(&key)
                && !self.empty_tiles.contains(&key)
                && !self.store.contains_overlay(self.profile_cache_id, key)
            {
                keys.push(key);
            }
        }
        if keys.len() < 4 {
            return Ok(());
        }
        keys.sort_unstable_by_key(|k| (k.lon_degree, k.lat_degree, k.sub_idx));
        keys.dedup();
        if keys.len() < 4 {
            return Ok(());
        }

        let store = self.store;
        let profile_cache_id = self.profile_cache_id;
        let profile = self.profile;
        let max_workers = keys.len().min(4);
        let chunk_size = keys.len().div_ceil(max_workers);
        let mut loaded: Vec<(TileKey, Result<TileLoadResult, MapAccessError>)> =
            Vec::with_capacity(keys.len());

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(max_workers);
            let mut inline_chunks: Vec<&[TileKey]> = Vec::new();
            for chunk in keys.chunks(chunk_size) {
                match std::thread::Builder::new().spawn_scoped(s, move || {
                    let mut io_buf = Vec::with_capacity(65536);
                    let mut eval_scratch = profile.new_scratch();
                    let mut out = Vec::with_capacity(chunk.len());
                    for &key in chunk {
                        let res = store.load_overlay(
                            profile_cache_id,
                            profile,
                            key.lon_degree,
                            key.lat_degree,
                            key.sub_idx,
                            &mut io_buf,
                            &mut eval_scratch,
                        );
                        out.push((key, res));
                    }
                    out
                }) {
                    Ok(h) => handles.push(h),
                    Err(_) => inline_chunks.push(chunk),
                }
            }
            if !inline_chunks.is_empty() {
                let mut io_buf = Vec::with_capacity(65536);
                let mut eval_scratch = profile.new_scratch();
                for chunk in inline_chunks {
                    for &key in chunk {
                        let res = store.load_overlay(
                            profile_cache_id,
                            profile,
                            key.lon_degree,
                            key.lat_degree,
                            key.sub_idx,
                            &mut io_buf,
                            &mut eval_scratch,
                        );
                        loaded.push((key, res));
                    }
                }
            }
            for h in handles {
                if let Ok(part) = h.join() {
                    loaded.extend(part);
                }
            }
        });
        for (key, res) in loaded {
            match res? {
                TileLoadResult::MissingFile { filename } => {
                    if self.first_file_access_name.is_none() {
                        self.first_file_access_name = Some(filename);
                        self.first_file_access_failed = true;
                    }
                    self.empty_tiles.insert(key);
                }
                TileLoadResult::EmptyTile => {
                    self.empty_tiles.insert(key);
                }
                TileLoadResult::Loaded(overlay) => {
                    let _ = self.attach_overlay(key, overlay)?;
                }
            }
        }
        Ok(())
    }

    /// Ensures every non-empty tile intersecting `corridor` is loaded and woven into this
    /// `QueryGraph` (decoding uncached tiles in parallel first, then attaching warm cached tiles
    /// directly). Returns `Ok(true)` if all loaded tiles use standard `divisor == 32` so Stage 2
    /// can run lock-free against `&QueryGraph` without lazy boundary expansion.
    pub fn attach_corridor(
        &mut self,
        corridor: &rustc_hash::FxHashSet<(i32, i32)>,
        io_buf: &mut Vec<u8>,
        eval_scratch: &mut EvalScratch,
    ) -> Result<bool, MapAccessError> {
        const CORRIDOR_CELL_SIZE: i32 = 1_000_000 / 32;
        self.prefetch_corridor_parallel(corridor)?;
        let mut cells: Vec<(i32, i32)> = corridor.iter().copied().collect();
        cells.sort_unstable();
        for (cx, cy) in cells {
            let ilon = (cx * CORRIDOR_CELL_SIZE + CORRIDOR_CELL_SIZE / 2).rem_euclid(360_000_000);
            let ilat = (cy * CORRIDOR_CELL_SIZE + CORRIDOR_CELL_SIZE / 2).clamp(0, 179_999_999);
            let _ = self.ensure_tile_for(ilon, ilat, io_buf, eval_scratch)?;
        }
        Ok(self.tiles.iter().all(|t| t.overlay.raw.divisor == 32))
    }

    #[inline]
    pub fn clear_airdist_cache(&mut self) {}

    #[inline]
    pub fn airdist_to(&self, coord: RawCoord, end_cp: RawCoord) -> i32 {
        distance(coord.ilon, coord.ilat, end_cp.ilon, end_cp.ilat)
            .round()
            .max(1.0) as i32
    }

    #[inline]
    pub fn node(&self, id: PackNode) -> &RawNode {
        &self.tiles[id.tile_slot()].overlay.raw.nodes[id.local_idx()]
    }

    #[inline]
    pub fn tile(&self, slot: usize) -> &LoadedTile {
        &self.tiles[slot]
    }

    #[inline]
    pub fn ext_adj_for(&self, id: PackNode) -> &[u32] {
        self.ext_adj.get(&id).map_or(&[], SmallVec::as_slice)
    }

    #[inline]
    pub fn elevation_type(&self, ilon: i32, ilat: i32) -> u8 {
        self.store.elevation_type(ilon, ilat)
    }

    #[inline]
    pub fn link_info(&self, owner_tile: u16, raw_link_idx: u32) -> (&ProfileOverlay, &RawLink, &BiWayProps) {
        let ov = &self.tiles[owner_tile as usize].overlay;
        let link = &ov.raw.links[raw_link_idx as usize];
        let wp = ov.way_props_for_tag(link.way_tag_id);
        (ov, link, wp)
    }

    #[inline]
    pub fn transfer_points(&self, owner_tile: u16, raw_link_idx: u32) -> &[TransferPoint] {
        let raw = &self.tiles[owner_tile as usize].overlay.raw;
        raw.link_transfer_points(&raw.links[raw_link_idx as usize])
    }

    /// Ensures the tile containing `(ilon, ilat)` is loaded and woven into this `QueryGraph`.
    /// Returns `Ok(Some(tile_slot))` if a non-empty tile exists, or `Ok(None)` if empty/missing.
    pub fn ensure_tile_for(
        &mut self,
        ilon: i32,
        ilat: i32,
        io_buf: &mut Vec<u8>,
        eval_scratch: &mut EvalScratch,
    ) -> Result<Option<u16>, MapAccessError> {
        let ilon = ilon.rem_euclid(360_000_000);
        let ilat = ilat.clamp(0, 179_999_999);
        let lon_degree = ilon / 1_000_000;
        let lat_degree = ilat / 1_000_000;

        let Some((divisor, _elev_type)) = self.store.rd5().divisor_for(lon_degree, lat_degree)? else {
            if self.first_file_access_name.is_none() {
                let base = brouter_mapaccess::segment_base_name(lon_degree, lat_degree);
                self.first_file_access_name = Some(format!("{base}.rd5"));
                self.first_file_access_failed = true;
            }
            return Ok(None);
        };
        if self.first_file_access_name.is_none() {
            let base = brouter_mapaccess::segment_base_name(lon_degree, lat_degree);
            self.first_file_access_name = Some(format!("{base}.rd5"));
            self.first_file_access_failed = false;
        }

        let cell_size = 1_000_000 / divisor;
        let lon_idx = ilon / cell_size;
        let lat_idx = ilat / cell_size;
        let sub_idx = ((lat_idx - divisor * lat_degree) * divisor
            + (lon_idx - divisor * lon_degree)) as u16;
        let key = TileKey {
            lon_degree,
            lat_degree,
            sub_idx,
        };

        if let Some(&slot) = self.tile_by_key.get(&key) {
            return Ok(Some(slot));
        }
        if self.empty_tiles.contains(&key) {
            return Ok(None);
        }

        match self.store.load_overlay(
            self.profile_cache_id,
            self.profile,
            lon_degree,
            lat_degree,
            sub_idx,
            io_buf,
            eval_scratch,
        )? {
            TileLoadResult::MissingFile { filename } => {
                if self.first_file_access_name.is_none() {
                    self.first_file_access_name = Some(filename);
                    self.first_file_access_failed = true;
                }
                self.empty_tiles.insert(key);
                Ok(None)
            }
            TileLoadResult::EmptyTile => {
                self.empty_tiles.insert(key);
                Ok(None)
            }
            TileLoadResult::Loaded(overlay) => {
                let slot = self.attach_overlay(key, overlay)?;
                Ok(Some(slot))
            }
        }
    }

    fn attach_overlay(
        &mut self,
        key: TileKey,
        overlay: Arc<ProfileOverlay>,
    ) -> Result<u16, MapAccessError> {
        if self.tiles.len() >= PackNode::MAX_TILES {
            return Err(MapAccessError::CorruptFile {
                file: "query-graph".into(),
                detail: "exceeded maximum tile slots (16383)".into(),
            });
        }
        if overlay.raw.nodes.len() > PackNode::MAX_LOCAL_NODES {
            return Err(MapAccessError::CorruptFile {
                file: "query-graph".into(),
                detail: format!(
                    "tile node count {} exceeds PackNode capacity",
                    overlay.raw.nodes.len()
                ),
            });
        }

        let slot = self.tiles.len() as u16;
        let base_dir_arc = self.next_dir_arc;
        self.next_dir_arc = self
            .next_dir_arc
            .checked_add(overlay.num_internal_edges.saturating_mul(2))
            .ok_or_else(|| MapAccessError::CorruptFile {
                file: "query-graph".into(),
                detail: "directed arc ID overflow".into(),
            })?;

        self.tiles.push(LoadedTile {
            overlay: Arc::clone(&overlay),
            base_dir_arc,
        });
        self.tile_by_key.insert(key, slot);

        // Weave ONLY the external/boundary links (~2% of edges) into `ext_edges`
        let raw = &overlay.raw;
        for &raw_link_idx in overlay.ext_link_indices.iter() {
            let link = &raw.links[raw_link_idx as usize];
            let u = PackNode::new(slot, link.n1);
            let u_coord = raw.nodes[link.n1 as usize].coord;
            let other_coord = raw.ext_coords[link.n2 as usize];
            if u_coord == other_coord {
                continue;
            }
            let u_id64 = u_coord.pack_id();
            let other_id64 = other_coord.pack_id();

            if !link.is_reverse() {
                // Forward external link: u_coord -> other_coord
                let bkey = (u_id64, other_id64);
                let mut completed_idx: Option<u32> = None;
                if let Some(list) = self.boundary_index.get(&bkey) {
                    for &eidx in list {
                        if self.ext_edges[eidx as usize].owner_tile == u16::MAX {
                            completed_idx = Some(eidx);
                            break;
                        }
                    }
                }
                if let Some(eidx) = completed_idx {
                    let e = &mut self.ext_edges[eidx as usize];
                    e.n1 = u;
                    e.owner_tile = slot;
                    e.owner_raw_link = raw_link_idx;
                    self.ext_adj.entry(u).or_default().push(eidx);
                } else {
                    let n2 = self
                        .find_loaded_node(other_coord)
                        .unwrap_or(PackNode::NONE);
                    let dir_arc_base = self.next_dir_arc;
                    self.next_dir_arc += 2;
                    let eidx = self.ext_edges.len() as u32;
                    self.ext_edges.push(ExtEdge {
                        n1: u,
                        n1_coord: u_coord,
                        n2,
                        n2_coord: other_coord,
                        owner_tile: slot,
                        owner_raw_link: raw_link_idx,
                        dir_arc_base,
                        cached_dist: 0,
                    });
                    self.ext_by_dir_arc.insert(dir_arc_base, eidx);
                    self.ext_adj.entry(u).or_default().push(eidx);
                    if !n2.is_none() {
                        self.ext_adj.entry(n2).or_default().push(eidx);
                    }
                    self.boundary_index.entry(bkey).or_default().push(eidx);
                }
            } else {
                // Reverse external stub: forward is other_coord -> u_coord
                let bkey = (other_id64, u_id64);
                let mut matched_existing = false;
                if let Some(list) = self.boundary_index.get(&bkey) {
                    // First pass: always bind an incomplete forward edge before checking
                    // already-attached parallel edges so parallel cross-tile roads are preserved
                    // regardless of tile load order.
                    for &eidx in list {
                        let e = &mut self.ext_edges[eidx as usize];
                        if e.n2.is_none() {
                            e.n2 = u;
                            self.ext_adj.entry(u).or_default().push(eidx);
                            matched_existing = true;
                            break;
                        }
                    }
                    if !matched_existing {
                        for &eidx in list {
                            let e = &self.ext_edges[eidx as usize];
                            if e.n2.0 == u.0 && e.owner_tile != u16::MAX {
                                matched_existing = true;
                                break;
                            }
                        }
                    }
                }
                if !matched_existing {
                    let n1 = self
                        .find_loaded_node(other_coord)
                        .unwrap_or(PackNode::NONE);
                    let dir_arc_base = self.next_dir_arc;
                    self.next_dir_arc += 2;
                    let eidx = self.ext_edges.len() as u32;
                    self.ext_edges.push(ExtEdge {
                        n1,
                        n1_coord: other_coord,
                        n2: u,
                        n2_coord: u_coord,
                        owner_tile: u16::MAX,
                        owner_raw_link: u32::MAX,
                        dir_arc_base,
                        cached_dist: 0,
                    });
                    self.ext_by_dir_arc.insert(dir_arc_base, eidx);
                    self.ext_adj.entry(u).or_default().push(eidx);
                    self.boundary_index.entry(bkey).or_default().push(eidx);
                }
            }
        }

        Ok(slot)
    }

    /// Looks up a coordinate in already-loaded tiles using O(log N) Morton binary search.
    pub fn find_loaded_node(&self, coord: RawCoord) -> Option<PackNode> {
        let ilon = coord.ilon.rem_euclid(360_000_000);
        let ilat = coord.ilat.clamp(0, 179_999_999);
        let lon_degree = ilon / 1_000_000;
        let lat_degree = ilat / 1_000_000;
        // Fast path: divisor 32 (standard RD5); fallback check 80 if not found
        for divisor in [32i32, 80i32] {
            let cell_size = 1_000_000 / divisor;
            let lon_idx = ilon / cell_size;
            let lat_idx = ilat / cell_size;
            let sub_idx = ((lat_idx - divisor * lat_degree) * divisor
                + (lon_idx - divisor * lon_degree)) as u16;
            let key = TileKey {
                lon_degree,
                lat_degree,
                sub_idx,
            };
            if let Some(&slot) = self.tile_by_key.get(&key) {
                let raw = &self.tiles[slot as usize].overlay.raw;
                if let Some(local) = raw.find_local_node(coord) {
                    return Some(PackNode::new(slot, local));
                }
                return None;
            }
        }
        None
    }

    /// Ensures the tile containing `coord` is loaded and resolves its `PackNode`, plus expands
    /// its immediate external neighbors (matching `NodesCache::get_start_node`).
    pub fn get_start_node(
        &mut self,
        coord: RawCoord,
        io_buf: &mut Vec<u8>,
        eval_scratch: &mut EvalScratch,
    ) -> Result<Option<PackNode>, MapAccessError> {
        let Some(slot) = self.ensure_tile_for(coord.ilon, coord.ilat, io_buf, eval_scratch)? else {
            return Ok(None);
        };
        let Some(local) = self.tiles[slot as usize].overlay.raw.find_local_node(coord) else {
            return Ok(None);
        };
        let nid = PackNode::new(slot, local);
        self.expand_boundary_neighbors(nid, io_buf, eval_scratch)?;
        Ok(Some(nid))
    }

    /// Ensures all external neighbors of `node` (optionally restricted to `allowed_tiles`
    /// `(lon_idx, lat_idx)` pairs) have their tiles loaded.
    #[inline]
    pub fn expand_boundary_neighbors_filtered(
        &mut self,
        node: PackNode,
        allowed_tiles: Option<&FxHashSet<(i32, i32)>>,
        io_buf: &mut Vec<u8>,
        eval_scratch: &mut EvalScratch,
    ) -> Result<(), MapAccessError> {
        if !self.tiles[node.tile_slot()]
            .overlay
            .node_has_ext_links(node.local_idx())
        {
            return Ok(());
        }
        self.expand_boundary_neighbors_slow(node, allowed_tiles, io_buf, eval_scratch)
    }

    /// Ensures all external neighbors of `node` have their tiles loaded.
    /// Zero-cost fast path (`return Ok(())` in 2 cycles) for 98%+ interior nodes!
    #[inline]
    pub fn expand_boundary_neighbors(
        &mut self,
        node: PackNode,
        io_buf: &mut Vec<u8>,
        eval_scratch: &mut EvalScratch,
    ) -> Result<(), MapAccessError> {
        self.expand_boundary_neighbors_filtered(node, None, io_buf, eval_scratch)
    }

    #[cold]
    fn expand_boundary_neighbors_slow(
        &mut self,
        node: PackNode,
        allowed_tiles: Option<&FxHashSet<(i32, i32)>>,
        io_buf: &mut Vec<u8>,
        eval_scratch: &mut EvalScratch,
    ) -> Result<(), MapAccessError> {
        let Some(eidxs) = self.ext_adj.get(&node) else {
            return Ok(());
        };
        const CORRIDOR_CELL_SIZE: i32 = 1_000_000 / 32;
        let mut to_load: SmallVec<[RawCoord; 4]> = SmallVec::new();
        for &eidx in eidxs {
            let e = self.ext_edges[eidx as usize];
            if !e.is_complete() {
                let c = e.target_coord(node);
                if let Some(allowed) = allowed_tiles {
                    let ilon = c.ilon.rem_euclid(360_000_000);
                    let ilat = c.ilat.clamp(0, 179_999_999);
                    if !allowed.contains(&(ilon / CORRIDOR_CELL_SIZE, ilat / CORRIDOR_CELL_SIZE)) {
                        continue;
                    }
                }
                to_load.push(c);
            }
        }
        for c in to_load {
            let _ = self.ensure_tile_for(c.ilon, c.ilat, io_buf, eval_scratch)?;
        }
        Ok(())
    }

    /// Resolves a `(source, dir_arc)` pair back to its `ResolvedArc` (used by detail replay).
    pub fn resolve_arc(&self, source: PackNode, dir_arc: u32) -> Option<ResolvedArc> {
        let slot = source.tile_slot();
        let tile = &self.tiles[slot];
        let base = tile.base_dir_arc;
        let end = base + tile.overlay.num_internal_edges * 2;
        if dir_arc >= base && dir_arc < end {
            let rel = dir_arc - base;
            let edge_id = rel >> 1;
            let is_reverse = (rel & 1) != 0;
            for entry in tile.overlay.internal_adj(source.local_idx()) {
                if entry.edge_id == edge_id && entry.is_reverse() == is_reverse {
                    return Some(ResolvedArc {
                        source,
                        target: PackNode::new(slot as u16, entry.target_local),
                        dir_arc,
                        owner_tile: slot as u16,
                        raw_link_idx: entry.raw_link_idx,
                        internal_edge_id: Some(edge_id),
                        ext_edge_idx: u32::MAX,
                        is_reverse,
                    });
                }
            }
        }
        if let Some(&eidx) = self.ext_by_dir_arc.get(&(dir_arc & !1)) {
            let e = self.ext_edges[eidx as usize];
            if e.is_complete() {
                let is_reverse = e.is_reverse(source);
                return Some(ResolvedArc {
                    source,
                    target: e.target(source),
                    dir_arc,
                    owner_tile: e.owner_tile,
                    raw_link_idx: e.owner_raw_link,
                    internal_edge_id: None,
                    ext_edge_idx: eidx,
                    is_reverse,
                });
            }
        }
        None
    }

    /// Cached straight-edge distance for an external edge.
    #[inline]
    pub fn ext_edge_straight_dist(&mut self, ext_edge_idx: u32) -> i32 {
        let e = &mut self.ext_edges[ext_edge_idx as usize];
        if e.cached_dist != 0 {
            return e.cached_dist;
        }
        let d = distance(e.n1_coord.ilon, e.n1_coord.ilat, e.n2_coord.ilon, e.n2_coord.ilat)
            .round()
            .max(1.0) as i32;
        e.cached_dist = d;
        d
    }
}
