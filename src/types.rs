//! Shared compact data types for `brouter-fast`.

use brouter_codec::AccessType;
use brouter_mapaccess::TurnRestriction;
use brouter_util::RawCoord;

/// Canonical identifier for a 1/32° (or 1/80°) micro-tile inside a 1°×1° degree square.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileKey {
    pub lon_degree: i32,
    pub lat_degree: i32,
    pub sub_idx: u16,
}

/// Decoded `(lookup_name_idx, rotated_lookup_value)` pair from a `.rd5` Huffman leaf.
///
/// `key` is `>= 1` (slot 0 is reserved for `reversedirection` / `nodeaccessgranted`).
/// `val` already has BRouter's rotation applied (`7 -> 1`, `0..7 -> dd + 2`, `>=8 -> dd + 1`),
/// while table-length clamping (`d >= values[key].len() && d < 1000 => 1`) is applied against
/// the active `LookupTable` so `RawTile` stays independent of minor lookup versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct TagPair {
    pub key: u16,
    pub val: i32,
}

/// Range into a flat `TagPair` pool (`start..start + len`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TagSliceRef {
    pub start: u32,
    pub len: u16,
}

/// Compact profile-independent node record in a `RawTile` (20 bytes, `Copy`).
#[derive(Debug, Clone, Copy)]
pub struct RawNode {
    pub coord: RawCoord,
    pub tr_start: u32,
    pub selev: i16,
    /// Index into `RawTile::node_tag_slices` (`0` = empty/no tags).
    pub node_tag_id: u16,
    pub tr_len: u16,
    pub flags: u16,
}

impl RawNode {
    #[inline]
    pub const fn has_restrictions(self) -> bool {
        self.tr_len != 0
    }

    #[inline]
    pub const fn has_tags(self) -> bool {
        self.node_tag_id != 0
    }
}

/// Decoded intermediate geometry point along a link (12 bytes, `Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferPoint {
    pub coord: RawCoord,
    pub selev: i16,
    pub _pad: u16,
}

pub const LINK_FLAG_REVERSE: u8 = 1;
pub const LINK_FLAG_EXTERNAL: u8 = 2;

/// Compact profile-independent link record in a `RawTile` (20 bytes, `Copy`).
#[derive(Debug, Clone, Copy)]
pub struct RawLink {
    /// Local source node index (`0..nodes.len()`).
    pub n1: u32,
    /// If `!is_external()`, local target node index (`0..nodes.len()`).
    /// If `is_external()`, index into `RawTile::ext_coords`.
    pub n2: u32,
    /// Index into `RawTile::way_tag_slices` (`0` = empty/no tags).
    pub way_tag_id: u16,
    /// Number of intermediate `TransferPoint`s in `RawTile::transfer_points`.
    pub geom_len: u16,
    /// Starting offset in `RawTile::transfer_points`.
    pub geom_start: u32,
    /// Bitflags (`LINK_FLAG_REVERSE`, `LINK_FLAG_EXTERNAL`).
    pub flags: u8,
    pub _pad: [u8; 3],
}

impl RawLink {
    #[inline]
    pub const fn is_reverse(self) -> bool {
        (self.flags & LINK_FLAG_REVERSE) != 0
    }

    #[inline]
    pub const fn is_external(self) -> bool {
        (self.flags & LINK_FLAG_EXTERNAL) != 0
    }
}

/// Immutable, profile-independent decoded `.rd5` micro-tile.
///
/// Shared across all profiles, search passes, detail replay, and concurrent queries.
#[derive(Debug)]
pub struct RawTile {
    pub key: TileKey,
    pub lon_idx: i32,
    pub lat_idx: i32,
    pub divisor: i32,
    pub elevation_type: u8,
    /// Sorted 30-bit Morton IDs for O(log N) coordinate-to-local-node lookup without hashing.
    pub morton_ids: Box<[u32]>,
    /// Nodes in exact RD5 Morton-sorted decode order (parallel to `morton_ids`).
    pub nodes: Box<[RawNode]>,
    /// Links in exact RD5 decode order.
    pub links: Box<[RawLink]>,
    /// External target coordinates referenced by links with `LINK_FLAG_EXTERNAL`.
    pub ext_coords: Box<[RawCoord]>,
    /// Flat pool of decoded intermediate geometry points.
    pub transfer_points: Box<[TransferPoint]>,
    /// Flat pool of way tag pairs.
    pub way_tag_pairs: Box<[TagPair]>,
    /// Way tag leaf slices (`[0]` is always empty).
    pub way_tag_slices: Box<[TagSliceRef]>,
    /// Flat pool of node tag pairs.
    pub node_tag_pairs: Box<[TagPair]>,
    /// Node tag leaf slices (`[0]` is always empty).
    pub node_tag_slices: Box<[TagSliceRef]>,
    /// Turn restrictions referenced by `RawNode::tr_start..+tr_len`.
    pub restrictions: Box<[TurnRestriction]>,
    /// Cached bit-exact CheapRuler meter scales for the 1 or 2 `100_000`-ilat buckets touched by this tile.
    pub scale_base_lat: i32,
    pub scale0: [f64; 2],
    pub scale1: [f64; 2],
    /// Approximate heap footprint in bytes for LRU cache accounting.
    pub approx_bytes: usize,
}

impl RawTile {
    #[inline(always)]
    pub fn meter_scales(&self, ilat: i32) -> [f64; 2] {
        let d = ilat.wrapping_sub(self.scale_base_lat) as u32;
        if d < 100_000 {
            self.scale0
        } else if d < 200_000 {
            self.scale1
        } else {
            brouter_util::lon_lat_to_meter_scales(ilat)
        }
    }

    #[inline(always)]
    pub fn distance_rounded(&self, lon1: i32, lat1: i32, lon2: i32, lat2: i32) -> i32 {
        let [kx, ky] = self.meter_scales((lat1 + lat2) >> 1);
        let dlon = f64::from(lon1 - lon2) * kx;
        let dlat = f64::from(lat1 - lat2) * ky;
        (dlat * dlat + dlon * dlon).sqrt().round().max(1.0) as i32
    }

    #[inline]
    pub fn way_tags(&self, tag_id: u16) -> &[TagPair] {
        let s = self.way_tag_slices[tag_id as usize];
        let start = s.start as usize;
        &self.way_tag_pairs[start..start + s.len as usize]
    }

    #[inline]
    pub fn node_tags(&self, tag_id: u16) -> &[TagPair] {
        let s = self.node_tag_slices[tag_id as usize];
        let start = s.start as usize;
        &self.node_tag_pairs[start..start + s.len as usize]
    }

    #[inline]
    pub fn link_transfer_points(&self, link: &RawLink) -> &[TransferPoint] {
        if link.geom_len == 0 {
            &[]
        } else {
            let start = link.geom_start as usize;
            &self.transfer_points[start..start + link.geom_len as usize]
        }
    }

    #[inline]
    pub fn node_restrictions(&self, node: &RawNode) -> &[TurnRestriction] {
        if node.tr_len == 0 {
            &[]
        } else {
            let start = node.tr_start as usize;
            &self.restrictions[start..start + node.tr_len as usize]
        }
    }

    /// Computes the 30-bit Morton code for `coord` within this tile, if inside bounds,
    /// and binary-searches `self.morton_ids` to find the local node index.
    #[inline]
    pub fn find_local_node(&self, coord: RawCoord) -> Option<u32> {
        let cell_size = 1_000_000 / self.divisor;
        let dlon = coord.ilon - self.lon_idx * cell_size;
        let dlat = coord.ilat - self.lat_idx * cell_size;
        if dlon < 0 || dlat < 0 || dlon >= 0x8000 || dlat >= 0x8000 {
            return None;
        }
        let id32 = pack_morton(dlon as u32, dlat as u32);
        self.morton_ids.binary_search(&id32).ok().map(|i| i as u32)
    }
}

/// Packs 15-bit `(dlon, dlat)` into BRouter's 30-bit interleaved Morton ID.
#[inline]
pub const fn pack_morton(dlon: u32, dlat: u32) -> u32 {
    #[inline]
    const fn part1by1(mut x: u32) -> u32 {
        x &= 0x0000_7fff;
        x = (x | (x << 8)) & 0x00ff_00ff;
        x = (x | (x << 4)) & 0x0f0f_0f0f;
        x = (x | (x << 2)) & 0x3333_3333;
        x = (x | (x << 1)) & 0x5555_5555;
        x
    }
    part1by1(dlon) | (part1by1(dlat) << 1)
}

/// Unpacks BRouter's 30-bit interleaved Morton ID into `(dlon, dlat)` in O(1) bit ops (no loop).
#[inline]
pub const fn unpack_morton(id32: u32) -> (i32, i32) {
    #[inline]
    const fn compact1by1(mut x: u32) -> u32 {
        x &= 0x5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333;
        x = (x | (x >> 2)) & 0x0f0f_0f0f;
        x = (x | (x >> 4)) & 0x00ff_00ff;
        x = (x | (x >> 8)) & 0x0000_7fff;
        x
    }
    (compact1by1(id32) as i32, compact1by1(id32 >> 1) as i32)
}

pub const WAY_FLAG_NODE_ACCESS_GRANTED: u8 = 1;
pub const WAY_FLAG_IS_TRAFFIC_BACKBONE: u8 = 2;
pub const WAY_FLAG_DESTINATION_ONLY: u8 = 4;

/// Precomputed per-direction way properties evaluated from `---context:way`.
///
/// Precomputes StdModel divisors and cutoffs once per unique tag set instead of per section.
#[derive(Debug, Clone, Copy, Default)]
pub struct DirWayProps {
    pub cost_factor: f32,
    /// Already resolved: `if uphill_cost_factor == 0.0 { cost_factor } else { uphill_cost_factor }`.
    pub eff_uphill_cf: f32,
    /// Already resolved: `if downhill_cost_factor == 0.0 { cost_factor } else { downhill_cost_factor }`.
    pub eff_downhill_cf: f32,
    pub turn_cost: f32,
    pub initial_cost: f32,
    pub initial_classifier: f32,
    pub priority_classifier: i32,
    pub classifier_mask: i32,
    pub max_speed: f32,
    pub min_speed: f32,
    pub max_speed_explicit: f32,
    // Precomputed StdModel hysteresis parameters
    pub uphill_cutoff_10k: f32,
    pub downhill_cutoff_10k: f32,
    pub uphill_max_slope_10k: f32,
    pub downhill_max_slope_10k: f32,
    pub uphill_cost_div: i32,
    pub downhill_cost_div: i32,
    pub uphill_max_slope_div: i32,
    pub downhill_max_slope_div: i32,
    pub flags: u8,
}

impl DirWayProps {
    #[inline]
    pub const fn node_access_granted(self) -> bool {
        (self.flags & WAY_FLAG_NODE_ACCESS_GRANTED) != 0
    }

    #[inline]
    pub const fn is_traffic_backbone(self) -> bool {
        (self.flags & WAY_FLAG_IS_TRAFFIC_BACKBONE) != 0
    }

    #[inline]
    pub const fn is_destination_only(self) -> bool {
        (self.flags & WAY_FLAG_DESTINATION_ONLY) != 0
    }

    #[inline]
    pub const fn has_elevation_cost(self) -> bool {
        self.uphill_cost_div > 0
            || self.downhill_cost_div > 0
            || self.uphill_max_slope_div > 0
            || self.downhill_max_slope_div > 0
    }
}

/// Sentinel indicating no foreign way outputs are stored for this entry.
pub const NO_FOREIGN_OUTPUTS: u32 = u32::MAX;

/// Precomputed bidirectional way properties for one unique way tag set in a tile/profile.
#[derive(Debug, Clone, Copy)]
pub struct BiWayProps {
    pub fwd: DirWayProps,
    pub rev: DirWayProps,
    pub access_type: AccessType,
    pub allow_start_way: bool,
    pub fwd_foreign_off: u32,
    pub rev_foreign_off: u32,
}

impl Default for BiWayProps {
    fn default() -> Self {
        Self {
            fwd: DirWayProps::default(),
            rev: DirWayProps::default(),
            access_type: AccessType::Forbidden,
            allow_start_way: false,
            fwd_foreign_off: NO_FOREIGN_OUTPUTS,
            rev_foreign_off: NO_FOREIGN_OUTPUTS,
        }
    }
}

/// Precomputed node evaluation result (`---context:node`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NodeEvalResult {
    pub initial_cost: f32,
    pub max_speed: f32,
    /// Pre-parsed `estimated_crossing_class` (`1..=6`, or `0` if absent/invalid).
    pub crossing_class: u8,
}

/// Search policy governing high-speed bidirectional search vs. exact legacy Pass-2 queue order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchPolicy {
    /// Default high-speed mode: uses Bidirectional A* (with bounded heuristic scaling and
    /// two-stage corridor refinement on legs >= 25 km), plus linear O(path_len) detail replay.
    #[default]
    Fast,
    /// Exact legacy BRouter 2-pass queue policy (`pass2_coefficient` verbatim, e.g. `0.0`),
    /// still benefiting from all decoder, CSR, precomputed-property, and replay optimizations.
    ExactCompat,
}

/// Per-query execution telemetry (stage timings, settled pops, tile counts, and arc count).
#[derive(Debug, Clone, Copy, Default)]
pub struct RouteTelemetry {
    pub match_ms: f64,
    pub s1_ms: f64,
    pub s1_pops: usize,
    pub s1_tiles: usize,
    pub s2_ms: f64,
    pub s2_pops: usize,
    pub s2_tiles: usize,
    pub replay_ms: f64,
    pub format_ms: f64,
    pub total_tiles: usize,
    pub total_arcs: usize,
}

impl RouteTelemetry {
    #[inline]
    pub fn total_pops(&self) -> usize {
        self.s1_pops + self.s2_pops
    }

    #[inline]
    pub fn search_ms(&self) -> f64 {
        self.s1_ms + self.s2_ms
    }

    #[inline]
    pub fn ns_per_pop(&self) -> f64 {
        let pops = self.total_pops();
        if pops == 0 {
            0.0
        } else {
            (self.search_ms() * 1_000_000.0) / pops as f64
        }
    }
}
