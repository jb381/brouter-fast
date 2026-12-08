//! Compact `Copy` search states (<= 48 bytes) and generation-stamped reusable scratch arenas.

use crate::search::heap::FourAryHeap;

pub const NO_HOLDER: u32 = u32::MAX;
pub const NO_PARENT: u32 = u32::MAX;
pub const NO_NODE: u32 = u32::MAX;
pub const NO_ARC: u32 = u32::MAX;

pub const PATH_START_BIT: u8 = 1;
pub const CAN_LEAVE_DESTINATION_BIT: u8 = 2;
pub const IS_ON_DESTINATION_BIT: u8 = 4;
pub const HAD_DESTINATION_START_BIT: u8 = 8;
pub const SNAPPED_ENDPOINT_BIT: u8 = 16;

/// Packed `(tile_slot: 14 bits, local_idx: 18 bits)` node identifier.
/// Supports up to 16,383 tiles × 262,144 nodes per tile in a single `u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PackNode(pub u32);

impl PackNode {
    pub const NONE: Self = Self(u32::MAX);
    pub const LOCAL_BITS: u32 = 18;
    pub const LOCAL_MASK: u32 = (1 << Self::LOCAL_BITS) - 1;
    pub const MAX_TILES: usize = 16_383;
    pub const MAX_LOCAL_NODES: usize = 1 << Self::LOCAL_BITS;

    #[inline]
    pub const fn new(tile_slot: u16, local_idx: u32) -> Self {
        Self(((tile_slot as u32) << Self::LOCAL_BITS) | (local_idx & Self::LOCAL_MASK))
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    pub const fn tile_slot(self) -> usize {
        (self.0 >> Self::LOCAL_BITS) as usize
    }

    #[inline]
    pub const fn local_idx(self) -> usize {
        (self.0 & Self::LOCAL_MASK) as usize
    }
}

/// Compact `Copy` path state for `StdModel` Pass 1 / Pass 2 search (exact 64-byte cache line!).
#[derive(Debug, Clone, Copy)]
pub struct StdLabel {
    pub cost: i32,
    pub airdistance: i32,
    pub source_node: PackNode,
    pub target_node: PackNode,
    /// Dense directed arc index in `QueryGraph` (`arc ^ 1` is reverse).
    pub dir_arc: u32,
    pub parent_idx: u32,
    pub origin_lon: i32,
    pub origin_lat: i32,
    pub last_classifier: f32,
    pub last_initial_cost: f32,
    pub ehbd: i32,
    pub ehbu: i32,
    pub uphill_cost_div: i32,
    pub downhill_cost_div: i32,
    pub priority_classifier: i16,
    pub selev: i16,
    pub tree_depth: u8,
    pub bitfield: u8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<StdLabel>() == 64);

impl StdLabel {
    #[inline]
    pub const fn seed(target_node: PackNode, selev: i16) -> Self {
        Self {
            cost: 0,
            airdistance: 0,
            source_node: PackNode::NONE,
            target_node,
            dir_arc: NO_ARC,
            parent_idx: NO_PARENT,
            origin_lon: -1,
            origin_lat: -1,
            last_classifier: 0.0,
            last_initial_cost: 0.0,
            ehbd: 0,
            ehbu: 0,
            uphill_cost_div: 0,
            downhill_cost_div: 0,
            priority_classifier: 0,
            selev,
            tree_depth: 0,
            bitfield: PATH_START_BIT,
            _pad: [0; 2],
        }
    }

    #[inline]
    pub const fn get_bit(self, mask: u8) -> bool {
        (self.bitfield & mask) != 0
    }

    #[inline]
    pub fn set_bit(&mut self, mask: u8, val: bool) {
        if val {
            self.bitfield |= mask;
        } else {
            self.bitfield &= !mask;
        }
    }

    #[inline]
    pub const fn snapped_endpoint(self) -> bool {
        self.get_bit(SNAPPED_ENDPOINT_BIT)
    }

    #[inline]
    pub const fn did_enter_destination_area(self) -> bool {
        !self.get_bit(HAD_DESTINATION_START_BIT) && self.get_bit(IS_ON_DESTINATION_BIT)
    }

    #[inline]
    pub const fn elevation_correction(self) -> i32 {
        (if self.downhill_cost_div > 0 {
            self.ehbd / self.downhill_cost_div
        } else {
            0
        }) + (if self.uphill_cost_div > 0 {
            self.ehbu / self.uphill_cost_div
        } else {
            0
        })
    }

    /// Exact port of `StdPath.definitlyWorseThan`.
    #[inline]
    pub const fn definitely_worse_than(self, other: Self) -> bool {
        let mut c = other.cost;
        if other.downhill_cost_div > 0 {
            let delta = other.ehbd / other.downhill_cost_div
                - if self.downhill_cost_div > 0 {
                    self.ehbd / self.downhill_cost_div
                } else {
                    0
                };
            if delta > 0 {
                c += delta;
            }
        }
        if other.uphill_cost_div > 0 {
            let delta = other.ehbu / other.uphill_cost_div
                - if self.uphill_cost_div > 0 {
                    self.ehbu / self.uphill_cost_div
                } else {
                    0
                };
            if delta > 0 {
                c += delta;
            }
        }
        self.cost > c
    }
}

/// Compact `Copy` path state for `KinematicModel` / `KinematicNoCostModel` search (exact 64-byte cache line!).
#[derive(Debug, Clone, Copy)]
pub struct KinLabel {
    pub ekin: f64,
    pub cost: i32,
    pub airdistance: i32,
    pub source_node: PackNode,
    pub target_node: PackNode,
    pub dir_arc: u32,
    pub parent_idx: u32,
    pub origin_lon: i32,
    pub origin_lat: i32,
    pub last_classifier: f32,
    pub last_initial_cost: f32,
    pub floating_angle_left: f32,
    pub floating_angle_right: f32,
    pub priority_classifier: i16,
    pub selev: i16,
    pub tree_depth: u8,
    pub bitfield: u8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<KinLabel>() == 64);

impl KinLabel {
    #[inline]
    pub const fn seed(target_node: PackNode, selev: i16) -> Self {
        Self {
            ekin: 0.0,
            cost: 0,
            airdistance: 0,
            source_node: PackNode::NONE,
            target_node,
            dir_arc: NO_ARC,
            parent_idx: NO_PARENT,
            origin_lon: -1,
            origin_lat: -1,
            last_classifier: 0.0,
            last_initial_cost: 0.0,
            floating_angle_left: 0.0,
            floating_angle_right: 0.0,
            priority_classifier: 0,
            selev,
            tree_depth: 0,
            bitfield: PATH_START_BIT,
            _pad: [0; 2],
        }
    }

    #[inline]
    pub const fn get_bit(self, mask: u8) -> bool {
        (self.bitfield & mask) != 0
    }

    #[inline]
    pub fn set_bit(&mut self, mask: u8, val: bool) {
        if val {
            self.bitfield |= mask;
        } else {
            self.bitfield &= !mask;
        }
    }

    #[inline]
    pub const fn snapped_endpoint(self) -> bool {
        self.get_bit(SNAPPED_ENDPOINT_BIT)
    }

    #[inline]
    pub const fn did_enter_destination_area(self) -> bool {
        !self.get_bit(HAD_DESTINATION_START_BIT) && self.get_bit(IS_ON_DESTINATION_BIT)
    }

    #[inline]
    pub const fn definitely_worse_than(self, other: Self) -> bool {
        self.cost > other.cost + 100
    }
}

/// Cache-resident reusable per-pass search scratch space (1-bit closed bitset + single
/// `link_head` array with O(touched) dirty-entry reset — zero per-pass allocations).
#[derive(Debug)]
pub struct SearchScratch {
    pub std_labels: Vec<StdLabel>,
    pub kin_labels: Vec<KinLabel>,
    pub next_holder: Vec<u32>,
    /// Compact 4-byte `dir_arc` per label (16× denser than 64-byte labels — avoids RAM misses on stale pops!).
    pub label_dir_arc: Vec<u32>,
    /// Compact 4-byte fast-dominance key per label:
    /// bit 0 = `can_leave_destination`, bits 1..31 = `cost_threshold` (or `i32::MAX` when full label check needed).
    pub label_fast_dom: Vec<i32>,
    pub heap: FourAryHeap,
    /// Head pointer per directed arc (`NO_HOLDER` when empty).
    link_head: Vec<u32>,
    /// Indices into `link_head` dirtied during the current pass (cleared on `reset_pass`).
    dirty_heads: Vec<u32>,
    /// Compact 1-bit closed bitset (32x smaller than `Vec<u32>` — fits in L2 cache!).
    closed_words: Vec<u64>,
    /// Word indices into `closed_words` dirtied during the current pass.
    dirty_closed_words: Vec<u32>,
    pub holder_buf: Vec<u32>,
    pub pre_paths: Vec<brouter_core::model::PrePath>,
    /// Reusable raw sub-tile I/O buffer for cold tile reads.
    pub io_buf: Vec<u8>,
    /// Number of settled directed-arc pops in the most recent search pass (for telemetry).
    pub last_settled_pops: usize,
    /// Reusable peer scratch for bidirectional search (allocated lazily, reused across legs/queries).
    peer: Option<Box<SearchScratch>>,
}

/// Sentinel stored in `label_fast_dom` when elevation hysteresis requires inspecting the full 64-byte label.
pub const FAST_DOM_FALLBACK: i32 = i32::MAX;

#[inline(always)]
pub const fn pack_fast_dom(cost_limit: i32, can_leave_dest: bool) -> i32 {
    if cost_limit >= (i32::MAX >> 1) || cost_limit < 0 {
        FAST_DOM_FALLBACK
    } else {
        (cost_limit << 1) | (can_leave_dest as i32)
    }
}

impl Default for SearchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchScratch {
    pub fn new() -> Self {
        Self {
            std_labels: Vec::with_capacity(8192),
            kin_labels: Vec::with_capacity(1024),
            next_holder: Vec::with_capacity(8192),
            label_dir_arc: Vec::with_capacity(8192),
            label_fast_dom: Vec::with_capacity(8192),
            heap: FourAryHeap::with_capacity(8192),
            link_head: vec![NO_HOLDER; 16384],
            dirty_heads: Vec::with_capacity(8192),
            closed_words: vec![0u64; 16384 / 64],
            dirty_closed_words: Vec::with_capacity(4096),
            holder_buf: Vec::with_capacity(16),
            pre_paths: Vec::with_capacity(16),
            io_buf: Vec::with_capacity(65536),
            last_settled_pops: 0,
            peer: None,
        }
    }

    /// Takes (or lazily creates) the paired peer `SearchScratch` for bidirectional search.
    pub fn take_peer(&mut self) -> Box<SearchScratch> {
        self.peer
            .take()
            .unwrap_or_else(|| Box::new(SearchScratch::new()))
    }

    /// Returns the paired peer `SearchScratch` for reuse on subsequent legs/queries.
    pub fn put_peer(&mut self, peer: Box<SearchScratch>) {
        self.peer = Some(peer);
    }

    /// Trims oversized scratch buffers after a large query (keeping normal-route working sets hot)
    /// so long-lived server worker threads do not retain peak multi-hundred-MiB allocations.
    pub fn trim_after_query(&mut self) {
        const IDLE_LABELS: usize = 65_536;
        const IDLE_ARCS: usize = 131_072;

        self.std_labels.clear();
        self.kin_labels.clear();
        self.next_holder.clear();
        self.label_dir_arc.clear();
        self.label_fast_dom.clear();
        self.heap.clear();
        self.holder_buf.clear();
        self.pre_paths.clear();

        if self.std_labels.capacity() > IDLE_LABELS {
            self.std_labels.shrink_to(IDLE_LABELS);
        }
        if self.kin_labels.capacity() > IDLE_LABELS {
            self.kin_labels.shrink_to(IDLE_LABELS);
        }
        if self.next_holder.capacity() > IDLE_LABELS {
            self.next_holder.shrink_to(IDLE_LABELS);
        }
        if self.label_dir_arc.capacity() > IDLE_LABELS {
            self.label_dir_arc.shrink_to(IDLE_LABELS);
        }
        if self.label_fast_dom.capacity() > IDLE_LABELS {
            self.label_fast_dom.shrink_to(IDLE_LABELS);
        }
        self.heap.shrink_to(IDLE_LABELS);

        if self.dirty_heads.len() > self.link_head.len() / 4 {
            self.link_head.fill(NO_HOLDER);
        } else {
            for &idx in &self.dirty_heads {
                if (idx as usize) < self.link_head.len() {
                    self.link_head[idx as usize] = NO_HOLDER;
                }
            }
        }
        self.dirty_heads.clear();
        if self.dirty_heads.capacity() > IDLE_ARCS {
            self.dirty_heads.shrink_to(IDLE_ARCS);
        }

        if self.dirty_closed_words.len() > self.closed_words.len() / 4 {
            self.closed_words.fill(0);
        } else {
            for &w in &self.dirty_closed_words {
                if (w as usize) < self.closed_words.len() {
                    self.closed_words[w as usize] = 0;
                }
            }
        }
        self.dirty_closed_words.clear();

        if self.link_head.len() > IDLE_ARCS {
            self.link_head.truncate(IDLE_ARCS);
            self.link_head.shrink_to_fit();
            self.closed_words.truncate(IDLE_ARCS.div_ceil(64));
            self.closed_words.shrink_to_fit();
        }
        if let Some(peer) = self.peer.as_deref_mut() {
            peer.trim_after_query();
        }
    }

    /// Resets all search state in O(touched) time without zeroing untouched memory.
    pub fn reset_pass(&mut self, min_arcs: usize) {
        const MAX_RETAIN_LABELS: usize = 262_144;
        const MAX_RETAIN_ARCS: usize = 524_288;

        self.std_labels.clear();
        self.kin_labels.clear();
        self.next_holder.clear();
        self.label_dir_arc.clear();
        self.label_fast_dom.clear();
        self.heap.clear();
        self.holder_buf.clear();
        self.pre_paths.clear();
        self.last_settled_pops = 0;

        if self.std_labels.capacity() > MAX_RETAIN_LABELS {
            self.std_labels.shrink_to(MAX_RETAIN_LABELS / 2);
        }
        if self.kin_labels.capacity() > MAX_RETAIN_LABELS {
            self.kin_labels.shrink_to(MAX_RETAIN_LABELS / 2);
        }
        if self.next_holder.capacity() > MAX_RETAIN_LABELS {
            self.next_holder.shrink_to(MAX_RETAIN_LABELS / 2);
        }
        if self.label_dir_arc.capacity() > MAX_RETAIN_LABELS {
            self.label_dir_arc.shrink_to(MAX_RETAIN_LABELS / 2);
        }
        if self.label_fast_dom.capacity() > MAX_RETAIN_LABELS {
            self.label_fast_dom.shrink_to(MAX_RETAIN_LABELS / 2);
        }
        self.heap.shrink_to(MAX_RETAIN_LABELS / 2);

        if self.dirty_heads.len() > self.link_head.len() / 4 {
            self.link_head.fill(NO_HOLDER);
        } else {
            for &idx in &self.dirty_heads {
                self.link_head[idx as usize] = NO_HOLDER;
            }
        }
        self.dirty_heads.clear();
        if self.dirty_heads.capacity() > MAX_RETAIN_ARCS {
            self.dirty_heads.shrink_to(MAX_RETAIN_ARCS / 2);
        }

        if self.dirty_closed_words.len() > self.closed_words.len() / 4 {
            self.closed_words.fill(0);
        } else {
            for &w in &self.dirty_closed_words {
                self.closed_words[w as usize] = 0;
            }
        }
        self.dirty_closed_words.clear();

        if min_arcs > self.link_head.len() {
            let new_len = min_arcs.next_power_of_two().max(4096);
            self.link_head.resize(new_len, NO_HOLDER);
            self.closed_words.resize(new_len.div_ceil(64), 0);
        } else if self.link_head.len() > MAX_RETAIN_ARCS && min_arcs <= MAX_RETAIN_ARCS / 2 {
            let target = (MAX_RETAIN_ARCS / 2).max(min_arcs.next_power_of_two());
            self.link_head.truncate(target);
            self.link_head.shrink_to_fit();
            self.closed_words.truncate(target.div_ceil(64));
            self.closed_words.shrink_to_fit();
        }
    }

    #[inline]
    fn ensure_arc(&mut self, d_idx: usize) {
        if d_idx >= self.link_head.len() {
            let new_len = (d_idx + 1).next_power_of_two().max(4096);
            self.link_head.resize(new_len, NO_HOLDER);
            self.closed_words.resize(new_len.div_ceil(64), 0);
        }
    }

    #[inline]
    pub fn is_closed(&self, d_idx: usize) -> bool {
        let w = d_idx >> 6;
        w < self.closed_words.len() && ((self.closed_words[w] >> (d_idx & 63)) & 1) != 0
    }

    #[inline]
    pub fn mark_closed(&mut self, d_idx: usize) {
        self.ensure_arc(d_idx);
        let w = d_idx >> 6;
        if self.closed_words[w] == 0 {
            self.dirty_closed_words.push(w as u32);
        }
        self.closed_words[w] |= 1u64 << (d_idx & 63);
    }

    #[inline]
    pub fn link_head(&self, d_idx: usize) -> u32 {
        if d_idx < self.link_head.len() {
            self.link_head[d_idx]
        } else {
            NO_HOLDER
        }
    }

    #[inline]
    pub fn set_link_head(&mut self, d_idx: usize, head: u32) {
        self.ensure_arc(d_idx);
        if self.link_head[d_idx] == NO_HOLDER && head != NO_HOLDER {
            self.dirty_heads.push(d_idx as u32);
        }
        self.link_head[d_idx] = head;
    }

    #[inline]
    pub fn take_link_head(&mut self, d_idx: usize) -> u32 {
        if d_idx < self.link_head.len() {
            let h = self.link_head[d_idx];
            self.link_head[d_idx] = NO_HOLDER;
            h
        } else {
            NO_HOLDER
        }
    }
}
