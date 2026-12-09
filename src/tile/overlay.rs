//! Compact per-(tile, profile) compiled CSR adjacency overlay with deduplicated `WayProps`.

use std::sync::Arc;

use brouter_codec::AccessType;
use rustc_hash::FxHashMap;

use crate::profile::{CompiledFastProfile, EvalScratch};
use crate::types::{BiWayProps, NO_FOREIGN_OUTPUTS, NodeEvalResult, RawTile};

pub const ADJ_FLAG_REVERSE: u8 = 1;
pub const ADJ_FLAG_HAS_GEOM: u8 = 2;
/// Target node belongs to a peeled interior dead-end tree (no boundary links, no cycles).
pub const ADJ_FLAG_TARGET_DEAD_END: u8 = 4;
/// Target node has `eff_deg == 2` after dead-end peeling (`!dead_end`, `!has_ext`, 2 distinct live neighbors).
pub const ADJ_FLAG_TARGET_PASS_THROUGH: u8 = 8;
/// Target node also has raw `deg == 2` (no dead-end siblings — safe for `KinematicModel` `pre_paths`).
pub const ADJ_FLAG_TARGET_PURE_DEG2: u8 = 16;

/// Contiguous CSR adjacency entry for an internal active link (16 bytes, `Copy`).
#[derive(Debug, Clone, Copy)]
pub struct InternalAdjEntry {
    pub target_local: u32,
    /// Index into `RawTile::links`.
    pub raw_link_idx: u32,
    /// Dense internal active edge index `0..num_internal_edges`.
    /// Directed arc index is `tile.base_dir_arc + (edge_id << 1) + (flags & 1)`.
    pub edge_id: u32,
    /// Deduplicated index into `ProfileOverlay::unique_way_props` (L1-resident!).
    pub prop_idx: u16,
    /// Bit 0: `is_reverse`, Bit 1: `has_geom`, Bit 2: `target_dead_end`,
    /// Bit 3: `target_pass_through` (eff_deg==2), Bit 4: `target_pure_deg2` (raw_deg==2).
    pub flags: u8,
    /// Precomputed bit-exact rounded meter distance for straight edges (`!has_geom && d <= 255`);
    /// `0` means multi-section or `> 255 m` (compute on demand).
    pub fast_dist_m: u8,
}

impl InternalAdjEntry {
    #[inline]
    pub const fn is_reverse(self) -> bool {
        (self.flags & ADJ_FLAG_REVERSE) != 0
    }

    #[inline]
    pub const fn has_geom(self) -> bool {
        (self.flags & ADJ_FLAG_HAS_GEOM) != 0
    }

    #[inline]
    pub const fn target_is_dead_end(self) -> bool {
        (self.flags & ADJ_FLAG_TARGET_DEAD_END) != 0
    }

    #[inline]
    pub const fn target_is_pass_through(self) -> bool {
        (self.flags & ADJ_FLAG_TARGET_PASS_THROUGH) != 0
    }

    #[inline]
    pub const fn target_is_pure_deg2(self) -> bool {
        (self.flags & ADJ_FLAG_TARGET_PURE_DEG2) != 0
    }
}

/// Immutable per-(tile, profile) compiled overlay, ultra-compact and L1/L2 cache-friendly.
#[derive(Debug)]
pub struct ProfileOverlay {
    pub raw: Arc<RawTile>,
    /// Compact mapping `raw_way_tag_id -> index into unique_way_props` (2 bytes per raw leaf!).
    pub way_tag_to_prop: Box<[u16]>,
    /// Deduplicated bidirectional way properties for this tile (typically 30–300 entries, fits in L1!).
    pub unique_way_props: Box<[BiWayProps]>,
    /// Flat foreign way output values referenced by `BiWayProps::{fwd,rev}_foreign_off`.
    pub foreign_way_outputs: Box<[f32]>,
    /// Pre-evaluated node properties when `!profile.node_uses_foreign_way_vars()` (indexed by `node_tag_id`).
    pub node_props_no_nag: Box<[NodeEvalResult]>,
    pub node_props_nag: Box<[NodeEvalResult]>,
    /// Pre-parsed `estimated_crossing_class` (`0..=6`) indexed by `node_tag_id`.
    pub node_crossing_class: Box<[u8]>,
    /// CSR offsets per local node (`len == raw.nodes.len() + 1`).
    pub adj_offsets: Box<[u32]>,
    /// Contiguous CSR entries for all active (`AccessType::Normal`) internal links.
    pub adj_entries: Box<[InternalAdjEntry]>,
    /// Total number of active internal undirected edges (`dir_arcs = 2 * num_internal_edges`).
    pub num_internal_edges: u32,
    /// Indices into `raw.links` for active (`AccessType::Normal`) external links.
    pub ext_link_indices: Box<[u32]>,
    /// Bitset marking local nodes that have at least one active external link.
    pub node_has_ext: Box<[u64]>,
    /// Indices into `raw.links` with `AccessType::NoMatching` (only needed in detail/detour view).
    pub nomatch_link_indices: Box<[u32]>,
    /// Approximate heap footprint in bytes.
    pub approx_bytes: usize,
}

impl ProfileOverlay {
    /// Compiles a compact `ProfileOverlay` for `(raw, profile)` in a single pass.
    pub fn build(
        raw: Arc<RawTile>,
        profile: &CompiledFastProfile,
        scratch: &mut EvalScratch,
    ) -> Self {
        let n_way_tags = raw.way_tag_slices.len();
        let mut way_tag_to_prop = Vec::with_capacity(n_way_tags);
        let mut unique_way_props = Vec::with_capacity(256);
        let mut cid_to_local: FxHashMap<u32, u16> =
            FxHashMap::with_capacity_and_hasher(256, Default::default());
        let mut foreign_way_outputs = Vec::new();
        let uses_foreign = profile.node_uses_foreign_way_vars();

        // Slot 0 is always Forbidden/default
        unique_way_props.push(BiWayProps::default());
        way_tag_to_prop.push(0);

        for tid in 1..n_way_tags {
            let pairs = raw.way_tags(tid as u16);
            let (cid, bp) =
                profile.evaluate_way_tags_with_id(scratch, pairs, &mut foreign_way_outputs);
            let prop_idx = if bp.access_type == AccessType::Forbidden {
                0
            } else if cid != 0 && cid != u32::MAX && !uses_foreign {
                if let Some(&existing) = cid_to_local.get(&cid) {
                    existing
                } else {
                    let idx = unique_way_props.len() as u16;
                    unique_way_props.push(bp);
                    cid_to_local.insert(cid, idx);
                    idx
                }
            } else {
                let idx = unique_way_props.len() as u16;
                unique_way_props.push(bp);
                idx
            };
            way_tag_to_prop.push(prop_idx);
        }

        let n_node_tags = raw.node_tag_slices.len();
        let mut node_crossing_class = Vec::with_capacity(n_node_tags);
        node_crossing_class.push(0);
        for tid in 1..n_node_tags {
            let pairs = raw.node_tags(tid as u16);
            node_crossing_class.push(profile.crossing_class_for_node(pairs));
        }

        let (node_props_no_nag, node_props_nag) = if !uses_foreign {
            let mut no_nag = Vec::with_capacity(n_node_tags);
            let mut nag = Vec::with_capacity(n_node_tags);
            no_nag.push(NodeEvalResult::default());
            nag.push(NodeEvalResult::default());
            for (tid, &cc) in node_crossing_class
                .iter()
                .enumerate()
                .take(n_node_tags)
                .skip(1)
            {
                let pairs = raw.node_tags(tid as u16);
                let (r0, r1) = profile.evaluate_node_tags_both_cached(scratch, pairs, cc);
                no_nag.push(r0);
                nag.push(r1);
            }
            (no_nag.into_boxed_slice(), nag.into_boxed_slice())
        } else {
            (Vec::new().into_boxed_slice(), Vec::new().into_boxed_slice())
        };

        let n_nodes = raw.nodes.len();
        let mut deg = vec![0u32; n_nodes];
        let mut num_internal_edges = 0u32;
        let mut ext_link_indices = Vec::new();
        let mut nomatch_link_indices = Vec::new();
        let mut node_has_ext = vec![0u64; n_nodes.div_ceil(64)];

        for (li, link) in raw.links.iter().enumerate() {
            let pidx = way_tag_to_prop[link.way_tag_id as usize];
            let at = unique_way_props[pidx as usize].access_type;
            if at == AccessType::Forbidden {
                continue;
            }
            if at == AccessType::NoMatching {
                nomatch_link_indices.push(li as u32);
                continue;
            }
            if link.is_external() {
                ext_link_indices.push(li as u32);
                let u = link.n1 as usize;
                node_has_ext[u >> 6] |= 1u64 << (u & 63);
            } else {
                if link.n1 == link.n2 {
                    continue;
                }
                deg[link.n1 as usize] += 1;
                deg[link.n2 as usize] += 1;
                num_internal_edges += 1;
            }
        }

        let mut adj_offsets = vec![0u32; n_nodes + 1];
        let mut total_adj = 0u32;
        for i in 0..n_nodes {
            adj_offsets[i] = total_adj;
            let d = deg[i];
            deg[i] = total_adj; // reuse `deg` as `write_pos` (zero extra alloc!)
            total_adj += d;
        }
        adj_offsets[n_nodes] = total_adj;
        let mut write_pos = deg;
        let mut adj_entries = vec![
            InternalAdjEntry {
                target_local: 0,
                raw_link_idx: 0,
                edge_id: 0,
                prop_idx: 0,
                flags: 0,
                fast_dist_m: 0,
            };
            total_adj as usize
        ];

        let mut cur_edge = 0u32;
        for (li, link) in raw.links.iter().enumerate() {
            let pidx = way_tag_to_prop[link.way_tag_id as usize];
            let at = unique_way_props[pidx as usize].access_type;
            if at != AccessType::Normal || link.is_external() || link.n1 == link.n2 {
                continue;
            }
            let u = link.n1 as usize;
            let v = link.n2 as usize;
            let has_geom_flag = if link.geom_len > 0 {
                ADJ_FLAG_HAS_GEOM
            } else {
                0
            };
            let fast_dist_m = if link.geom_len == 0 {
                let c1 = raw.nodes[u].coord;
                let c2 = raw.nodes[v].coord;
                let d = raw.distance_rounded(c1.ilon, c1.ilat, c2.ilon, c2.ilat);
                if d > 0 && d <= 255 { d as u8 } else { 0 }
            } else {
                0
            };

            let pu = write_pos[u] as usize;
            write_pos[u] += 1;
            adj_entries[pu] = InternalAdjEntry {
                target_local: link.n2,
                raw_link_idx: li as u32,
                edge_id: cur_edge,
                prop_idx: pidx,
                flags: has_geom_flag,
                fast_dist_m,
            };

            let pv = write_pos[v] as usize;
            write_pos[v] += 1;
            adj_entries[pv] = InternalAdjEntry {
                target_local: link.n1,
                raw_link_idx: li as u32,
                edge_id: cur_edge,
                prop_idx: pidx,
                flags: ADJ_FLAG_REVERSE | has_geom_flag,
                fast_dist_m,
            };

            cur_edge += 1;
        }

        // Exact O(V + E) iterative dead-end tree peeling (2-core) & pure pass-through classification.
        // Boundary nodes (with external links) are pinned so cross-tile paths are never peeled.
        let mut eff_deg = vec![0u32; n_nodes];
        let mut peel_queue: Vec<u32> = Vec::new();
        for u in 0..n_nodes {
            let has_ext = ((node_has_ext[u >> 6] >> (u & 63)) & 1) != 0;
            if has_ext {
                eff_deg[u] = u32::MAX;
            } else {
                let d = adj_offsets[u + 1] - adj_offsets[u];
                eff_deg[u] = d;
                if d == 1 {
                    peel_queue.push(u as u32);
                }
            }
        }
        let mut dead_end = vec![false; n_nodes];
        let mut qi = 0usize;
        while qi < peel_queue.len() {
            let u = peel_queue[qi] as usize;
            qi += 1;
            if dead_end[u] || eff_deg[u] == u32::MAX {
                continue;
            }
            dead_end[u] = true;
            let start = adj_offsets[u] as usize;
            let end = adj_offsets[u + 1] as usize;
            for entry in &adj_entries[start..end] {
                let v = entry.target_local as usize;
                if !dead_end[v] && eff_deg[v] != u32::MAX && eff_deg[v] > 0 {
                    eff_deg[v] -= 1;
                    if eff_deg[v] <= 1 {
                        peel_queue.push(v as u32);
                    }
                }
            }
        }

        // Precompute pass-through flags per node (eff_deg == 2 with 2 distinct live neighbors).
        let mut node_pt_flags = vec![0u8; n_nodes];
        for u in 0..n_nodes {
            if dead_end[u] || eff_deg[u] != 2 {
                continue;
            }
            let start = adj_offsets[u] as usize;
            let end = adj_offsets[u + 1] as usize;
            let raw_deg = end - start;
            if raw_deg == 2 {
                if adj_entries[start].target_local != adj_entries[start + 1].target_local {
                    node_pt_flags[u] = ADJ_FLAG_TARGET_PASS_THROUGH | ADJ_FLAG_TARGET_PURE_DEG2;
                }
            } else {
                let mut n0 = u32::MAX;
                let mut n1 = u32::MAX;
                let mut live = 0u32;
                for e in &adj_entries[start..end] {
                    if !dead_end[e.target_local as usize] {
                        if live == 0 {
                            n0 = e.target_local;
                        } else if live == 1 {
                            n1 = e.target_local;
                        }
                        live += 1;
                    }
                }
                if live == 2 && n0 != n1 {
                    node_pt_flags[u] = ADJ_FLAG_TARGET_PASS_THROUGH;
                }
            }
        }

        // Annotate CSR entries with target topology flags (0 extra bytes in `InternalAdjEntry`).
        for entry in &mut adj_entries {
            let t = entry.target_local as usize;
            if dead_end[t] {
                entry.flags |= ADJ_FLAG_TARGET_DEAD_END;
            } else {
                entry.flags |= node_pt_flags[t];
            }
        }

        let approx_bytes = std::mem::size_of::<Self>()
            + way_tag_to_prop.len() * 2
            + unique_way_props.len() * std::mem::size_of::<BiWayProps>()
            + foreign_way_outputs.len() * 4
            + (node_props_no_nag.len() + node_props_nag.len())
                * std::mem::size_of::<NodeEvalResult>()
            + node_crossing_class.len()
            + adj_offsets.len() * 4
            + adj_entries.len() * std::mem::size_of::<InternalAdjEntry>()
            + ext_link_indices.len() * 4
            + node_has_ext.len() * 8
            + nomatch_link_indices.len() * 4
            + 256;

        Self {
            raw,
            way_tag_to_prop: way_tag_to_prop.into_boxed_slice(),
            unique_way_props: unique_way_props.into_boxed_slice(),
            foreign_way_outputs: foreign_way_outputs.into_boxed_slice(),
            node_props_no_nag,
            node_props_nag,
            node_crossing_class: node_crossing_class.into_boxed_slice(),
            adj_offsets: adj_offsets.into_boxed_slice(),
            adj_entries: adj_entries.into_boxed_slice(),
            num_internal_edges,
            ext_link_indices: ext_link_indices.into_boxed_slice(),
            node_has_ext: node_has_ext.into_boxed_slice(),
            nomatch_link_indices: nomatch_link_indices.into_boxed_slice(),
            approx_bytes,
        }
    }

    #[inline]
    pub fn way_props_for_tag(&self, raw_way_tag_id: u16) -> &BiWayProps {
        let pidx = self.way_tag_to_prop[raw_way_tag_id as usize];
        &self.unique_way_props[pidx as usize]
    }

    #[inline]
    pub fn internal_adj(&self, local_node: usize) -> &[InternalAdjEntry] {
        let start = self.adj_offsets[local_node] as usize;
        let end = self.adj_offsets[local_node + 1] as usize;
        &self.adj_entries[start..end]
    }

    #[inline]
    pub fn node_deg(&self, local_node: usize) -> u32 {
        self.adj_offsets[local_node + 1] - self.adj_offsets[local_node]
    }

    #[inline]
    pub fn node_has_ext_links(&self, local_node: usize) -> bool {
        let w = local_node >> 6;
        w < self.node_has_ext.len() && ((self.node_has_ext[w] >> (local_node & 63)) & 1) != 0
    }

    #[inline]
    pub fn node_has_any_links(&self, local_node: usize) -> bool {
        self.adj_offsets[local_node] != self.adj_offsets[local_node + 1]
            || self.node_has_ext_links(local_node)
    }

    #[inline]
    pub fn foreign_outputs_slice(&self, offset: u32, len: usize) -> Option<&[f32]> {
        if offset == NO_FOREIGN_OUTPUTS || len == 0 {
            None
        } else {
            let s = offset as usize;
            Some(&self.foreign_way_outputs[s..s + len])
        }
    }
}
