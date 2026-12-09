//! Sparse tag evaluation and typed routing properties.

use std::sync::atomic::{AtomicU64, Ordering};
use std::{borrow::Cow, fmt::Write, sync::Arc};

use brouter_codec::AccessType;
use brouter_core::model::PathModel;
use brouter_expressions::{CompiledProfile, LookupTable, WayBuiltins};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::ir::{BytecodeProgram, certify_profile_cost_factor};
use crate::types::{
    BiWayProps, DirWayProps, NO_FOREIGN_OUTPUTS, NodeEvalResult, TagPair,
    WAY_FLAG_DESTINATION_ONLY, WAY_FLAG_IS_TRAFFIC_BACKBONE, WAY_FLAG_NODE_ACCESS_GRANTED,
};

static NEXT_FAST_PROFILE_ID: AtomicU64 = AtomicU64::new(1);

type FilteredTagKey = SmallVec<[TagPair; 8]>;
type WayCacheEntry = (u32, BiWayProps, Option<Box<[f32]>>);

/// Reusable lookup slots, variables, operand storage, and cross-tile tag caches for one profile.
#[derive(Debug)]
pub struct EvalScratch {
    cached_profile_id: u64,
    way_vars: Vec<f32>,
    node_vars: Vec<f32>,
    way_ld: Vec<i32>,
    node_ld: Vec<i32>,
    node_touched: Vec<u16>,
    outputs_buf: Vec<f32>,
    way_key_buf: FilteredTagKey,
    way_cache: FxHashMap<FilteredTagKey, WayCacheEntry>,
    next_way_cache_id: u32,
    node_key_buf: FilteredTagKey,
    node_cache: FxHashMap<FilteredTagKey, (NodeEvalResult, NodeEvalResult)>,
}

/// Compiled way and node evaluators, shared by routing queries and tile overlays.
#[derive(Debug)]
pub struct CompiledFastProfile {
    profile_id: u64,
    profile: Arc<CompiledProfile>,
    way: BytecodeProgram,
    node: BytecodeProgram,
    way_value_counts: Vec<i32>,
    node_value_counts: Vec<i32>,
    crossing_class_key: Option<u16>,
    crossing_classes: Vec<u8>,
    min_cf: f64,
    typical_road_cf: f64,
}

impl CompiledFastProfile {
    pub fn compile(profile: Arc<CompiledProfile>) -> Self {
        let way = BytecodeProgram::compile(&profile.way);
        let node = BytecodeProgram::compile(&profile.node);
        let way_value_counts = value_counts(&profile.lookups.way);
        let node_value_counts = value_counts(&profile.lookups.node);
        let crossing_class_key = profile
            .lookups
            .node
            .name_idx("estimated_crossing_class")
            .and_then(|idx| u16::try_from(idx).ok());
        let crossing_classes = crossing_class_key.map_or_else(Vec::new, |key| {
            profile
                .lookups
                .node
                .values(key as usize)
                .iter()
                .map(|value| crossing_class_from_digit(value.primary.as_bytes().first().copied()))
                .collect()
        });
        let model = PathModel::from_profile(&profile);
        let min_cf = certify_profile_cost_factor(&profile.way, &profile.node, model.is_kinematic());
        let mut compiled = Self {
            profile_id: NEXT_FAST_PROFILE_ID.fetch_add(1, Ordering::Relaxed),
            profile,
            way,
            node,
            way_value_counts,
            node_value_counts,
            crossing_class_key,
            crossing_classes,
            min_cf,
            typical_road_cf: 1.0,
        };
        compiled.typical_road_cf = compiled.probe_typical_road_cf();
        compiled
    }

    fn probe_typical_road_cf(&self) -> f64 {
        let lookups = &self.profile.lookups.way;
        let Some(hw_key) = lookups.name_idx("highway") else {
            return 1.0;
        };
        let Ok(hw_key_u16) = u16::try_from(hw_key) else {
            return 1.0;
        };
        let mut scratch = self.new_scratch();
        let mut foreign = Vec::new();
        let mut min_cf = f64::INFINITY;
        for name in ["secondary", "tertiary", "unclassified", "residential"] {
            if let Some(val_idx) = lookups.value_idx(hw_key, name) {
                let pairs = [TagPair {
                    key: hw_key_u16,
                    val: val_idx as i32,
                }];
                let bi = self.evaluate_way_tags(&mut scratch, &pairs, &mut foreign);
                if bi.access_type == AccessType::Normal
                    && bi.fwd.cost_factor.is_finite()
                    && bi.fwd.cost_factor >= 0.5
                    && bi.fwd.cost_factor < 100.0
                {
                    min_cf = min_cf.min(f64::from(bi.fwd.cost_factor));
                }
            }
        }
        if min_cf.is_finite() {
            min_cf.clamp(1.0, 5.0)
        } else {
            1.0
        }
    }

    /// Typical minimum cost factor on standard paved roads (`secondary`/`tertiary`/`unclassified`/`residential`),
    /// probed once at profile compile time for Stage-1 heuristic calibration.
    pub fn typical_road_cf(&self) -> f64 {
        self.typical_road_cf
    }

    pub fn source_profile(&self) -> &Arc<CompiledProfile> {
        &self.profile
    }

    pub fn new_scratch(&self) -> EvalScratch {
        EvalScratch {
            cached_profile_id: self.profile_id,
            way_vars: self.way.new_vars(),
            node_vars: self.node.new_vars(),
            way_ld: self.profile.lookups.way.new_lookup_data(),
            node_ld: self.profile.lookups.node.new_lookup_data(),
            node_touched: Vec::new(),
            outputs_buf: vec![0.0; self.way_output_len() * 2],
            way_key_buf: SmallVec::new(),
            way_cache: FxHashMap::with_capacity_and_hasher(2048, Default::default()),
            next_way_cache_id: 1,
            node_key_buf: SmallVec::new(),
            node_cache: FxHashMap::with_capacity_and_hasher(512, Default::default()),
        }
    }

    #[inline]
    fn ensure_scratch_bound(&self, scratch: &mut EvalScratch) {
        if scratch.cached_profile_id != self.profile_id {
            self.rebind_scratch_slow(scratch);
        }
    }

    #[cold]
    fn rebind_scratch_slow(&self, scratch: &mut EvalScratch) {
        scratch.cached_profile_id = self.profile_id;
        scratch.way_cache.clear();
        scratch.node_cache.clear();
        scratch.next_way_cache_id = 1;
        scratch.way_vars = self.way.new_vars();
        scratch.node_vars = self.node.new_vars();
        scratch.way_ld = self.profile.lookups.way.new_lookup_data();
        scratch.node_ld = self.profile.lookups.node.new_lookup_data();
        scratch.node_touched.clear();
        scratch.outputs_buf.resize(self.way_output_len() * 2, 0.0);
    }

    /// Certified lower bound per charged section meter, including profile node costs.
    pub fn min_certified_cost_factor(&self) -> f64 {
        self.min_cf
    }

    pub fn node_uses_foreign_way_vars(&self) -> bool {
        self.node.uses_foreign_vars
    }

    pub fn way_output_len(&self) -> usize {
        self.way.output_len()
    }

    pub fn evaluate_way_tags(
        &self,
        scratch: &mut EvalScratch,
        pairs: &[TagPair],
        foreign_store: &mut Vec<f32>,
    ) -> BiWayProps {
        self.evaluate_way_tags_with_id(scratch, pairs, foreign_store)
            .1
    }

    /// Evaluates way tags and returns `(stable_cache_id, BiWayProps)` for O(1) overlay deduplication.
    /// `stable_cache_id == 0` means forbidden/empty; `u32::MAX` means uncached overflow.
    pub fn evaluate_way_tags_with_id(
        &self,
        scratch: &mut EvalScratch,
        pairs: &[TagPair],
        foreign_store: &mut Vec<f32>,
    ) -> (u32, BiWayProps) {
        let ctx = &self.profile.way;
        self.ensure_scratch_bound(scratch);
        let lookups = &self.profile.lookups.way;
        let ld_len = scratch.way_ld.len();

        scratch.way_key_buf.clear();
        for &pair in pairs {
            let idx = usize::from(pair.key);
            if idx == 0 || idx >= ld_len || !ctx.is_lookup_idx_used(idx) {
                continue;
            }
            let val = clamp_value(pair.val, self.way_value_counts[idx]);
            scratch.way_key_buf.push(TagPair { key: pair.key, val });
        }
        if scratch.way_key_buf.is_empty() {
            return (0, BiWayProps::default());
        }

        if let Some((cid, cached, foreign_opt)) = scratch.way_cache.get(&scratch.way_key_buf) {
            let mut res = *cached;
            if let Some(both) = foreign_opt {
                let half = both.len() / 2;
                res.fwd_foreign_off = append_outputs(foreign_store, &both[..half]);
                res.rev_foreign_off = append_outputs(foreign_store, &both[half..]);
            }
            return (*cid, res);
        }

        let ld = &mut scratch.way_ld;
        for &pair in &scratch.way_key_buf {
            ld[usize::from(pair.key)] = pair.val;
        }

        ld[0] = 0;
        let allow_start_way = ctx
            .no_start_ways
            .iter()
            .all(|&(key, val)| ld[key] != val as i32);
        let (fwd_outputs, rev_outputs) = scratch.outputs_buf.split_at_mut(self.way_output_len());
        self.way.evaluate(&mut scratch.way_vars, ld, lookups, None);
        self.way.write_outputs(&scratch.way_vars, fwd_outputs);

        ld[0] = 2;
        self.way.evaluate(&mut scratch.way_vars, ld, lookups, None);
        self.way.write_outputs(&scratch.way_vars, rev_outputs);

        ld[0] = 0;
        for &pair in &scratch.way_key_buf {
            ld[usize::from(pair.key)] = 0;
        }

        let fwd = way_props(WayBuiltins::from_slice(fwd_outputs));
        let rev = way_props(WayBuiltins::from_slice(rev_outputs));
        let min_cf = fwd.cost_factor.min(rev.cost_factor);
        let access_type = if min_cf < 9999.0 {
            AccessType::Normal
        } else if min_cf < 10_000.0 {
            AccessType::NoMatching
        } else {
            AccessType::Forbidden
        };

        let store_foreign =
            self.node_uses_foreign_way_vars() && access_type != AccessType::Forbidden;
        let (fwd_foreign_off, rev_foreign_off, cached_foreign) = if store_foreign {
            let fo = append_outputs(foreign_store, fwd_outputs);
            let ro = append_outputs(foreign_store, rev_outputs);
            (fo, ro, Some(scratch.outputs_buf.clone().into_boxed_slice()))
        } else {
            (NO_FOREIGN_OUTPUTS, NO_FOREIGN_OUTPUTS, None)
        };

        let result = BiWayProps {
            fwd,
            rev,
            access_type,
            allow_start_way,
            fwd_foreign_off,
            rev_foreign_off,
        };
        let cid = if access_type == AccessType::Forbidden {
            0
        } else if scratch.way_cache.len() < 65_536 {
            let id = scratch.next_way_cache_id;
            scratch.next_way_cache_id = scratch.next_way_cache_id.wrapping_add(1).max(1);
            id
        } else {
            u32::MAX
        };
        if scratch.way_cache.len() < 65_536 {
            let mut cached_bp = result;
            cached_bp.fwd_foreign_off = NO_FOREIGN_OUTPUTS;
            cached_bp.rev_foreign_off = NO_FOREIGN_OUTPUTS;
            scratch.way_cache.insert(
                scratch.way_key_buf.clone(),
                (cid, cached_bp, cached_foreign),
            );
        }
        (cid, result)
    }

    /// Cached evaluation of both `(nag=false, nag=true)` node properties when `!node_uses_foreign_way_vars()`.
    pub fn evaluate_node_tags_both_cached(
        &self,
        scratch: &mut EvalScratch,
        pairs: &[TagPair],
        crossing_class: u8,
    ) -> (NodeEvalResult, NodeEvalResult) {
        self.ensure_scratch_bound(scratch);
        let ld_len = scratch.node_ld.len();
        scratch.node_key_buf.clear();
        for &pair in pairs {
            let idx = usize::from(pair.key);
            if idx == 0 || idx >= ld_len {
                continue;
            }
            let val = clamp_value(pair.val, self.node_value_counts[idx]);
            scratch.node_key_buf.push(TagPair { key: pair.key, val });
        }
        if let Some(&cached) = scratch.node_cache.get(&scratch.node_key_buf) {
            return cached;
        }
        let mut r0 = self.evaluate_node_tags(scratch, false, pairs, None);
        r0.crossing_class = crossing_class;
        let mut r1 = self.evaluate_node_tags(scratch, true, pairs, None);
        r1.crossing_class = crossing_class;
        if scratch.node_cache.len() < 16_384 {
            scratch
                .node_cache
                .insert(scratch.node_key_buf.clone(), (r0, r1));
        }
        (r0, r1)
    }

    pub fn evaluate_node_tags(
        &self,
        scratch: &mut EvalScratch,
        node_access_granted: bool,
        pairs: &[TagPair],
        foreign_way_outputs: Option<&[f32]>,
    ) -> NodeEvalResult {
        self.ensure_scratch_bound(scratch);
        let ld = &mut scratch.node_ld;
        let touched = &mut scratch.node_touched;
        load_tags(ld, touched, &self.node_value_counts, pairs, |_| true);
        if let Some(slot) = ld.first_mut() {
            *slot = if node_access_granted { 2 } else { 0 };
        }

        self.node.evaluate(
            &mut scratch.node_vars,
            ld,
            &self.profile.lookups.node,
            foreign_way_outputs,
        );
        let initial_cost = self.node.output(&scratch.node_vars, 0, 0.0);
        let max_speed = self.node.output(&scratch.node_vars, 1, 999.0);
        let crossing_class = self
            .crossing_class_key
            .map_or(0, |key| self.crossing_class(ld[key as usize]));
        clear_tags(ld, touched);

        NodeEvalResult {
            initial_cost,
            max_speed,
            crossing_class,
        }
    }

    pub fn crossing_class_for_node(&self, pairs: &[TagPair]) -> u8 {
        let Some(key) = self.crossing_class_key else {
            return 0;
        };
        pairs
            .iter()
            .rev()
            .find(|pair| pair.key == key)
            .map_or(0, |pair| {
                self.crossing_class(clamp_value(pair.val, self.node_value_counts[key as usize]))
            })
    }

    fn crossing_class(&self, value: i32) -> u8 {
        if value >= 1000 {
            // The legacy model inspects the first digit of the formatted numeric
            // value. Its first digit is also the first digit of its integer part.
            let integer = ((value - 1000) as f32 / 100.0) as u32;
            return integer.checked_ilog10().map_or(0, |magnitude| {
                let first = integer / 10u32.pow(magnitude);
                if first <= 6 { first as u8 } else { 0 }
            });
        }
        self.crossing_classes
            .get(value as usize)
            .copied()
            .unwrap_or(0)
    }

    pub fn format_way_tags(&self, inverse_direction: bool, pairs: &[TagPair]) -> String {
        format_tags(
            &self.profile.lookups.way,
            &self.way_value_counts,
            inverse_direction,
            pairs,
            |idx| self.profile.way.is_lookup_idx_used(idx),
        )
    }

    pub fn format_node_tags(&self, node_access_granted: bool, pairs: &[TagPair]) -> String {
        format_tags(
            &self.profile.lookups.node,
            &self.node_value_counts,
            node_access_granted,
            pairs,
            |_| true,
        )
    }
}

fn crossing_class_from_digit(first: Option<u8>) -> u8 {
    match first {
        Some(digit @ b'1'..=b'6') => digit - b'0',
        _ => 0,
    }
}

fn value_counts(lookups: &LookupTable) -> Vec<i32> {
    (0..lookups.len())
        .map(|key| lookups.values(key).len() as i32)
        .collect()
}

#[inline]
fn clamp_value(value: i32, count: i32) -> i32 {
    if value >= count && value < 1000 {
        1
    } else {
        value
    }
}

#[inline]
fn load_tags(
    ld: &mut [i32],
    touched: &mut Vec<u16>,
    counts: &[i32],
    pairs: &[TagPair],
    used: impl Fn(usize) -> bool,
) {
    debug_assert!(touched.is_empty());
    for &TagPair { key, val } in pairs {
        let idx = key as usize;
        if idx != 0
            && let Some(&count) = counts.get(idx)
            && used(idx)
        {
            ld[idx] = clamp_value(val, count);
            touched.push(key);
        }
    }
}

#[inline]
fn clear_tags(ld: &mut [i32], touched: &mut Vec<u16>) {
    for key in touched.drain(..) {
        ld[key as usize] = 0;
    }
}

fn append_outputs(store: &mut Vec<f32>, outputs: &[f32]) -> u32 {
    let offset = u32::try_from(store.len()).expect("foreign way output pool exceeds u32");
    assert_ne!(
        offset, NO_FOREIGN_OUTPUTS,
        "foreign way output pool exceeds u32"
    );
    store.extend_from_slice(outputs);
    offset
}

#[inline]
fn elevation_divisor(cost: f32, fallback: i32) -> i32 {
    let cost = cost as i32;
    if cost > 0 { 1_000_000 / cost } else { fallback }
}

fn way_props(wb: WayBuiltins) -> DirWayProps {
    let uphill_cost_div = elevation_divisor(wb.uphill_cost, wb.uphill_cost as i32);
    let downhill_cost_div = elevation_divisor(wb.downhill_cost, wb.downhill_cost as i32);
    let classifier_mask = wb.classifier_mask as i32;
    let mut flags = 0;
    if wb.node_access_granted != 0.0 {
        flags |= WAY_FLAG_NODE_ACCESS_GRANTED;
    }
    if wb.is_traffic_backbone > 0.0 {
        flags |= WAY_FLAG_IS_TRAFFIC_BACKBONE;
    }
    if classifier_mask & 64 != 0 {
        flags |= WAY_FLAG_DESTINATION_ONLY;
    }
    DirWayProps {
        cost_factor: wb.cost_factor,
        eff_uphill_cf: if wb.uphill_cost_factor == 0.0 {
            wb.cost_factor
        } else {
            wb.uphill_cost_factor
        },
        eff_downhill_cf: if wb.downhill_cost_factor == 0.0 {
            wb.cost_factor
        } else {
            wb.downhill_cost_factor
        },
        turn_cost: wb.turn_cost,
        initial_cost: wb.initial_cost,
        initial_classifier: wb.initial_classifier,
        priority_classifier: wb.priority_classifier as i32,
        classifier_mask,
        max_speed: wb.max_speed,
        min_speed: wb.min_speed,
        max_speed_explicit: wb.max_speed_explicit,
        uphill_cutoff_10k: wb.uphill_cutoff * 10_000.0,
        downhill_cutoff_10k: wb.downhill_cutoff * 10_000.0,
        uphill_max_slope_10k: wb.uphill_max_slope * 10_000.0,
        downhill_max_slope_10k: wb.downhill_max_slope * 10_000.0,
        uphill_cost_div,
        downhill_cost_div,
        uphill_max_slope_div: elevation_divisor(wb.uphill_max_slope_cost, uphill_cost_div),
        downhill_max_slope_div: elevation_divisor(wb.downhill_max_slope_cost, downhill_cost_div),
        flags,
    }
}

fn format_tags(
    lookups: &LookupTable,
    counts: &[i32],
    slot_zero: bool,
    pairs: &[TagPair],
    used: impl Fn(usize) -> bool,
) -> String {
    let mut out = String::new();
    if lookups.is_empty() {
        return out;
    }
    append_tag(&mut out, lookups, 0, if slot_zero { 2 } else { 0 });

    let mut ordered = Cow::Borrowed(pairs);
    if pairs.windows(2).any(|w| w[0].key > w[1].key) {
        ordered.to_mut().sort_by_key(|pair| pair.key);
    }
    let mut pairs = ordered.iter().peekable();
    while let Some(&TagPair { key, val }) = pairs.next() {
        let idx = key as usize;
        if idx != 0
            && let Some(&count) = counts.get(idx)
            && used(idx)
            && pairs.peek().is_none_or(|next| next.key != key)
        {
            append_tag(&mut out, lookups, idx, clamp_value(val, count));
        }
    }
    out
}

fn append_tag(out: &mut String, lookups: &LookupTable, key: usize, value: i32) {
    let primary = lookups
        .values(key)
        .get(value as usize)
        .map_or("", |v| v.primary.as_str());
    if value < 1000 && primary.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(lookups.name(key));
    out.push('=');
    if value >= 1000 {
        let numeric = (value - 1000) as f32 / 100.0;
        write!(out, "{numeric}").expect("writing to a String is infallible");
        if numeric.fract() == 0.0 {
            out.push_str(".0");
        }
    } else {
        out.push_str(primary);
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs, path::Path};

    use brouter_codec::TagValueValidator;
    use brouter_expressions::{LookupMetadata, NodeEvaluator, WayEvaluator};

    use super::*;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/profiles2");

    fn source_fixture(name: &str, source: &str) -> Arc<CompiledProfile> {
        let lookups =
            Arc::new(LookupMetadata::from_file(Path::new(FIXTURES).join("lookups.dat")).unwrap());
        Arc::new(CompiledProfile::compile(name, source, lookups, &HashMap::new(), true).unwrap())
    }

    fn pairs(lookups: &LookupTable, tags: &[(&str, &str)]) -> Vec<TagPair> {
        let mut ld = lookups.new_lookup_data();
        for &(name, value) in tags {
            lookups.add_tag_to_data(name, value, &mut ld);
        }
        ld.into_iter()
            .enumerate()
            .skip(1)
            .filter(|&(_, val)| val != 0)
            .map(|(key, val)| TagPair {
                key: key.try_into().unwrap(),
                val,
            })
            .collect()
    }

    fn encode(lookups: &LookupTable, pairs: &[TagPair], keep: impl Fn(usize) -> bool) -> Vec<u8> {
        let mut ld = lookups.new_lookup_data();
        for &TagPair { key, val } in pairs {
            let idx = key as usize;
            if idx != 0 && idx < ld.len() && keep(idx) {
                ld[idx] = val;
            }
        }
        lookups.encode(&ld).unwrap_or_default()
    }

    fn check_dir(got: DirWayProps, want: WayBuiltins) {
        let floats = |p: DirWayProps| {
            [
                p.cost_factor,
                p.eff_uphill_cf,
                p.eff_downhill_cf,
                p.turn_cost,
                p.initial_cost,
                p.initial_classifier,
                p.max_speed,
                p.min_speed,
                p.max_speed_explicit,
                p.uphill_cutoff_10k,
                p.downhill_cutoff_10k,
                p.uphill_max_slope_10k,
                p.downhill_max_slope_10k,
            ]
            .map(f32::to_bits)
        };
        let ints = |p: DirWayProps| {
            [
                p.uphill_cost_div,
                p.downhill_cost_div,
                p.uphill_max_slope_div,
                p.downhill_max_slope_div,
                p.priority_classifier,
                p.classifier_mask,
                i32::from(p.flags),
            ]
        };
        assert_eq!(floats(got), floats(way_props(want)));
        assert_eq!(ints(got), ints(way_props(want)));
    }

    #[test]
    fn all_shipped_profiles_match_legacy_evaluators() {
        let dir = Path::new(FIXTURES);
        let lookups = Arc::new(LookupMetadata::from_file(dir.join("lookups.dat")).unwrap());
        let mut profiles = 0;
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("brf") {
                continue;
            }
            profiles += 1;
            let source = Arc::new(
                CompiledProfile::from_file(&path, Arc::clone(&lookups), &HashMap::new()).unwrap(),
            );
            let profile = CompiledFastProfile::compile(Arc::clone(&source));
            let mut scratch = profile.new_scratch();
            let mut way_eval = WayEvaluator::new(Arc::clone(&source));
            let mut node_eval = NodeEvaluator::new(Arc::clone(&source));
            let mut foreign_store = vec![23.0; 3];
            let mut ways = vec![vec![]];
            for highway in [
                "cycleway",
                "residential",
                "track",
                "footway",
                "primary",
                "motorway",
                "steps",
            ] {
                for surface in ["asphalt", "gravel", "unpaved"] {
                    ways.push(pairs(
                        &lookups.way,
                        &[
                            ("highway", highway),
                            ("surface", surface),
                            ("oneway", "yes"),
                            ("bicycle", "designated"),
                            ("maxspeed", "28.45"),
                            ("width", "3"),
                        ],
                    ));
                }
            }
            for key in 1..lookups.way.len() {
                if source.way.is_lookup_idx_used(key) {
                    let count = lookups.way.values(key).len();
                    for val in 1..=count {
                        ways.push(vec![TagPair {
                            key: key.try_into().unwrap(),
                            val: val as i32,
                        }]);
                    }
                }
            }
            let nodes = [
                vec![],
                pairs(
                    &lookups.node,
                    &[
                        ("barrier", "gate"),
                        ("access", "no"),
                        ("estimated_crossing_class", "3"),
                    ],
                ),
                pairs(
                    &lookups.node,
                    &[
                        ("barrier", "bollard"),
                        ("bicycle", "yes"),
                        ("estimated_crossing_class", "6"),
                    ],
                ),
                pairs(
                    &lookups.node,
                    &[("highway", "traffic_signals"), ("maxspeed", "17.55")],
                ),
            ];
            let n = profile.way_output_len();
            let cf = profile.min_certified_cost_factor();
            assert!((0.0..=1.0).contains(&cf), "{}: {cf}", source.name);
            if matches!(
                source.name.as_str(),
                "trekking" | "fastbike" | "gravel" | "shortest"
            ) {
                assert!((0.99..=1.0).contains(&cf), "{}: {cf}", source.name);
            }
            if matches!(
                source.name.as_str(),
                "car-vario"
                    | "car-vario-nocost"
                    | "mtb"
                    | "hiking-mountain"
                    | "vm-forum-velomobil-schnell"
            ) {
                assert_eq!(cf, 0.0, "{}", source.name);
            }
            for (case, pairs) in ways.iter().enumerate() {
                let ab = encode(&lookups.way, pairs, |idx| {
                    source.way.is_lookup_idx_used(idx)
                });
                scratch.way_cache.clear();
                let store_start = foreign_store.len();
                let got = profile.evaluate_way_tags(&mut scratch, pairs, &mut foreign_store);
                let mut cached_foreign = Vec::new();
                let got_cached =
                    profile.evaluate_way_tags(&mut scratch, pairs, &mut cached_foreign);
                assert_eq!(got.access_type, got_cached.access_type);
                assert_eq!(got.allow_start_way, got_cached.allow_start_way);
                assert_eq!(
                    got.fwd.cost_factor.to_bits(),
                    got_cached.fwd.cost_factor.to_bits()
                );
                assert_eq!(
                    got.rev.cost_factor.to_bits(),
                    got_cached.rev.cost_factor.to_bits()
                );
                if ab.is_empty() {
                    assert_eq!(got.access_type, AccessType::Forbidden);
                    assert!(!got.allow_start_way);
                    assert_eq!(foreign_store.len(), store_start);
                    continue;
                }

                assert_eq!(
                    got.access_type,
                    way_eval.access_type(&ab),
                    "{} {pairs:?}",
                    source.name
                );
                assert_eq!(
                    got.allow_start_way,
                    way_eval.check_start_way(&ab),
                    "{}",
                    source.name
                );
                for (inverse, props, offset) in [
                    (false, got.fwd, got.fwd_foreign_off),
                    (true, got.rev, got.rev_foreign_off),
                ] {
                    let reference = way_eval.evaluate(inverse, &ab);
                    check_dir(props, reference);
                    let want_out = way_eval.current_outputs();
                    let start = if inverse { n } else { 0 };
                    assert!(
                        scratch.outputs_buf[start..start + n]
                            .iter()
                            .zip(want_out)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{} {pairs:?}, inverse={inverse}",
                        source.name
                    );
                    let foreign = if got.access_type != AccessType::Forbidden
                        && profile.node_uses_foreign_way_vars()
                    {
                        assert_eq!(offset as usize, store_start + start);
                        Some(&foreign_store[offset as usize..offset as usize + n])
                    } else {
                        assert_eq!(offset, NO_FOREIGN_OUTPUTS);
                        None
                    };
                    if let Some(outputs) = foreign {
                        assert!(
                            outputs
                                .iter()
                                .zip(want_out)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                    }

                    let node_pairs = &nodes[case % nodes.len()];
                    let nb = encode(&lookups.node, node_pairs, |_| true);
                    let nag = props.node_access_granted();
                    let expected = node_eval.evaluate(nag, &nb, foreign.map(|_| want_out));
                    let got_node =
                        profile.evaluate_node_tags(&mut scratch, nag, node_pairs, foreign);
                    assert_eq!(
                        got_node.initial_cost.to_bits(),
                        expected.initial_cost.to_bits(),
                        "{}",
                        source.name
                    );
                    assert_eq!(
                        got_node.max_speed.to_bits(),
                        expected.max_speed.to_bits(),
                        "{}",
                        source.name
                    );
                    assert_eq!(
                        got_node.crossing_class,
                        profile.crossing_class_for_node(node_pairs)
                    );
                    assert_eq!(
                        profile.format_way_tags(inverse, pairs),
                        lookups.way.key_value_description(inverse, &ab)
                    );
                    assert_eq!(
                        profile.format_node_tags(nag, node_pairs),
                        lookups.node.key_value_description(nag, &nb)
                    );
                }
                foreign_store.truncate(store_start);
            }
        }
        assert!(profiles >= 18, "expected all 18 shipped profiles");
    }

    #[test]
    fn sparse_tag_filtering_clamping_start_rules_and_foreign_storage() {
        let source = source_fixture(
            "sparse",
            "
---context:global
assign check_start_way 1
# noStartWay | | | block = highway,primary
---context:way
assign costfactor switch highway=unknown 9999 switch reversedirection=yes 2 3
assign turncost 7
assign x add costfactor 1
assign uphillcostfactor 4
assign uphillcost 9.5
assign downhillcost -12
assign downhillmaxslopecost 250
assign uphillcutoff 1.5
assign downhillmaxslope 3.5
assign classifiermask 65.5
assign priorityclassifier 2.5
assign nodeaccessgranted -2
assign istrafficbackbone switch reversedirection=yes 0 1
---context:node
assign initialcost add way:x switch nodeaccessgranted=yes 0 7
",
        );
        let profile = CompiledFastProfile::compile(Arc::clone(&source));
        let mut scratch = profile.new_scratch();
        let mut foreign = vec![];
        let way = &source.lookups.way;
        let node = &source.lookups.node;
        let unused = pairs(way, &[("surface", "asphalt")]);
        assert_eq!(
            profile
                .evaluate_way_tags(&mut scratch, &unused, &mut foreign)
                .access_type,
            AccessType::Forbidden
        );

        let key = way.name_idx("highway").unwrap();
        let unknown = [TagPair {
            key: key as u16,
            val: way.values(key).len() as i32,
        }];
        let got = profile.evaluate_way_tags(&mut scratch, &unknown, &mut foreign);
        assert_eq!(got.access_type, AccessType::NoMatching);
        assert_eq!(got.fwd.cost_factor, 9999.0);
        assert_eq!(
            profile.format_way_tags(true, &unknown),
            "reversedirection=yes highway=unknown"
        );
        assert!(got.allow_start_way);

        let primary = pairs(way, &[("highway", "primary")]);
        let got = profile.evaluate_way_tags(&mut scratch, &primary, &mut foreign);
        assert_eq!(got.access_type, AccessType::Normal);
        assert!(!got.allow_start_way);
        assert_eq!((got.fwd.cost_factor, got.rev.cost_factor), (3.0, 2.0));
        assert_eq!((got.fwd.eff_uphill_cf, got.fwd.eff_downhill_cf), (4.0, 3.0));
        assert_eq!((got.rev.eff_uphill_cf, got.rev.eff_downhill_cf), (4.0, 2.0));
        assert_eq!(
            (got.fwd.uphill_cost_div, got.fwd.uphill_max_slope_div),
            (111_111, 111_111)
        );
        assert_eq!(
            (got.fwd.downhill_cost_div, got.fwd.downhill_max_slope_div),
            (-12, 4000)
        );
        assert_eq!(got.fwd.uphill_cutoff_10k, 15_000.0);
        assert_eq!(got.fwd.downhill_max_slope_10k, 35_000.0);
        assert_eq!(
            (got.fwd.classifier_mask, got.fwd.priority_classifier),
            (65, 2)
        );
        assert!(got.fwd.node_access_granted() && got.fwd.is_destination_only());
        assert!(got.fwd.is_traffic_backbone() && !got.rev.is_traffic_backbone());
        assert_eq!(got.fwd_foreign_off as usize, 2 * profile.way_output_len());
        assert_eq!(got.rev_foreign_off as usize, 3 * profile.way_output_len());

        let key = node.name_idx("estimated_crossing_class").unwrap() as u16;
        let numeric = [TagPair { key, val: 1300 }];
        let off = got.rev_foreign_off as usize;
        let result =
            profile.evaluate_node_tags(&mut scratch, true, &numeric, Some(&foreign[off..]));
        assert_eq!(result.initial_cost, 3.0);
        assert_eq!(result.max_speed, 999.0);
        assert_eq!(result.crossing_class, 3);
        assert_eq!(profile.crossing_class_for_node(&numeric), 3);
        assert_eq!(
            profile.format_node_tags(true, &numeric),
            "nodeaccessgranted=yes estimated_crossing_class=3.0"
        );
        let result = profile.evaluate_node_tags(&mut scratch, false, &[], None);
        assert_eq!((result.initial_cost, result.crossing_class), (7.0, 0));
        assert!(scratch.node_touched.is_empty());
    }

    #[test]
    fn negative_node_cost_and_free_backbone_disable_certificate() {
        for (backbone, node_cost) in [(0, 0), (1, 0), (0, -1)] {
            let source = source_fixture(
                "certificate",
                &format!(
                    "
---context:way
assign costfactor 1
assign istrafficbackbone {backbone}
---context:node
assign initialcost {node_cost}
"
                ),
            );
            let profile = CompiledFastProfile::compile(source);
            let bound = profile.min_certified_cost_factor();
            if backbone == 0 && node_cost == 0 {
                assert!((0.99..=1.0).contains(&bound));
            } else {
                assert_eq!(bound, 0.0);
            }
        }
    }
}
