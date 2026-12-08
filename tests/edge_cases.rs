//! Adversarial RD5 inputs and routing regressions. Real-data cases are optional.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, mpsc};
use std::thread;
use std::time::Duration;

use brouter_codec::{MicroCacheBuilder, StatBitWriter};
use brouter_core::config::{RoutingConfig, SearchContext};
use brouter_core::{
    NogoArea, OsmTrack, RoutingEngine, RoutingError, RoutingRequest, TurnInstructionMode,
    WaypointInput,
};
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::index::guide_std_arc_cost;
use brouter_fast::rd5::SubTileRead;
use brouter_fast::search::{AstarOutcome, QueryGraph, run_bidir_astar_std};
use brouter_fast::tile::{TileLoadResult, decode_raw_tile};
use brouter_fast::types::{DirWayProps, RawLink, TagPair, TileKey};
use brouter_fast::{
    CompiledFastProfile, FastRd5Store, FastRoutingEngine, FastTileStore, SearchPolicy,
    SearchScratch, alloc_profile_cache_id,
};
use brouter_mapaccess::rd5_diff::write_rd5_container;
use brouter_mapaccess::{
    FileSegmentSource, MapAccessError, MatchedWaypoint, MemorySegmentSource, NodePairSet,
    SegmentBounds, SegmentReader, SegmentSource,
};
use brouter_util::RawCoord;

const LON: i32 = 188;
const LAT: i32 = 140;
const DIVISOR: i32 = 32;
const CELL: i32 = 1_000_000 / DIVISOR;
const VERSION: i16 = 11;
const SEGMENT: &str = "E5_N50";
const HEADER_SIZE: usize = 25 * 8;
const TRAILER_SIZE: usize = 8 + 4 + 25 * 4 + 1;
const SUBTILES: usize = (DIVISOR * DIVISOR) as usize;
const DEGREE: usize = ((LON % 5) * 5 + LAT % 5) as usize;

fn point(x: i32, y: i32) -> RawCoord {
    RawCoord::new(LON * 1_000_000 + x, LAT * 1_000_000 + y)
}

fn sub_idx(coord: RawCoord) -> u16 {
    ((coord.ilat / CELL % DIVISOR) * DIVISOR + coord.ilon / CELL % DIVISOR) as u16
}

fn segment_bytes(tiles: impl IntoIterator<Item = (u16, Vec<u8>)>) -> Vec<u8> {
    let mut degrees = std::array::from_fn(|_| None);
    let mut subtiles = vec![None; SUBTILES];
    for (sub, payload) in tiles {
        subtiles[usize::from(sub)] = Some(payload);
    }
    degrees[DEGREE] = Some(subtiles);
    write_rd5_container(VERSION, 0, 3, &degrees)
}

fn memory_source(bytes: Vec<u8>) -> Arc<dyn SegmentSource> {
    let mut source = MemorySegmentSource::new();
    source.insert(SEGMENT, bytes);
    Arc::new(source)
}

fn tile_store(
    source: Arc<dyn SegmentSource>,
    raw_bytes: usize,
    overlay_bytes: usize,
) -> Arc<FastTileStore> {
    Arc::new(FastTileStore::new(
        FastRd5Store::new(source, VERSION),
        raw_bytes,
        overlay_bytes,
    ))
}

fn test_profile(slow_factor: &str) -> Arc<CompiledProfile> {
    let lookups = LookupMetadata::parse(
        "---lookupversion:11\n---context:way\nhighway cycleway\nhighway residential\n\
         ---context:node\nbarrier gate\n",
    )
    .unwrap();
    let source = "
        ---context:global
        assign slow_factor = 2
        assign validForBikes = 1
        assign pass1coefficient = 1.5
        assign pass2coefficient = 0

        ---context:way
        assign costfactor = if highway=residential then slow_factor else 1
        assign priorityclassifier = 10

        ---context:node
        assign initialcost = if and barrier=gate not nodeaccessgranted=yes then slow_factor else 0
    ";
    Arc::new(
        CompiledProfile::compile(
            "test",
            source,
            Arc::new(lookups),
            &HashMap::from([("slow_factor".to_owned(), slow_factor.to_owned())]),
            false,
        )
        .unwrap(),
    )
}

#[derive(Clone, Copy)]
enum Road {
    Fast,
    Slow,
}

fn network(
    profile: &CompiledProfile,
    nodes: &[RawCoord],
    edges: &[(usize, usize, Road)],
) -> Arc<dyn SegmentSource> {
    let table = &profile.lookups.way;
    let encode_tags = |highway| {
        let mut data = table.new_lookup_data();
        table.add_tag_to_data("highway", highway, &mut data);
        table.encode(&data).unwrap()
    };
    let fast_tags = encode_tags("cycleway");
    let slow_tags = encode_tags("residential");

    let mut tiles = BTreeMap::<u16, Vec<usize>>::new();
    for (i, &coord) in nodes.iter().enumerate() {
        assert_eq!((coord.ilon / 1_000_000, coord.ilat / 1_000_000), (LON, LAT));
        tiles.entry(sub_idx(coord)).or_default().push(i);
    }
    memory_source(segment_bytes(tiles.into_iter().map(|(sub, mut ids)| {
        let base = nodes[ids[0]];
        let mut builder = MicroCacheBuilder::new(base.ilon / CELL, base.ilat / CELL, DIVISOR);
        ids.sort_unstable_by_key(|&i| builder.shrink_id(nodes[i].pack_id()));
        for i in ids {
            let from = nodes[i];
            let writer = builder.writer_mut();
            writer.write_bool(false);
            writer.write_i16(400);
            writer.write_var_bytes(None);
            for &(a, b, road) in edges {
                let (to, reverse) = if i == a {
                    (nodes[b], false)
                } else if i == b && sub_idx(nodes[a]) != sub {
                    (nodes[a], true)
                } else {
                    continue;
                };
                let tags = match road {
                    Road::Fast => &fast_tags,
                    Road::Slow => &slow_tags,
                };
                let size = writer.write_size_placeholder();
                writer.write_var_i32(to.ilon - from.ilon);
                writer.write_var_i32(to.ilat - from.ilat);
                writer.write_mode_and_desc(reverse, Some(tags));
                writer.inject_size(size);
            }
            builder.finish_node(from.pack_id());
        }
        (sub, builder.finish().encode().unwrap())
    })))
}

fn request(coords: &[RawCoord]) -> RoutingRequest {
    let mut req = RoutingRequest::new(
        coords
            .iter()
            .enumerate()
            .map(|(i, &coord)| WaypointInput::from_coord(format!("wp{i}"), coord))
            .collect(),
    );
    req.timeout_ms = None;
    req
}

fn real_request(coords: &[(f64, f64)]) -> RoutingRequest {
    request(
        &coords
            .iter()
            .map(|&(lon, lat)| RawCoord::from_lon_lat(lon, lat))
            .collect::<Vec<_>>(),
    )
}

#[derive(Debug, PartialEq, Eq)]
struct TrackSnapshot {
    cost: i32,
    distance: i32,
    ascend: i32,
    plain_ascend: i32,
    energy: i32,
    nodes: Vec<(RawCoord, i16, i32)>,
}

fn snapshot(track: &OsmTrack) -> TrackSnapshot {
    TrackSnapshot {
        cost: track.cost,
        distance: track.distance,
        ascend: track.ascend,
        plain_ascend: track.plain_ascend,
        energy: track.energy,
        nodes: track
            .nodes
            .iter()
            .map(|node| (node.coord, node.selev, node.cost))
            .collect(),
    }
}

fn fast_track(engine: &FastRoutingEngine, req: &RoutingRequest) -> OsmTrack {
    engine.route(req).expect("fast route").track.expect("track")
}

fn core_track(engine: &RoutingEngine, req: &RoutingRequest) -> OsmTrack {
    engine.route(req).expect("core route").track.expect("track")
}

fn assert_track_parity(fast: &OsmTrack, core: &OsmTrack) {
    assert_eq!(
        (
            fast.cost,
            fast.distance,
            fast.ascend,
            fast.plain_ascend,
            fast.energy
        ),
        (
            core.cost,
            core.distance,
            core.ascend,
            core.plain_ascend,
            core.energy
        )
    );
    assert_eq!(fast.nodes.len(), core.nodes.len());
    for (i, (a, b)) in fast.nodes.iter().zip(&core.nodes).enumerate() {
        assert_eq!(
            (a.coord, a.selev, a.cost),
            (b.coord, b.selev, b.cost),
            "node {i}"
        );
    }
}

#[test]
fn truncated_payload_after_deep_huffman_tree_is_corrupt() {
    // Preorder encoding of a left spine with an empty right leaf at every level.
    let mut bits = StatBitWriter::new();
    for _ in 0..16_384 {
        bits.encode_bit(true);
    }
    for _ in 0..=16_384 {
        bits.encode_bit(false);
        bits.encode_var_bits(0);
    }
    // A complete node tree and coder headers, followed by a node count with no records.
    bits.encode_bit(false);
    bits.encode_var_bits(0);
    for _ in 0..5 {
        bits.encode_var_bits(0);
    }
    bits.encode_noisy_number(64, 5);
    let source = memory_source(segment_bytes([(0, bits.finish())]));
    let (send, receive) = mpsc::sync_channel(1);
    let worker = thread::spawn(move || {
        let profile = CompiledFastProfile::compile(test_profile("2"));
        let result = tile_store(source, 0, 0).load_overlay(
            alloc_profile_cache_id(),
            &profile,
            LON,
            LAT,
            0,
            &mut Vec::new(),
            &mut profile.new_scratch(),
        );
        send.send(result).unwrap();
    });
    let result = receive
        .recv_timeout(Duration::from_secs(5))
        .expect("truncated micro-cache must return promptly");
    worker.join().unwrap();
    assert!(matches!(
        result,
        Err(MapAccessError::CorruptFile { detail, .. }) if detail.contains("node count")
    ));
}

#[derive(Debug)]
struct SparseSegment {
    prefix: Vec<u8>,
    logical_len: u64,
}

impl SegmentReader for SparseSegment {
    fn name(&self) -> &str {
        "E5_N50.rd5"
    }

    fn len(&self) -> u64 {
        self.logical_len
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), MapAccessError> {
        let start = usize::try_from(offset).unwrap();
        let data = self
            .prefix
            .get(start..start + buf.len())
            .expect("oversized payload must be rejected before attempting to read it");
        buf.copy_from_slice(data);
        Ok(())
    }
}

#[derive(Debug)]
struct SparseSource(Arc<SparseSegment>);

impl SegmentSource for SparseSource {
    fn open_segment(&self, base: &str) -> Result<Option<Arc<dyn SegmentReader>>, MapAccessError> {
        assert_eq!(base, SEGMENT);
        Ok(Some(Arc::clone(&self.0) as Arc<dyn SegmentReader>))
    }

    fn list_segments(&self) -> Vec<SegmentBounds> {
        Vec::new()
    }
}

#[test]
fn oversized_subtile_is_rejected_before_payload_allocation() {
    // Without a trailer the container uses an 80-by-80 subindex.
    let index_size = 80 * 80 * 4;
    let degree_size: u32 = index_size + 64 * 1024 * 1024 + 1;
    let logical_len = HEADER_SIZE as u64 + u64::from(degree_size);
    let mut prefix = Vec::new();
    for i in 0..25 {
        let end = if i < DEGREE {
            HEADER_SIZE as u64
        } else {
            logical_len
        };
        prefix.extend_from_slice(&((VERSION as u64) << 48 | end).to_be_bytes());
    }
    for _ in 0..80 * 80 {
        prefix.extend_from_slice(&degree_size.to_be_bytes());
    }
    let store = FastRd5Store::new(
        Arc::new(SparseSource(Arc::new(SparseSegment {
            prefix,
            logical_len,
        }))),
        VERSION,
    );
    let mut buffer = Vec::with_capacity(16);
    let capacity = buffer.capacity();
    assert!(matches!(
        store.read_sub_tile(LON, LAT, 0, &mut buffer),
        Err(MapAccessError::CorruptFile { detail, .. }) if detail.contains("maximum size")
    ));
    assert!(buffer.is_empty());
    assert_eq!(buffer.capacity(), capacity);
}

#[test]
fn bad_crc_empty_tile_and_missing_degree_are_distinct() {
    let mut bytes = segment_bytes([(0, vec![1, 2, 3])]);
    let last_crc_byte = bytes.len() - TRAILER_SIZE - 1;
    bytes[last_crc_byte] ^= 0x80;
    let store = FastRd5Store::new(memory_source(bytes), VERSION);
    let mut buffer = Vec::new();
    assert!(matches!(
        store.read_sub_tile(LON, LAT, 0, &mut buffer),
        Err(MapAccessError::Checksum { .. })
    ));
    assert!(matches!(
        store.read_sub_tile(LON, LAT, 1, &mut buffer),
        Ok(SubTileRead::EmptyTile { .. })
    ));
    assert!(matches!(
        store.read_sub_tile(LON, LAT + 1, 0, &mut buffer),
        Ok(SubTileRead::EmptyTile { .. })
    ));
    assert!(matches!(
        store.read_sub_tile(LON + 2, LAT, 0, &mut buffer),
        Ok(SubTileRead::MissingFile { filename }) if filename == "E10_N50.rd5"
    ));
}

fn matched(coord: RawCoord, a: RawCoord, b: RawCoord) -> MatchedWaypoint {
    let mut wp = MatchedWaypoint::new("endpoint", coord);
    wp.crosspoint = Some(coord);
    wp.node1 = Some(a);
    wp.node2 = Some(b);
    wp
}

#[test]
fn parallel_boundary_arcs_bind_and_route_in_both_load_orders() {
    let profile = test_profile("8");
    let [start, a, b, end] = [
        point(CELL - 5_000, 10_000),
        point(CELL - 2_000, 10_000),
        point(CELL + 2_000, 10_000),
        point(CELL + 5_000, 10_000),
    ];
    let nodes = [start, a, b, end];
    let fast_only = [(0, 1, Road::Fast), (1, 2, Road::Fast), (2, 3, Road::Fast)];
    let with_parallel = [
        (0, 1, Road::Fast),
        (1, 2, Road::Slow),
        (1, 2, Road::Fast),
        (2, 3, Road::Fast),
    ];
    let start_cp = point(CELL - 4_000, 10_000);
    let end_cp = point(CELL + 4_000, 10_000);
    let req = request(&[start_cp, end_cp]);
    let control = FastRoutingEngine::new(network(&profile, &nodes, &fast_only), profile.clone());
    let control_cost = fast_track(&control, &req).cost;
    let store = tile_store(
        network(&profile, &nodes, &with_parallel),
        64 * 1024,
        64 * 1024,
    );
    let compiled = CompiledFastProfile::compile(profile.clone());
    let profile_id = alloc_profile_cache_id();

    for order in [[a, b], [b, a]] {
        let mut graph = QueryGraph::new(&store, profile_id, &compiled);
        let mut eval = compiled.new_scratch();
        for coord in order {
            graph
                .ensure_tile_for(coord.ilon, coord.ilat, &mut Vec::new(), &mut eval)
                .unwrap()
                .expect("fixture tile");
        }
        let left = graph.find_loaded_node(a).unwrap();
        let right = graph.find_loaded_node(b).unwrap();
        assert_eq!(graph.ext_edges.len(), 2, "order {order:?}");
        assert_eq!(graph.ext_adj_for(left).len(), 2);
        assert_eq!(graph.ext_adj_for(right).len(), 2);
        let mut costs = Vec::new();
        for edge in &graph.ext_edges {
            assert!(edge.is_complete(), "order {order:?}: {edge:?}");
            assert_eq!((edge.n1, edge.n2), (left, right));
            for (source, target) in [(left, right), (right, left)] {
                let arc = graph.resolve_arc(source, edge.dir_arc(source)).unwrap();
                assert_eq!(arc.target, target);
            }
            costs.push(
                graph
                    .link_info(edge.owner_tile, edge.owner_raw_link)
                    .2
                    .fwd
                    .cost_factor as i32,
            );
        }
        costs.sort_unstable();
        assert_eq!(costs, [1, 8]);
        assert_ne!(
            graph.ext_edges[0].dir_arc_base,
            graph.ext_edges[1].dir_arc_base
        );

        let from = matched(start_cp, start, a);
        let to = matched(end_cp, b, end);
        for (from, to) in [(&from, &to), (&to, &from)] {
            let mut ctx = SearchContext::new(
                profile.clone(),
                RoutingConfig::from_profile(&profile, &req),
                Vec::new(),
                None,
            );
            let outcome = run_bidir_astar_std(
                from,
                to,
                0.0,
                None,
                &mut ctx,
                &mut graph,
                &compiled,
                &mut SearchScratch::new(),
                &mut SearchScratch::new(),
                &mut eval,
                &mut NodePairSet::new(),
                &Arc::new(AtomicBool::new(false)),
                None,
            )
            .unwrap();
            let AstarOutcome::Found(guide) = outcome else {
                panic!("parallel road search failed for {order:?}: {outcome:?}");
            };
            assert_eq!(guide.total_cost, control_cost, "order {order:?}");
            let external: Vec<_> = guide
                .steps
                .iter()
                .map(|step| graph.resolve_arc(step.source, step.dir_arc).unwrap())
                .filter(|arc| arc.internal_edge_id.is_none())
                .collect();
            assert_eq!(external.len(), 1);
            let arc = external[0];
            let props = graph.link_info(arc.owner_tile, arc.raw_link_idx).2;
            assert_eq!(props.fwd.cost_factor.to_bits(), 1.0_f32.to_bits());
        }
    }
}

fn tag_pair(table: &brouter_expressions::LookupTable, key: &str, value: &str) -> TagPair {
    let key = table.name_idx(key).unwrap();
    TagPair {
        key: key as u16,
        val: table.value_idx(key, value).unwrap() as i32,
    }
}

fn way_bits(props: DirWayProps) -> ([u32; 13], [i32; 6], u8) {
    (
        [
            props.cost_factor,
            props.eff_uphill_cf,
            props.eff_downhill_cf,
            props.turn_cost,
            props.initial_cost,
            props.initial_classifier,
            props.max_speed,
            props.min_speed,
            props.max_speed_explicit,
            props.uphill_cutoff_10k,
            props.downhill_cutoff_10k,
            props.uphill_max_slope_10k,
            props.downhill_max_slope_10k,
        ]
        .map(f32::to_bits),
        [
            props.priority_classifier,
            props.classifier_mask,
            props.uphill_cost_div,
            props.downhill_cost_div,
            props.uphill_max_slope_div,
            props.downhill_max_slope_div,
        ],
        props.flags,
    )
}

#[test]
fn one_eval_scratch_keeps_way_and_node_caches_profile_local() {
    let cheap = CompiledFastProfile::compile(test_profile("1.25"));
    let expensive = CompiledFastProfile::compile(test_profile("7.5"));
    let lookups = &cheap.source_profile().lookups;
    let way = [tag_pair(&lookups.way, "highway", "residential")];
    let node = [tag_pair(&lookups.node, "barrier", "gate")];
    let mut shared = cheap.new_scratch();

    for (profile, factor) in [(&cheap, 1.25_f32), (&expensive, 7.5), (&cheap, 1.25)] {
        let mut fresh = profile.new_scratch();
        let mut expected_foreign = Vec::new();
        let mut shared_foreign = Vec::new();
        for _ in 0..2 {
            let (expected_id, expected) =
                profile.evaluate_way_tags_with_id(&mut fresh, &way, &mut expected_foreign);
            let (id, actual) =
                profile.evaluate_way_tags_with_id(&mut shared, &way, &mut shared_foreign);
            assert_ne!(id, 0, "way must enter the tag cache");
            assert_eq!(id, expected_id);
            assert_eq!(actual.fwd.cost_factor.to_bits(), factor.to_bits());
            assert_eq!(way_bits(actual.fwd), way_bits(expected.fwd));
            assert_eq!(way_bits(actual.rev), way_bits(expected.rev));
            assert_eq!(
                (
                    actual.access_type,
                    actual.allow_start_way,
                    actual.fwd_foreign_off,
                    actual.rev_foreign_off
                ),
                (
                    expected.access_type,
                    expected.allow_start_way,
                    expected.fwd_foreign_off,
                    expected.rev_foreign_off
                )
            );
        }
        let bits = |outputs: Vec<f32>| outputs.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(shared_foreign), bits(expected_foreign));
        let node_bits = |output: brouter_fast::NodeEvalResult| {
            (
                output.initial_cost.to_bits(),
                output.max_speed.to_bits(),
                output.crossing_class,
            )
        };
        let expected = profile.evaluate_node_tags_both_cached(&mut fresh, &node, 3);
        for _ in 0..2 {
            let actual = profile.evaluate_node_tags_both_cached(&mut shared, &node, 3);
            assert_eq!(actual.0.initial_cost.to_bits(), factor.to_bits());
            assert_eq!(
                [node_bits(actual.0), node_bits(actual.1)],
                [node_bits(expected.0), node_bits(expected.1)]
            );
        }
    }
}

fn corridor() -> (Arc<CompiledProfile>, Arc<dyn SegmentSource>, Vec<RawCoord>) {
    let profile = test_profile("1.25");
    let nodes: Vec<_> = (0..18).map(|i| point(i * CELL + 12_000, 12_000)).collect();
    let edges: Vec<_> = (0..nodes.len() - 1)
        .map(|i| (i, i + 1, Road::Slow))
        .collect();
    let source = network(&profile, &nodes, &edges);
    (profile, source, nodes)
}

#[test]
fn flat_mld_link_cost_rounds_once() {
    let start = point(1_000, 1_000);
    let end = point(2_000, 1_000);
    let key = TileKey {
        lon_degree: LON,
        lat_degree: LAT,
        sub_idx: sub_idx(start),
    };
    let raw = decode_raw_tile(&[], key, start.ilon / CELL, start.ilat / CELL, DIVISOR, 0).unwrap();
    let link = RawLink {
        n1: 0,
        n2: 1,
        way_tag_id: 0,
        geom_len: 0,
        geom_start: 0,
        flags: 0,
        _pad: [0; 3],
    };
    let props = DirWayProps {
        cost_factor: 1.0,
        ..Default::default()
    };
    let config = RoutingConfig::from_profile(&test_profile("1"), &request(&[start, end]));
    let cost = guide_std_arc_cost(
        &raw, &link, &props, start.ilon, start.ilat, 0, end.ilon, end.ilat, 0, false, &config,
    );
    let distance = raw.distance_rounded(start.ilon, start.ilat, end.ilon, end.ilat);
    assert_eq!(cost, Some(distance as u32));
}

#[test]
fn zero_timeout_uses_the_mock_clock_on_short_and_two_stage_routes() {
    let (profile, source, nodes) = corridor();
    let calls = Arc::new(AtomicU64::new(0));
    let clock_calls = Arc::clone(&calls);
    let engine = FastRoutingEngine::new(source, profile).with_now_ms(Arc::new(move || {
        clock_calls.fetch_add(1, Ordering::Relaxed)
    }));

    for (end, two_stage, max_calls) in [(nodes[3], false, 2), (nodes[17], true, 3)] {
        assert_eq!(nodes[0].distance_to(end) >= 25_000.0, two_stage);
        let mut req = request(&[nodes[0], end]);
        let track = fast_track(&engine, &req);
        assert_eq!(track.distance >= 25_000, two_stage);
        calls.store(0, Ordering::Relaxed);
        req.timeout_ms = Some(0);
        let result = engine.route(&req);
        assert!(
            matches!(result, Err(RoutingError::Timeout(0))),
            "{result:?}"
        );
        assert!((2..=max_calls).contains(&calls.load(Ordering::Relaxed)));
    }
}

#[test]
fn two_stage_timeout_carries_the_first_stage_time_into_refinement() {
    let (profile, source, nodes) = corridor();
    let calls = Arc::new(AtomicU64::new(0));
    let clock_calls = Arc::clone(&calls);
    let engine = FastRoutingEngine::new(source, profile).with_now_ms(Arc::new(move || {
        match clock_calls.fetch_add(1, Ordering::Relaxed) {
            // Outer start, guide deadline start, and the guide's three checks.
            0..=4 => 0,
            // Guide elapsed time and refinement deadline start.
            5..=6 => 4,
            // Three milliseconds in refinement exhaust the two remaining milliseconds.
            _ => 7,
        }
    }));
    let mut req = request(&[nodes[0], nodes[17]]);
    req.timeout_ms = Some(6);
    assert!(matches!(engine.route(&req), Err(RoutingError::Timeout(6))));
    assert!(
        calls.load(Ordering::Relaxed) >= 8,
        "refinement must check its deadline"
    );
}

#[test]
fn a_cancelled_search_returns_cancelled_and_can_be_retried() {
    let (profile, source, nodes) = corridor();
    let engine = FastRoutingEngine::new(source, profile);
    let req = request(&[nodes[0], nodes[17]]);
    let cancel = engine.cancel_handle();
    cancel.store(true, Ordering::Release);
    assert!(matches!(engine.route(&req), Err(RoutingError::Cancelled)));
    cancel.store(false, Ordering::Release);
    assert!(fast_track(&engine, &req).distance >= 25_000);
}

fn check_shared_store(
    source: Arc<dyn SegmentSource>,
    profiles: [Arc<CompiledProfile>; 3],
    jobs: [(usize, RoutingRequest); 6],
) {
    // Keep the shared store cold for the first concurrent iteration.
    let serial = profiles
        .each_ref()
        .map(|profile| FastRoutingEngine::new(source.clone(), profile.clone()));
    let expected = jobs
        .each_ref()
        .map(|(profile, req)| snapshot(&fast_track(&serial[*profile], req)));
    let compiled = profiles.map(|profile| {
        (
            Arc::new(CompiledFastProfile::compile(profile)),
            alloc_profile_cache_id(),
        )
    });
    let store = tile_store(source, 8 * 1024 * 1024, 8 * 1024 * 1024);
    let barrier = Barrier::new(jobs.len());
    thread::scope(|scope| {
        let barrier = &barrier;
        let workers: Vec<_> = jobs
            .into_iter()
            .zip(expected)
            .enumerate()
            .map(|(i, ((profile_idx, req), expected))| {
                let store = Arc::clone(&store);
                let (profile, cache_id) = compiled[profile_idx].clone();
                scope.spawn(move || {
                    let engine =
                        FastRoutingEngine::with_store_and_compiled(store, profile, cache_id);
                    let mut search = SearchScratch::new();
                    let mut eval = engine.compiled_profile().new_scratch();
                    barrier.wait();
                    for pass in 0..3 {
                        let track = engine
                            .route_with_scratch(&req, &mut search, &mut eval)
                            .expect("concurrent route")
                            .track
                            .unwrap();
                        assert_eq!(snapshot(&track), expected, "worker {i}, pass {pass}");
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("concurrent routing worker panicked");
        }
    });
}

#[test]
fn six_threads_route_deterministically_on_a_shared_synthetic_store() {
    let (_, source, nodes) = corridor();
    let profiles = [test_profile("1"), test_profile("3"), test_profile("5")];
    let probe = request(&[nodes[2], nodes[8]]);
    let costs = profiles.each_ref().map(|profile| {
        fast_track(
            &FastRoutingEngine::new(source.clone(), profile.clone()),
            &probe,
        )
        .cost
    });
    assert!(costs[0] < costs[1] && costs[1] < costs[2]);
    let jobs = std::array::from_fn(|i| {
        let (from, to) = if i % 2 == 0 { (i, i + 10) } else { (i + 10, i) };
        (i % profiles.len(), request(&[nodes[from], nodes[to]]))
    });
    check_shared_store(source, profiles, jobs);
}

fn file_profile(
    lookups: &Arc<LookupMetadata>,
    name: &str,
    overrides: &[(&str, &str)],
) -> Arc<CompiledProfile> {
    let overrides = overrides
        .iter()
        .map(|&(key, value)| (key.to_owned(), value.to_owned()))
        .collect();
    Arc::new(
        CompiledProfile::from_file(
            Path::new("fixtures/profiles2").join(format!("{name}.brf")),
            lookups.clone(),
            &overrides,
        )
        .unwrap(),
    )
}

fn file_lookups() -> Arc<LookupMetadata> {
    Arc::new(LookupMetadata::from_file("fixtures/profiles2/lookups.dat").unwrap())
}

fn real_segments_dir() -> Option<std::path::PathBuf> {
    ["segments-full", "../segments-full"]
        .into_iter()
        .map(std::path::PathBuf::from)
        .find(|d| d.join("E5_N50.rd5").exists())
}

#[test]
fn six_threads_route_deterministically_on_a_shared_real_store() {
    let Some(seg_dir) = real_segments_dir() else {
        return;
    };
    let source = Arc::new(FileSegmentSource::new(seg_dir));
    let lookups = file_lookups();
    let profiles = [
        file_profile(&lookups, "trekking", &[("avoid_unsafe", "0")]),
        file_profile(&lookups, "trekking", &[("avoid_unsafe", "1")]),
        file_profile(&lookups, "fastbike", &[]),
    ];
    let center = (8.6821, 50.1109);
    let ends = [
        (8.6512, 50.1155),
        (8.6650, 50.1140),
        (8.6700, 50.1250),
        (8.7102, 50.1149),
        (8.6821, 50.1325),
        (8.6406, 50.1077),
    ];
    let jobs = std::array::from_fn(|i| {
        let coords = if i % 2 == 0 {
            [center, ends[i]]
        } else {
            [ends[i], center]
        };
        (i % profiles.len(), real_request(&coords))
    });
    check_shared_store(source, profiles, jobs);
}

fn diamond() -> (Arc<CompiledProfile>, Arc<dyn SegmentSource>, [RawCoord; 6]) {
    let profile = test_profile("1.5");
    let nodes = [
        point(1_000, 10_000),
        point(3_000, 10_000),
        point(7_000, 11_500),
        point(7_000, 7_000),
        point(11_000, 10_000),
        point(13_000, 10_000),
    ];
    let edges = [
        (0, 1, Road::Fast),
        (1, 2, Road::Fast),
        (2, 4, Road::Fast),
        (1, 3, Road::Slow),
        (3, 4, Road::Slow),
        (4, 5, Road::Fast),
    ];
    let source = network(&profile, &nodes, &edges);
    (profile, source, nodes)
}

#[test]
fn weighted_nogos_match_core_and_reroute_the_preferred_branch() {
    let (profile, source, [start, _, north, south, _, end]) = diamond();
    let core = RoutingEngine::new(source.clone(), profile.clone());
    let fast = FastRoutingEngine::new(source, profile);
    let mut req = request(&[start, end]);
    let baseline = fast_track(&fast, &req);
    assert_track_parity(&baseline, &core_track(&core, &req));
    assert!(baseline.nodes.iter().any(|node| node.coord == north));

    for weight in [500.0, -1.0] {
        req.nogos = vec![NogoArea::circle("north", north, 60.0, Some(weight))];
        let expected = core_track(&core, &req);
        let actual = fast_track(&fast, &req);
        assert_track_parity(&actual, &expected);
        assert!(
            actual.nodes.iter().any(|node| node.coord == south),
            "weight {weight}"
        );
        assert!(
            actual.nodes.iter().all(|node| node.coord != north),
            "weight {weight}"
        );
        assert!(actual.cost > baseline.cost, "weight {weight}");
    }

    // Both branches use the approach road. A positive weight must still allow passage.
    req.nogos = vec![NogoArea::circle(
        "approach",
        point(2_000, 10_000),
        25.0,
        Some(500.0),
    )];
    let actual = fast_track(&fast, &req);
    assert_track_parity(&actual, &core_track(&core, &req));
    assert_eq!(actual.distance, baseline.distance);
    assert!(actual.nodes.iter().any(|node| node.coord == north));
    assert!(actual.cost > baseline.cost);
}

fn assert_voice_parity(fast: &OsmTrack, core: &OsmTrack) {
    let fast = &fast
        .voice_hints
        .as_ref()
        .expect("fast voice hint list")
        .list;
    let core = &core
        .voice_hints
        .as_ref()
        .expect("core voice hint list")
        .list;
    assert_eq!(fast.len(), core.len());
    for (a, b) in fast.iter().zip(core) {
        assert_eq!(
            (
                a.coord,
                a.cmd,
                a.index_in_track,
                a.roundabout_exit,
                a.angle.to_bits(),
                a.distance_to_next.to_bits()
            ),
            (
                b.coord,
                b.cmd,
                b.index_in_track,
                b.roundabout_exit,
                b.angle.to_bits(),
                b.distance_to_next.to_bits()
            )
        );
    }
}

#[test]
fn hard_nogo_removes_the_junction_detour_from_voice_hints() {
    let (profile, source, [start, junction, _, south, _, end]) = diamond();
    let core = RoutingEngine::new(source.clone(), profile.clone());
    let fast = FastRoutingEngine::new(source, profile);
    let mut req = request(&[start, end]);
    req.turn_instruction_mode = Some(TurnInstructionMode::OsmAndStyle);
    let before = fast_track(&fast, &req);
    assert_voice_parity(&before, &core_track(&core, &req));
    assert!(before.detour_map.contains_key(&junction.pack_id()));
    assert!(
        before
            .voice_hints
            .as_ref()
            .unwrap()
            .list
            .iter()
            .any(|hint| hint.coord == junction),
        "the unblocked junction must produce a hint"
    );

    req.nogos.push(NogoArea::circle("south", south, 60.0, None));
    let after = fast_track(&fast, &req);
    let expected = core_track(&core, &req);
    assert_track_parity(&after, &expected);
    assert_voice_parity(&after, &expected);
    assert_eq!(snapshot(&before), snapshot(&after));
    assert!(!after.detour_map.contains_key(&junction.pack_id()));
    assert!(
        after
            .voice_hints
            .as_ref()
            .unwrap()
            .list
            .iter()
            .all(|hint| hint.coord != junction),
        "the blocked branch must not produce a junction hint"
    );
}

#[test]
fn same_segment_snaps_preserve_both_endpoint_orders() {
    let profile = test_profile("2");
    let source = network(
        &profile,
        &[point(1_000, 10_000), point(10_000, 10_000)],
        &[(0, 1, Road::Fast)],
    );
    let core = RoutingEngine::new(source.clone(), profile.clone());
    let fast = FastRoutingEngine::new(source, profile);
    let a = point(2_000, 10_025);
    let b = point(8_000, 9_975);
    let snapped_a = point(2_000, 10_000);
    let snapped_b = point(8_000, 10_000);
    for (from, to, snapped_from, snapped_to) in
        [(a, b, snapped_a, snapped_b), (b, a, snapped_b, snapped_a)]
    {
        let req = request(&[from, to]);
        let actual = fast_track(&fast, &req);
        assert_track_parity(&actual, &core_track(&core, &req));
        assert_eq!(actual.nodes.first().unwrap().coord, snapped_from);
        assert_eq!(actual.nodes.last().unwrap().coord, snapped_to);
        assert!(actual.distance > 0);
        assert_eq!(actual.nodes.len(), 2);
    }
}

#[test]
fn disconnected_waypoint_recovers_without_blacklisting_main_or_island_roads() {
    let profile = test_profile("2");
    let nodes = [
        point(1_000, 10_000),
        point(5_000, 10_000),
        point(8_000, 10_000),
        point(11_000, 10_000),
        point(8_500, 10_250),
        point(10_500, 10_250),
    ];
    let source = network(
        &profile,
        &nodes,
        &[
            (0, 1, Road::Fast),
            (1, 2, Road::Fast),
            (2, 3, Road::Fast),
            (4, 5, Road::Fast),
        ],
    );
    let core = RoutingEngine::new(source.clone(), profile.clone());
    let fast = FastRoutingEngine::new(source, profile);
    let on_island = point(9_000, 10_250);
    let on_main = point(9_000, 10_000);
    let from = point(2_000, 10_000);
    assert_eq!(
        fast.point_info(on_island, 100.0).unwrap().snapped,
        on_island
    );

    let clean_req = request(&[from, on_main]);
    let expected_main = fast_track(&fast, &clean_req);
    let island_req = request(&[from, on_island]);
    let recovered = fast_track(&fast, &island_req);
    assert_track_parity(&recovered, &core_track(&core, &island_req));
    assert_eq!(recovered.matched_waypoints[1].crosspoint, Some(on_main));
    assert_eq!(snapshot(&recovered), snapshot(&expected_main));
    assert_eq!(
        snapshot(&fast_track(&fast, &clean_req)),
        snapshot(&expected_main)
    );

    let island_only = request(&[on_island, point(10_000, 10_250)]);
    let island = fast_track(&fast, &island_only);
    assert_track_parity(&island, &core_track(&core, &island_only));
    assert!(
        island
            .nodes
            .iter()
            .all(|node| node.coord.ilat == on_island.ilat)
    );
}

#[test]
fn exact_compat_matches_core_on_medium_hilly_and_long_routes() {
    let Some(seg_dir) = real_segments_dir() else {
        return;
    };
    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&seg_dir));
    let lookups = file_lookups();
    for (name, profile_name, coords, required) in [
        (
            "frankfurt_wiesbaden",
            "trekking",
            [(8.6821, 50.1109), (8.2398, 50.0782)],
            None,
        ),
        (
            "freiburg_titisee_mtb",
            "mtb",
            [(7.8421, 47.9990), (8.1558, 47.9022)],
            Some("E5_N45.rd5"),
        ),
        (
            "frankfurt_nuremberg_car",
            "car-vario",
            [(8.6821, 50.1109), (11.0767, 49.4521)],
            Some("E10_N45.rd5"),
        ),
    ] {
        if required.is_some_and(|file| !seg_dir.join(file).exists()) {
            continue;
        }
        let profile = file_profile(&lookups, profile_name, &[]);
        let core = RoutingEngine::new(source.clone(), profile.clone());
        let fast =
            FastRoutingEngine::new(source.clone(), profile).with_policy(SearchPolicy::ExactCompat);
        let req = real_request(&coords);
        let expected = core
            .route(&req)
            .unwrap_or_else(|err| panic!("core {name}: {err}"))
            .track
            .unwrap();
        let actual = fast
            .route(&req)
            .unwrap_or_else(|err| panic!("ExactCompat {name}: {err}"))
            .track
            .unwrap();
        assert_track_parity(&actual, &expected);
    }
}

#[test]
fn tiny_lru_evicts_tiles_and_preserves_route_results_with_or_without_raw_cache() {
    let (profile, source, nodes) = corridor();
    let compiled = CompiledFastProfile::compile(profile.clone());
    let cache_id = alloc_profile_cache_id();
    let mut scratch = compiled.new_scratch();
    let mut buffer = Vec::new();
    let mut load = |store: &FastTileStore, coord: RawCoord| {
        let result = store.load_overlay(
            cache_id,
            &compiled,
            LON,
            LAT,
            sub_idx(coord),
            &mut buffer,
            &mut scratch,
        );
        let TileLoadResult::Loaded(overlay) = result.unwrap() else {
            panic!("expected corridor tile at {coord:?}");
        };
        overlay
    };
    let uncached = tile_store(source.clone(), 0, 0);
    // Interior tiles have identical layouts. Fit exactly two so a third forces eviction.
    let sample = load(&uncached, nodes[1]);
    let raw_bytes = sample.raw.approx_bytes;
    let overlay_bytes = sample.approx_bytes;
    assert!(2 * (raw_bytes + overlay_bytes) <= 64 * 1024);
    let baseline = FastRoutingEngine::with_store(uncached, profile.clone());
    let routes = [
        request(&[nodes[0], nodes[17]]),
        request(&[nodes[16], nodes[2]]),
        request(&[nodes[3], nodes[12]]),
    ];
    let expected = routes
        .each_ref()
        .map(|req| snapshot(&fast_track(&baseline, req)));

    for raw_budget in [0, 2 * raw_bytes] {
        let overlay_budget = 2 * (overlay_bytes + if raw_budget == 0 { raw_bytes } else { 0 });
        let store = tile_store(source.clone(), raw_budget, overlay_budget);
        let [a, b, c] = [nodes[1], nodes[2], nodes[3]];
        let first = load(&store, a);
        let second = load(&store, b);
        assert!(Arc::ptr_eq(&load(&store, a), &first), "overlay cache hit");
        load(&store, c);
        assert!(
            Arc::ptr_eq(&load(&store, a), &first),
            "recent tile must survive"
        );
        let reloaded = load(&store, b);
        assert!(
            !Arc::ptr_eq(&reloaded, &second),
            "least recently used tile must be evicted"
        );
        assert_eq!(
            Arc::ptr_eq(&reloaded.raw, &second.raw),
            raw_budget > 0,
            "an overlay miss can reuse a retained raw tile"
        );

        let engine = FastRoutingEngine::with_store(store.clone(), profile.clone());
        for pass in 0..4 {
            for (req, expected) in routes.iter().zip(&expected) {
                let actual = fast_track(&engine, req);
                assert_eq!(
                    &snapshot(&actual),
                    expected,
                    "raw budget {raw_budget}, pass {pass}"
                );
            }
        }
        let after = load(&store, b);
        assert!(!Arc::ptr_eq(&after, &reloaded));
        assert!(!Arc::ptr_eq(&after.raw, &reloaded.raw));
    }
}
