//! Profile-independent micro-tile decoding.

use std::mem::{size_of, size_of_val};

use brouter_mapaccess::{MapAccessError, TurnRestriction};
use brouter_util::RawCoord;

use crate::rd5::{FlatHuffmanDecoder, StatBitReader64};
use crate::types::{
    LINK_FLAG_EXTERNAL, LINK_FLAG_REVERSE, RawLink, RawNode, RawTile, TagSliceRef, TileKey,
    TransferPoint, unpack_morton,
};

pub fn decode_raw_tile(
    encoded: &[u8],
    key: TileKey,
    lon_idx: i32,
    lat_idx: i32,
    divisor: i32,
    elevation_type: u8,
) -> Result<RawTile, MapAccessError> {
    if !(1..=1_000_000).contains(&divisor) {
        return Err(corrupt_tile(format!("invalid tile divisor: {divisor}")));
    }
    let cell_size = 1_000_000 / divisor;
    let lat_base = lat_idx.saturating_mul(cell_size).clamp(0, 179_999_999);
    let b0 = (lat_base / 100_000).clamp(0, 1799);
    let scale_base_lat = b0 * 100_000;
    let scale0 = brouter_util::lon_lat_to_meter_scales(scale_base_lat);
    let scale1 = brouter_util::lon_lat_to_meter_scales(((b0 + 1).min(1799)) * 100_000);

    if encoded.is_empty() {
        return Ok(RawTile {
            key,
            lon_idx,
            lat_idx,
            divisor,
            elevation_type,
            morton_ids: Box::default(),
            nodes: Box::default(),
            links: Box::default(),
            ext_coords: Box::default(),
            transfer_points: Box::default(),
            way_tag_pairs: Box::default(),
            way_tag_slices: Box::new([TagSliceRef::default()]),
            node_tag_pairs: Box::default(),
            node_tag_slices: Box::new([TagSliceRef::default()]),
            restrictions: Box::default(),
            scale_base_lat,
            scale0,
            scale1,
            approx_bytes: size_of::<RawTile>() + 2 * size_of::<TagSliceRef>(),
        });
    }

    let mut bc = StatBitReader64::new(encoded);
    let way_huff = FlatHuffmanDecoder::from_reader(bc.inner_mut())?;
    let node_huff = FlatHuffmanDecoder::from_reader(bc.inner_mut())?;
    let node_idx_bits = bc.decode_noisy_diff_coder()?;
    let node_ele_bits = bc.decode_noisy_diff_coder()?;
    let ext_lon_bits = bc.decode_noisy_diff_coder()?;
    let ext_lat_bits = bc.decode_noisy_diff_coder()?;
    let trans_ele_bits = bc.decode_noisy_diff_coder()?;

    let size = bc.decode_noisy_number(5) as usize;
    // A node needs at least four bits for its features, elevation and link count.
    if size > bc.inner().remaining_bits() / 4 {
        return Err(corrupt_tile(format!("node count exceeds payload: {size}")));
    }
    let mut morton_ids = vec![0; size];
    bc.decode_sorted_array(&mut morton_ids, 29);

    let cell_size = 1_000_000 / divisor;
    let lon_base = lon_idx.wrapping_mul(cell_size);
    let lat_base = lat_idx.wrapping_mul(cell_size);
    let mut nodes: Vec<_> = morton_ids
        .iter()
        .map(|&id| {
            let (dlon, dlat) = unpack_morton(id);
            RawNode {
                coord: RawCoord::new(lon_base.wrapping_add(dlon), lat_base.wrapping_add(dlat)),
                tr_start: 0,
                selev: 0,
                node_tag_id: 0,
                tr_len: 0,
                flags: 0,
            }
        })
        .collect();

    let _net_data_size = bc.decode_noisy_number(10);
    let mut links = Vec::with_capacity(size);
    let mut ext_coords = Vec::new();
    let mut transfer_points = Vec::with_capacity(size);
    let mut restrictions = Vec::new();
    let mut selev = 0i32;

    for n in 0..size {
        if bc.inner().past_end() {
            return Err(corrupt_tile("truncated micro-cache payload"));
        }
        let coord = nodes[n].coord;
        let tr_start = restrictions.len();
        decode_restrictions(&mut bc, coord, &mut restrictions)?;
        selev = selev.wrapping_add(bc.decode_noisy_diff(node_ele_bits));
        let node_tag_id = node_huff.decode_id(bc.inner_mut());
        nodes[n].selev = selev as i16;
        nodes[n].node_tag_id = node_tag_id;
        nodes[n].tr_start = pool_offset(tr_start)?;
        nodes[n].tr_len = u16::try_from(restrictions.len() - tr_start)
            .map_err(|_| corrupt_tile("too many restrictions on one node"))?;

        let link_count = bc.decode_noisy_number(1) as usize;
        if link_count > bc.inner().remaining_bits() / 2 {
            return Err(corrupt_tile(format!(
                "link count exceeds payload: {link_count}"
            )));
        }
        for _ in 0..link_count {
            let diff = bc.decode_noisy_diff(node_idx_bits);
            let target = n as i64 + i64::from(diff);
            if !(0..size as i64).contains(&target) {
                return Err(corrupt_tile(format!(
                    "internal node index out of range: {target}"
                )));
            }
            let target = target as usize;
            let (flags, dlon, dlat) = if target == n {
                let reverse = u8::from(bc.decode_bit());
                let dlon = bc.decode_noisy_diff(ext_lon_bits);
                let dlat = bc.decode_noisy_diff(ext_lat_bits);
                (
                    LINK_FLAG_EXTERNAL | (reverse * LINK_FLAG_REVERSE),
                    dlon,
                    dlat,
                )
            } else {
                let other = nodes[target].coord;
                (
                    0,
                    other.ilon.wrapping_sub(coord.ilon),
                    other.ilat.wrapping_sub(coord.ilat),
                )
            };

            let way_tag_id = way_huff.decode_id(bc.inner_mut());
            let geom_start = transfer_points.len();
            if flags & LINK_FLAG_REVERSE == 0 {
                let count = bc.decode_var_bits();
                if count as usize > bc.inner().remaining_bits() / 3 {
                    return Err(corrupt_tile(format!(
                        "geometry point count exceeds payload: {count}"
                    )));
                }
                if way_tag_id != 0 && count > u16::MAX as u32 {
                    return Err(corrupt_tile(format!(
                        "too many geometry points on one link: {count}"
                    )));
                }
                let mut dlon_remaining = dlon;
                let mut dlat_remaining = dlat;
                let mut point = TransferPoint {
                    coord,
                    selev: selev as i16,
                    _pad: 0,
                };
                for remaining in (2..=count as i32 + 1).rev() {
                    let step_lon = bc.decode_predicted_value(dlon_remaining / remaining);
                    let step_lat = bc.decode_predicted_value(dlat_remaining / remaining);
                    dlon_remaining = dlon_remaining.wrapping_sub(step_lon);
                    dlat_remaining = dlat_remaining.wrapping_sub(step_lat);
                    let step_ele = bc.decode_noisy_diff(trans_ele_bits);
                    if way_tag_id != 0 {
                        point.coord.ilon = point.coord.ilon.wrapping_add(step_lon);
                        point.coord.ilat = point.coord.ilat.wrapping_add(step_lat);
                        point.selev = point.selev.wrapping_add(step_ele as i16);
                        transfer_points.push(point);
                    }
                }
            }

            // Empty way leaves carry geometry bits but produce no link in the reference graph.
            if way_tag_id != 0 {
                let n2 = if flags & LINK_FLAG_EXTERNAL != 0 {
                    let index = pool_offset(ext_coords.len())?;
                    ext_coords.push(RawCoord::new(
                        coord.ilon.wrapping_add(dlon),
                        coord.ilat.wrapping_add(dlat),
                    ));
                    index
                } else {
                    target as u32
                };
                links.push(RawLink {
                    n1: n as u32,
                    n2,
                    way_tag_id,
                    geom_len: (transfer_points.len() - geom_start) as u16,
                    geom_start: pool_offset(geom_start)?,
                    flags,
                    _pad: [0; 3],
                });
            }
        }
    }

    if bc.inner().past_end() {
        return Err(corrupt_tile("truncated micro-cache payload"));
    }
    let (way_tag_pairs, way_tag_slices) = way_huff.into_parts();
    let (node_tag_pairs, node_tag_slices) = node_huff.into_parts();
    let approx_bytes = size_of::<RawTile>()
        + size_of_val(&morton_ids[..])
        + size_of_val(&nodes[..])
        + size_of_val(&links[..])
        + size_of_val(&ext_coords[..])
        + size_of_val(&transfer_points[..])
        + size_of_val(&*way_tag_pairs)
        + size_of_val(&*way_tag_slices)
        + size_of_val(&*node_tag_pairs)
        + size_of_val(&*node_tag_slices)
        + size_of_val(&restrictions[..]);

    Ok(RawTile {
        key,
        lon_idx,
        lat_idx,
        divisor,
        elevation_type,
        morton_ids: morton_ids.into_boxed_slice(),
        nodes: nodes.into_boxed_slice(),
        links: links.into_boxed_slice(),
        ext_coords: ext_coords.into_boxed_slice(),
        transfer_points: transfer_points.into_boxed_slice(),
        way_tag_pairs,
        way_tag_slices,
        node_tag_pairs,
        node_tag_slices,
        restrictions: restrictions.into_boxed_slice(),
        scale_base_lat,
        scale0,
        scale1,
        approx_bytes,
    })
}

fn decode_restrictions(
    bc: &mut StatBitReader64<'_>,
    coord: RawCoord,
    restrictions: &mut Vec<TurnRestriction>,
) -> Result<(), MapAccessError> {
    let mut exceptions = 0;
    loop {
        let feature_id = bc.decode_var_bits();
        if matches!(feature_id, 0 | 13) {
            return Ok(());
        }
        let bit_size = bc.decode_noisy_number(5);
        match feature_id {
            1 => {
                restrictions.push(TurnRestriction {
                    exceptions,
                    is_positive: bc.decode_bit(),
                    from_lon: coord.ilon.wrapping_add(bc.decode_noisy_diff(10)),
                    from_lat: coord.ilat.wrapping_add(bc.decode_noisy_diff(10)),
                    to_lon: coord.ilon.wrapping_add(bc.decode_noisy_diff(10)),
                    to_lat: coord.ilat.wrapping_add(bc.decode_noisy_diff(10)),
                });
                exceptions = 0;
            }
            2 => exceptions = bc.decode_bounded(1023) as i16,
            _ => bc.skip_bits(bit_size),
        }
        if bc.inner().past_end() {
            return Err(corrupt_tile("truncated node feature"));
        }
    }
}

fn pool_offset(len: usize) -> Result<u32, MapAccessError> {
    u32::try_from(len).map_err(|_| corrupt_tile("micro-cache pool offset exceeds u32"))
}

fn corrupt_tile(detail: impl Into<String>) -> MapAccessError {
    MapAccessError::CorruptFile {
        file: "micro-cache".into(),
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brouter_codec::StatBitWriter;
    use brouter_mapaccess::{GraphArena, LinkId, decode_geometry, graph::direct_weave};
    use brouter_util::BitReader;

    use crate::types::{TagPair, pack_morton};

    fn tags_match(tags: &[TagPair], encoded: Option<&[u8]>) -> bool {
        let Some(encoded) = encoded else {
            return tags.is_empty();
        };
        let mut reader = BitReader::new(encoded);
        let mut key = 0;
        for pair in tags {
            key += reader.decode_var_bits();
            let dd = reader.decode_var_bits();
            let val = if dd == 7 {
                1
            } else if dd < 7 {
                dd as i32 + 2
            } else {
                dd as i32 + 1
            };
            if *pair
                != (TagPair {
                    key: key as u16,
                    val,
                })
            {
                return false;
            }
        }
        reader.decode_var_bits() == 0
    }

    fn assert_matches_graph(payload: &[u8], tile: &RawTile) {
        let mut graph = GraphArena::new();
        assert_eq!(
            direct_weave(
                payload,
                tile.lon_idx,
                tile.lat_idx,
                tile.divisor,
                &mut graph,
                None,
                None
            )
            .unwrap(),
            tile.nodes.len()
        );
        for (index, node) in tile.nodes.iter().enumerate() {
            let id = graph.get_by_coord(node.coord).unwrap();
            let old = graph.node(id);
            assert!(!old.is_hollow());
            assert_eq!(tile.find_local_node(node.coord), Some(index as u32));
            assert_eq!(old.selev, node.selev);
            assert_eq!(graph.node_restrictions(id), tile.node_restrictions(node));
            assert!(
                tags_match(
                    tile.node_tags(node.node_tag_id),
                    graph.node_description(old),
                ),
                "node tags differ at {:?}",
                node.coord
            );
        }

        let mut points = Vec::new();
        let mut matched_forward = std::collections::HashSet::new();
        for link in &tile.links {
            let source = &tile.nodes[link.n1 as usize];
            let src_id = graph.get_by_coord(source.coord).unwrap();
            let target = if link.is_external() {
                tile.ext_coords[link.n2 as usize]
            } else {
                tile.nodes[link.n2 as usize].coord
            };
            let fast = tile.link_transfer_points(link);
            // Parallel edges can share their endpoints while carrying different tags and shapes.
            let matched = graph.links_of(src_id).any(|(id, old, target_id, reverse)| {
                let old_target = graph.node(target_id);
                if old_target.coord != target || reverse != link.is_reverse() {
                    return false;
                }
                if reverse {
                    return fast.is_empty();
                }
                if matched_forward.contains(&id)
                    || !tags_match(tile.way_tags(link.way_tag_id), graph.link_description(old))
                {
                    return false;
                }
                decode_geometry(
                    graph.link_geometry(old).unwrap_or_default(),
                    source.coord,
                    source.selev,
                    target,
                    old_target.selev,
                    false,
                    &mut points,
                )
                .unwrap();
                points.len() == fast.len()
                    && fast
                        .iter()
                        .zip(&points)
                        .all(|(fast, slow)| fast.coord == slow.coord && fast.selev == slow.selev)
                    && matched_forward.insert(id)
            });
            assert!(
                matched,
                "missing matching link from {:?} to {target:?} (flags {}) in {:?}",
                source.coord, link.flags, tile.key
            );
        }
        let described = (0..graph.link_count())
            .filter(|&id| graph.link(LinkId(id as u32)).has_description())
            .count();
        assert_eq!(matched_forward.len(), described);
    }

    fn geometry(
        writer: &mut StatBitWriter,
        mut dlon: i32,
        mut dlat: i32,
        points: &[(i32, i32, i32)],
    ) {
        writer.encode_var_bits(points.len() as u32);
        for (i, &(lon, lat, ele)) in points.iter().enumerate() {
            let remaining = (points.len() + 1 - i) as i32;
            writer.encode_predicted_value(lon, dlon / remaining);
            writer.encode_predicted_value(lat, dlat / remaining);
            dlon -= lon;
            dlat -= lat;
            writer.encode_noisy_diff(ele, 0);
        }
    }

    fn synthetic_tile(first_target_diff: i32) -> Vec<u8> {
        let mut writer = StatBitWriter::new();
        // Way tree with an empty left leaf and a nonempty right leaf.
        writer.encode_bit(true);
        writer.encode_bit(false);
        writer.encode_var_bits(0);
        writer.encode_bit(false);
        writer.encode_var_bits(3);
        writer.encode_var_bits(7);
        writer.encode_var_bits(0);
        // Single nonempty node leaf.
        writer.encode_bit(false);
        writer.encode_var_bits(5);
        writer.encode_var_bits(8);
        writer.encode_var_bits(0);
        for _ in 0..5 {
            writer.encode_var_bits(0);
        }
        writer.encode_noisy_number(2, 5);
        writer.encode_sorted_array(&[pack_morton(10, 10), pack_morton(310, 610)], 1 << 29);
        writer.encode_noisy_number(0, 10);

        // Unknown feature, exception mask, and two restrictions.
        writer.encode_var_bits(42);
        writer.encode_noisy_number(70, 5);
        writer.inner_mut().encode_bits(32, 0xabcdef98);
        writer.inner_mut().encode_bits(32, 0xabcdef98);
        writer.inner_mut().encode_bits(6, 0x3f);
        writer.encode_var_bits(2);
        writer.encode_noisy_number(10, 5);
        writer.encode_bounded(1023, 3);
        for positive in [false, true] {
            writer.encode_var_bits(1);
            writer.encode_noisy_number(0, 5);
            writer.encode_bit(positive);
            for diff in [1, -3, 20, -40] {
                writer.encode_noisy_diff(diff, 10);
            }
        }
        writer.encode_var_bits(0);
        writer.encode_noisy_diff(32_766, 0);
        writer.encode_noisy_number(3, 1);

        // Internal forward link with cumulative geometry and wrapping elevations.
        writer.encode_noisy_diff(first_target_diff, 0);
        writer.encode_bit(true);
        geometry(&mut writer, 300, 600, &[(105, 190, 4), (90, 215, -10)]);
        // Untagged external forward link still occupies geometry bits.
        writer.encode_noisy_diff(0, 0);
        writer.encode_bit(false);
        writer.encode_noisy_diff(-200, 0);
        writer.encode_noisy_diff(-800, 0);
        writer.encode_bit(false);
        geometry(&mut writer, -200, -800, &[(-80, -400, 7)]);
        // Tagged external reverse link carries no geometry.
        writer.encode_noisy_diff(0, 0);
        writer.encode_bit(true);
        writer.encode_noisy_diff(32_000, 0);
        writer.encode_noisy_diff(-300, 0);
        writer.encode_bit(true);

        writer.encode_var_bits(13);
        writer.encode_noisy_diff(-100, 0);
        writer.encode_noisy_number(1, 1);
        writer.encode_noisy_diff(0, 0);
        writer.encode_bit(false);
        writer.encode_noisy_diff(-400, 0);
        writer.encode_noisy_diff(100, 0);
        writer.encode_bit(true);
        geometry(&mut writer, -400, 100, &[(-170, 45, 5)]);
        writer.finish()
    }

    const KEY: TileKey = TileKey {
        lon_degree: 185,
        lat_degree: 140,
        sub_idx: 0,
    };

    #[test]
    fn synthetic_tile_matches_direct_weave() {
        let payload = synthetic_tile(1);
        let tile = decode_raw_tile(&payload, KEY, 185 * 32, 140 * 32, 32, 5).unwrap();
        assert_matches_graph(&payload, &tile);
        assert_eq!(tile.elevation_type, 5);
        assert_eq!(tile.links.len(), 3);
        assert_eq!(tile.ext_coords.len(), 2);
        assert_eq!(tile.transfer_points.len(), 3);
        assert_eq!(tile.node_restrictions(&tile.nodes[0])[0].exceptions, 3);
        assert_eq!(tile.node_restrictions(&tile.nodes[0])[1].exceptions, 0);
        assert_eq!(tile.transfer_points[0].selev, -32_766);
        assert_eq!(tile.transfer_points[1].selev, 32_760);
        assert!(tile.links[1].is_reverse());
    }

    #[test]
    fn rejects_bad_indices_and_truncation_and_accepts_empty_tiles() {
        let payload = synthetic_tile(-1);
        assert!(matches!(
            decode_raw_tile(&payload, KEY, 0, 0, 32, 3),
            Err(MapAccessError::CorruptFile { detail, .. }) if detail == "internal node index out of range: -1"
        ));
        let mut payload = synthetic_tile(1);
        payload.pop();
        assert!(decode_raw_tile(&payload, KEY, 0, 0, 32, 3).is_err());
        let empty = decode_raw_tile(&[], KEY, 0, 0, 80, 3).unwrap();
        assert_matches_graph(&[], &empty);
        assert_eq!(empty.way_tags(0), &[]);
        assert_eq!(empty.node_tags(0), &[]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn real_tiles_match_direct_weave() {
        use crate::rd5::{FastRd5Store, SubTileRead};
        use brouter_mapaccess::FileSegmentSource;
        use std::{path::Path, sync::Arc};

        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let Some(dir) = [
            manifest.join("segments-full"),
            manifest.join("../segments-full"),
        ]
        .into_iter()
        .find(|d| d.join("E5_N50.rd5").is_file()) else {
            return;
        };
        let store = FastRd5Store::new(Arc::new(FileSegmentSource::new(dir)), -1);
        let (lon_degree, lat_degree) = (188, 140);
        let (divisor, _) = store.divisor_for(lon_degree, lat_degree).unwrap().unwrap();
        let mut payload = Vec::new();
        let mut totals = [0; 4];
        for sub_idx in (0..divisor * divisor).step_by(13) {
            let read = store
                .read_sub_tile(lon_degree, lat_degree, sub_idx as usize, &mut payload)
                .unwrap();
            let SubTileRead::Data { elevation_type, .. } = read else {
                continue;
            };
            let key = TileKey {
                lon_degree,
                lat_degree,
                sub_idx: sub_idx as u16,
            };
            let lon_idx = lon_degree * divisor + sub_idx % divisor;
            let lat_idx = lat_degree * divisor + sub_idx / divisor;
            let tile =
                decode_raw_tile(&payload, key, lon_idx, lat_idx, divisor, elevation_type).unwrap();
            assert_matches_graph(&payload, &tile);
            totals[0] += tile.nodes.len();
            totals[1] += tile.transfer_points.len();
            totals[2] += tile.links.iter().filter(|link| link.is_external()).count();
            totals[3] += tile.links.iter().filter(|link| link.is_reverse()).count();
        }
        assert!(
            totals.iter().all(|&count| count > 0),
            "tested counts {totals:?}"
        );
    }
}
