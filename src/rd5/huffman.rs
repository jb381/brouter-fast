//! Flat Huffman tree and tag pools for RD5 ways and nodes.

use brouter_mapaccess::MapAccessError;
use smallvec::SmallVec;

use crate::rd5::bits::BitReader64;
use crate::types::{TagPair, TagSliceRef};

// A node is a branch index or a leaf ID with the flag set. Table entries append
// four low bits for the number of bits consumed, leaving 28 bits for the node.
const LEAF: u32 = 1 << 27;
const PRIMARY_BITS: u32 = 8;

#[derive(Debug)]
pub struct FlatHuffmanDecoder {
    primary: [u32; 1 << PRIMARY_BITS],
    branches: Vec<[u32; 2]>,
    pairs: Vec<TagPair>,
    slices: Vec<TagSliceRef>,
}

impl FlatHuffmanDecoder {
    pub fn from_reader(reader: &mut BitReader64<'_>) -> Result<Self, MapAccessError> {
        let mut decoder = Self {
            primary: [0; 1 << PRIMARY_BITS],
            branches: Vec::new(),
            pairs: Vec::new(),
            slices: vec![TagSliceRef { start: 0, len: 0 }],
        };

        // Branches are stored in preorder. The stack holds the next slot of
        // each open branch and stays inline for the usual shallow trees.
        let root = decoder.read_node(reader)?;
        let mut pending = SmallVec::<[(usize, usize); 16]>::new();
        if root & LEAF == 0 {
            pending.push((root as usize, 0));
        }
        while let Some((parent, side)) = pending.pop() {
            let child = decoder.read_node(reader)?;
            decoder.branches[parent][side] = child;
            if side == 0 {
                pending.push((parent, 1));
            }
            if child & LEAF == 0 {
                pending.push((child as usize, 0));
            }
        }

        fill_primary(&decoder.branches, &mut decoder.primary, root, 0, 0);
        Ok(decoder)
    }

    fn read_node(&mut self, reader: &mut BitReader64<'_>) -> Result<u32, MapAccessError> {
        if reader.remaining_bits() == 0 {
            return Err(corrupt_tree("truncated Huffman tree"));
        }
        if reader.decode_bit() {
            let index = self.branches.len();
            if index >= LEAF as usize {
                return Err(corrupt_tree("too many Huffman branches"));
            }
            self.branches.push([0; 2]);
            return Ok(index as u32);
        }

        let start = self.pairs.len();
        let mut key = 0u32;
        loop {
            let delta = reader.decode_var_bits();
            if reader.past_end() {
                return Err(corrupt_tree("truncated Huffman leaf"));
            }
            if delta == 0 {
                break;
            }
            key += delta;
            let key16 =
                u16::try_from(key).map_err(|_| corrupt_tree("Huffman tag key exceeds u16"))?;
            let dd = reader.decode_var_bits();
            let val = match dd {
                7 => 1,
                0..7 => (dd + 2) as i32,
                _ => (dd + 1) as i32,
            };
            self.pairs.push(TagPair { key: key16, val });
        }

        let len = self.pairs.len() - start;
        if len == 0 {
            return Ok(LEAF);
        }
        // Increasing, nonzero u16 keys also bound the number of pairs per leaf.
        let id = u16::try_from(self.slices.len())
            .map_err(|_| corrupt_tree("too many Huffman leaves"))?;
        let start =
            u32::try_from(start).map_err(|_| corrupt_tree("Huffman tag pool exceeds u32"))?;
        self.slices.push(TagSliceRef {
            start,
            len: len as u16,
        });
        Ok(LEAF | u32::from(id))
    }

    #[inline]
    pub fn decode_id(&self, reader: &mut BitReader64<'_>) -> u16 {
        let entry = self.primary[reader.peek_byte() as usize];
        reader.consume(entry & 15);
        let mut node = entry >> 4;
        while node & LEAF == 0 {
            node = self.branches[node as usize][usize::from(reader.decode_bit())];
        }
        node as u16
    }

    pub fn into_parts(self) -> (Box<[TagPair]>, Box<[TagSliceRef]>) {
        (
            self.pairs.into_boxed_slice(),
            self.slices.into_boxed_slice(),
        )
    }
}

fn fill_primary(
    branches: &[[u32; 2]],
    primary: &mut [u32; 1 << PRIMARY_BITS],
    node: u32,
    prefix: usize,
    depth: u32,
) {
    if node & LEAF != 0 || depth == PRIMARY_BITS {
        let entry = (node << 4) | depth;
        // The prefix occupies the low bits. All higher-bit combinations share this entry.
        for slot in primary[prefix..].iter_mut().step_by(1 << depth) {
            *slot = entry;
        }
    } else {
        let [left, right] = branches[node as usize];
        fill_primary(branches, primary, left, prefix, depth + 1);
        fill_primary(branches, primary, right, prefix | (1 << depth), depth + 1);
    }
}

fn corrupt_tree(detail: &str) -> MapAccessError {
    MapAccessError::CorruptFile {
        file: "micro-cache".into(),
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brouter_codec::TagValueDecoder;
    use brouter_util::{BitReader, BitWriter};

    fn write_leaf(writer: &mut BitWriter, pairs: &[(u32, u32)]) {
        writer.encode_bit(false);
        for &(delta, dd) in pairs {
            writer.encode_var_bits(delta);
            writer.encode_var_bits(dd);
        }
        writer.encode_var_bits(0);
    }

    #[test]
    fn root_leaves_consume_no_bits() {
        for source in [&[][..], &[(2, 7), (4, 6), (9, 8)][..]] {
            let mut writer = BitWriter::new();
            write_leaf(&mut writer, source);
            writer.encode_bits(8, 0xee);
            let data = writer.finish();
            let mut reader = BitReader64::new(&data);
            let tree = FlatHuffmanDecoder::from_reader(&mut reader).unwrap();
            for _ in 0..3 {
                assert_eq!(tree.decode_id(&mut reader), u16::from(!source.is_empty()));
            }
            assert_eq!(reader.decode_bits(8), 0xee);
            let (pairs, slices) = tree.into_parts();
            assert_eq!(slices[0], TagSliceRef { start: 0, len: 0 });
            if !source.is_empty() {
                assert_eq!(slices[1], TagSliceRef { start: 0, len: 3 });
                assert_eq!(
                    &*pairs,
                    &[
                        TagPair { key: 2, val: 1 },
                        TagPair { key: 6, val: 8 },
                        TagPair { key: 15, val: 9 },
                    ]
                );
            }
        }
    }

    #[test]
    fn mixed_depth_codes_match_reference() {
        let mut writer = BitWriter::new();
        // Left leaves at depths 1 through 12, plus the rightmost leaf at depth 12.
        for dd in 0..12 {
            writer.encode_bit(true);
            if dd == 3 {
                write_leaf(&mut writer, &[]);
            } else {
                write_leaf(&mut writer, &[(dd + 1, dd)]);
            }
        }
        write_leaf(&mut writer, &[(13, 30)]);

        let order = [12, 0, 8, 7, 3, 11, 2, 1, 4, 10, 5, 6, 9, 12];
        for leaf in order {
            let depth = (leaf + 1).min(12);
            let code = if leaf == 12 { 0xfff } else { (1 << leaf) - 1 };
            writer.encode_bits(depth, code);
        }
        writer.encode_bits(8, 0xb9);
        let encoded = writer.finish();

        let mut fast = BitReader64::new(&encoded);
        let mut reference = BitReader::new(&encoded);
        let tree = FlatHuffmanDecoder::from_reader(&mut fast).unwrap();
        let legacy = TagValueDecoder::from_reader(&mut reference, None);
        let tags: Vec<_> = order
            .iter()
            .map(|&leaf| {
                (
                    leaf,
                    tree.decode_id(&mut fast),
                    legacy.decode_tag_value_set(&mut reference),
                )
            })
            .collect();
        let (pairs, slices) = tree.into_parts();
        for (leaf, id, legacy) in tags {
            let slice = slices[id as usize];
            if leaf == 3 {
                assert_eq!(id, 0);
                assert_eq!(slice.len, 0);
                assert!(legacy.is_none());
            } else {
                assert_ne!(id, 0);
                assert_eq!(slice.len, 1);
                let mut bits = BitReader::new(&legacy.unwrap().data);
                let key = bits.decode_var_bits() as u16;
                let dd = bits.decode_var_bits();
                let val = if dd == 7 {
                    1
                } else if dd < 7 {
                    dd as i32 + 2
                } else {
                    dd as i32 + 1
                };
                assert_eq!(pairs[slice.start as usize], TagPair { key, val });
                assert_eq!(bits.decode_var_bits(), 0);
            }
        }
        assert_eq!(fast.decode_bits(8), 0xb9);
        assert_eq!(reference.decode_bits(8), 0xb9);
    }

    #[test]
    fn invalid_trees_return_errors() {
        assert!(FlatHuffmanDecoder::from_reader(&mut BitReader64::new(&[0xff])).is_err());
        let mut writer = BitWriter::new();
        write_leaf(&mut writer, &[(u16::MAX as u32, 0), (1, 0)]);
        assert!(FlatHuffmanDecoder::from_reader(&mut BitReader64::new(&writer.finish())).is_err());
    }
}
