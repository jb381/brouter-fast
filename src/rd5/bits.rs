//! LSB-first RD5 bit and statistical decoders.

use brouter_codec::CodecError;
use brouter_mapaccess::MapAccessError;

#[inline]
pub fn brouter_crc32(data: &[u8]) -> i32 {
    (!crc32fast::hash(data)) as i32
}

const VAR_LOOKUP_BITS: u32 = 12;
const VAR_LOOKUP_MASK: u64 = (1 << VAR_LOOKUP_BITS) - 1;

// Pack each complete code's value above its four-bit length. Zero marks a long code.
static VAR_LOOKUP: [u16; 1 << VAR_LOOKUP_BITS] = {
    let mut table = [0; 1 << VAR_LOOKUP_BITS];
    let mut prefix = 1u32;
    while prefix < table.len() as u32 {
        let zeros = prefix.trailing_zeros();
        let length = 2 * zeros + 1;
        if length <= VAR_LOOKUP_BITS {
            let mask = (1 << zeros) - 1;
            let value = mask + ((prefix >> (zeros + 1)) & mask);
            table[prefix as usize] = ((value << 4) | length) as u16;
        }
        prefix += 1;
    }
    table
};

/// A zero-padded RD5 stream with up to 64 bits of lookahead.
#[derive(Debug, Clone)]
pub struct BitReader64<'a> {
    data: &'a [u8],
    idx: usize,
    word: u64,
    bits: u32,
}

impl<'a> BitReader64<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            idx: 0,
            word: 0,
            bits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        let room = (64 - self.bits) & !7;
        let bytes = (room / 8) as usize;
        if let Some(chunk) = self.data.get(self.idx..self.idx + 8) {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            self.word |= (word & (u64::MAX >> (64 - room))) << self.bits;
        } else {
            let available = (self.data.len().saturating_sub(self.idx)).min(bytes);
            for offset in 0..available {
                self.word |=
                    u64::from(self.data[self.idx + offset]) << (self.bits + offset as u32 * 8);
            }
        }
        self.idx += bytes;
        self.bits += room;
    }

    #[inline]
    fn peek(&mut self, count: u32) -> u64 {
        if self.bits < count {
            self.refill();
        }
        self.word
    }

    #[inline]
    pub(crate) fn peek_byte(&mut self) -> u8 {
        self.peek(8) as u8
    }

    #[inline]
    pub(crate) fn consume(&mut self, count: u32) {
        self.word >>= count;
        self.bits -= count;
    }

    #[inline]
    pub(crate) fn remaining_bits(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.idx * 8 - self.bits as usize)
    }

    #[inline]
    pub(crate) fn past_end(&self) -> bool {
        self.idx * 8 - self.bits as usize > self.data.len() * 8
    }

    #[inline]
    pub fn decode_bit(&mut self) -> bool {
        let value = self.peek(1) & 1;
        self.consume(1);
        value != 0
    }

    #[inline]
    pub fn decode_bits(&mut self, count: u32) -> u32 {
        debug_assert!(count <= 32);
        let value = self.peek(count) & ((1u64 << count) - 1);
        self.consume(count);
        value as u32
    }

    #[inline]
    pub fn decode_bits_reverse(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        self.decode_bits(count).reverse_bits() >> (32 - count)
    }

    #[inline]
    pub fn decode_bounded(&mut self, max: u32) -> u32 {
        let width = 32 - max.leading_zeros();
        if max & max.wrapping_add(1) == 0 {
            return self.decode_bits(width);
        }
        // Every bit below max's top bit fits, whatever lower bits have been read.
        // Consume the top bit only when setting it would leave the value <= max.
        let top = 1 << (width - 1);
        let word = self.peek(width) as u32;
        let low = word & (top - 1);
        let count = width - u32::from((low | top) > max);
        self.consume(count);
        word & ((1u64 << count) - 1) as u32
    }

    #[inline]
    pub fn decode_var_bits(&mut self) -> u32 {
        let prefix = self.peek(VAR_LOOKUP_BITS);
        let entry = VAR_LOOKUP[(prefix & VAR_LOOKUP_MASK) as usize];
        if entry != 0 {
            self.consume(u32::from(entry & 15));
            return u32::from(entry >> 4);
        }
        self.decode_long_var_bits()
    }

    #[inline]
    fn decode_long_var_bits(&mut self) -> u32 {
        let zeros = self.peek(31).trailing_zeros();
        if zeros >= 31 {
            // The reference reader stops after 31 leading zeros on a malformed stream.
            self.consume(31);
            return 0;
        }
        let length = 2 * zeros + 1;
        if length > 57 {
            self.consume(zeros + 1);
            return ((1 << zeros) - 1) + self.decode_bits(zeros);
        }
        let word = self.peek(length);
        let mask = (1 << zeros) - 1;
        let value = mask + ((word >> (zeros + 1)) as u32 & mask);
        self.consume(length);
        value
    }

    #[inline]
    pub fn skip_bits(&mut self, count: u32) {
        if count <= self.bits && count < 64 {
            self.consume(count);
        } else {
            let count = count - self.bits;
            self.idx += (count / 8) as usize;
            self.word = 0;
            self.bits = 0;
            self.decode_bits(count & 7);
        }
    }
}

/// RD5 statistical codes layered over the shared bit reservoir.
#[derive(Debug, Clone)]
pub struct StatBitReader64<'a> {
    inner: BitReader64<'a>,
}

impl<'a> StatBitReader64<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            inner: BitReader64::new(data),
        }
    }

    #[inline]
    pub fn inner(&self) -> &BitReader64<'a> {
        &self.inner
    }

    #[inline]
    pub fn inner_mut(&mut self) -> &mut BitReader64<'a> {
        &mut self.inner
    }

    #[inline]
    pub fn decode_bit(&mut self) -> bool {
        self.inner.decode_bit()
    }

    #[inline]
    pub fn decode_bounded(&mut self, max: u32) -> u32 {
        self.inner.decode_bounded(max)
    }

    #[inline]
    pub fn decode_var_bits(&mut self) -> u32 {
        self.inner.decode_var_bits()
    }

    #[inline]
    pub fn decode_bits(&mut self, count: u32) -> u32 {
        self.inner.decode_bits(count)
    }

    #[inline]
    pub fn decode_bits_reverse(&mut self, count: u32) -> u32 {
        self.inner.decode_bits_reverse(count)
    }

    #[inline]
    pub fn skip_bits(&mut self, count: u32) {
        self.inner.skip_bits(count)
    }

    #[inline]
    pub fn decode_noisy_number(&mut self, noisy_bits: u32) -> u32 {
        self.decode_bits(noisy_bits) | (self.decode_var_bits() << noisy_bits)
    }

    #[inline]
    pub fn decode_noisy_diff(&mut self, noisy_bits: u32) -> i32 {
        let nb = noisy_bits.min(31);
        let low = self.decode_bits(nb) as i32 - ((1u32 << nb) >> 1) as i32;
        let mut high = (self.decode_var_bits() << nb) as i32;
        if high != 0 && self.decode_bit() {
            high = high.wrapping_neg();
        }
        low.wrapping_add(high)
    }

    #[inline]
    pub fn decode_predicted_value(&mut self, predictor: i32) -> i32 {
        predictor.wrapping_add(self.decode_noisy_diff(predictor_noisy_bits(predictor)))
    }

    pub fn decode_sorted_array(&mut self, out: &mut [u32], next_bit_pos: i32) {
        if !out.is_empty() {
            self.decode_sorted_array_rec(out, next_bit_pos, 0);
        }
    }

    fn decode_sorted_array_rec(&mut self, out: &mut [u32], next_bit_pos: i32, prefix: u32) {
        if next_bit_pos < 0 {
            out.fill(prefix);
        } else if out.len() == 1 {
            out[0] = prefix | self.decode_bits_reverse((next_bit_pos + 1) as u32);
        } else {
            let left_len = self.decode_bounded(out.len() as u32) as usize;
            let (left, right) = out.split_at_mut(left_len);
            if !left.is_empty() {
                self.decode_sorted_array_rec(left, next_bit_pos - 1, prefix);
            }
            if !right.is_empty() {
                self.decode_sorted_array_rec(right, next_bit_pos - 1, prefix | (1 << next_bit_pos));
            }
        }
    }

    #[inline]
    pub fn decode_noisy_diff_coder(&mut self) -> Result<u32, MapAccessError> {
        let bits = self.decode_var_bits();
        if bits > 24 {
            return Err(CodecError::InvalidNoisyBits(bits).into());
        }
        Ok(bits)
    }
}

#[inline]
fn predictor_noisy_bits(predictor: i32) -> u32 {
    // The reference counts how many right shifts make |p| less than 3.
    32 - (predictor.unsigned_abs() / 3).leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;
    use brouter_codec::{NoisyDiffDecoder, StatBitReader, StatBitWriter};
    use brouter_util::{BitReader, BitWriter, crc32};

    fn test_bytes() -> [u8; 257] {
        let mut state = 0x7fad_923a_u32;
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
    }

    #[test]
    fn fast_crc_matches_reference() {
        let data = test_bytes();
        for len in 0..=data.len() {
            assert_eq!(brouter_crc32(&data[..len]), crc32(&data[..len]));
        }
    }

    #[test]
    fn reservoir_matches_widths_reversal_skips_and_eof() {
        let data = test_bytes();
        for len in [0, 1, 7, 8, 9, 15, 16, 36, data.len()] {
            let mut fast = BitReader64::new(&data[..len]);
            let mut slow = BitReader::new(&data[..len]);
            for i in 0..79 {
                let skip = i * 19 % 83;
                fast.skip_bits(skip);
                for _ in 0..skip {
                    slow.decode_bit();
                }
                let width = i % 33;
                assert_eq!(fast.decode_bits(width), slow.decode_bits(width));
                assert_eq!(
                    fast.decode_bits_reverse(32 - width),
                    slow.decode_bits_reverse(32 - width)
                );
                assert_eq!(fast.decode_bit(), slow.decode_bit());
                assert_eq!(fast.idx * 8 - fast.bits as usize, slow.bit_position());
            }
        }
        let mut fast = BitReader64::new(&data);
        assert_eq!(fast.peek_byte(), data[0]);
        fast.skip_bits(64);
        assert_eq!(fast.decode_bits(8), u32::from(data[8]));
    }

    #[test]
    fn bounded_early_stop_matches_values_and_bit_consumption() {
        for max in (0..=511).chain([i32::MAX as u32, 0x8000_0000, u32::MAX - 1, u32::MAX]) {
            for low in 0..=255 {
                let data = [low, 0xba, 0x93, 0xed, 0x6a, 0x29, 0xf1, 0x45];
                let mut fast = BitReader64::new(&data);
                let mut slow = BitReader::new(&data);
                assert_eq!(fast.decode_bounded(max), slow.decode_bounded(max));
                assert_eq!(fast.decode_bits(32), slow.decode_bits(32));
                assert_eq!(fast.idx * 8 - fast.bits as usize, slow.bit_position());
            }
        }
        let mut fast = BitReader64::new(&[0b110]);
        assert_eq!(fast.decode_bounded(5), 2);
        assert!(fast.decode_bit());
    }

    #[test]
    fn varbits_match_all_code_lengths_and_alignments() {
        let values: Vec<_> = (0..4096)
            .chain((1..=30).flat_map(|shift| {
                let first = (1 << shift) - 1;
                [first, first + 1, 2 * first]
            }))
            .collect();
        for offset in 0..8 {
            let mut writer = BitWriter::new();
            writer.encode_bits(offset, 0x55);
            for &value in &values {
                writer.encode_var_bits(value);
            }
            let encoded = writer.finish();
            let mut fast = BitReader64::new(&encoded);
            let mut slow = BitReader::new(&encoded);
            assert_eq!(fast.decode_bits(offset), slow.decode_bits(offset));
            for &value in &values {
                assert_eq!(fast.decode_var_bits(), value);
                assert_eq!(slow.decode_var_bits(), value);
                assert_eq!(fast.idx * 8 - fast.bits as usize, slow.bit_position());
            }
            for _ in 0..3 {
                assert_eq!(fast.decode_var_bits(), slow.decode_var_bits());
                assert_eq!(fast.idx * 8 - fast.bits as usize, slow.bit_position());
            }
        }
    }

    #[test]
    fn statistical_codes_match_reference() {
        let predictors = [
            i32::MIN,
            i32::MIN + 1,
            -1024,
            -1023,
            -513,
            -6,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            5,
            6,
            11,
            12,
            511,
            512,
            1023,
            1024,
            i32::MAX,
        ];
        let array = [0, 0, 1, 5, 44, 44, 255, 512, (1 << 30) - 1];
        let mut writer = StatBitWriter::new();
        for bits in 0..=24 {
            writer.encode_var_bits(bits);
            writer.encode_noisy_number(666, bits);
            writer.encode_noisy_diff(-331, bits);
        }
        for predictor in predictors {
            writer.encode_predicted_value(predictor.wrapping_add(17), predictor);
        }
        writer.encode_sorted_array(&array, 1 << 29);
        writer.encode_var_bits(25);
        let encoded = writer.finish();
        let mut fast = StatBitReader64::new(&encoded);
        let mut slow = StatBitReader::new(&encoded);
        for bits in 0..=24 {
            let reference = NoisyDiffDecoder::from_reader(&mut slow).unwrap();
            assert_eq!(
                fast.decode_noisy_diff_coder().unwrap(),
                reference.noisy_bits()
            );
            assert_eq!(
                fast.decode_noisy_number(bits),
                slow.decode_noisy_number(bits)
            );
            assert_eq!(
                fast.decode_noisy_diff(bits),
                reference.decode_signed(&mut slow)
            );
        }
        for predictor in predictors {
            assert_eq!(
                fast.decode_predicted_value(predictor),
                slow.decode_predicted_value(predictor)
            );
        }
        let mut fast_array = [0; 9];
        let mut slow_array = [0; 9];
        fast.decode_sorted_array(&mut fast_array, 29);
        slow.decode_sorted_array(&mut slow_array, 29);
        assert_eq!(fast_array, slow_array);
        assert_eq!(fast_array, array);
        assert!(matches!(
            fast.decode_noisy_diff_coder(),
            Err(MapAccessError::Codec(CodecError::InvalidNoisyBits(25)))
        ));
    }

    #[test]
    fn predictor_width_matches_at_every_transition() {
        let reference = |value: i32| {
            let mut abs = value.unsigned_abs();
            let mut bits = 0;
            while abs > 2 {
                abs >>= 1;
                bits += 1;
            }
            bits
        };
        let thresholds = (0..30).map(|k| 3i64 << k);
        for value in (-2048..=2048)
            .chain(
                thresholds
                    .flat_map(|p| [p - 1, p, p + 1, -p + 1, -p, -p - 1])
                    .filter_map(|p| i32::try_from(p).ok()),
            )
            .chain([i32::MIN, i32::MAX])
        {
            assert_eq!(
                predictor_noisy_bits(value),
                reference(value),
                "predictor {value}"
            );
        }
    }
}
