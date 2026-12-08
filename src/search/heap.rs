//! High-speed 4-ary min-heap packing `(f_cost, path_idx)` into a single `u64` key
//! for single-instruction comparisons and half the cache misses of `BinaryHeap`.

/// Encodes `(f_cost: i32, path_idx: u32)` into an order-preserving `u64` key
/// (min `f_cost` first, tie-broken FIFO by smallest `path_idx`).
#[inline]
pub const fn pack_heap_key(f_cost: i32, path_idx: u32) -> u64 {
    let f_ord = (f_cost as u32) ^ 0x8000_0000;
    ((f_ord as u64) << 32) | (path_idx as u64)
}

#[inline]
pub const fn unpack_f_cost(key: u64) -> i32 {
    (((key >> 32) as u32) ^ 0x8000_0000) as i32
}

#[inline]
pub const fn unpack_path_idx(key: u64) -> u32 {
    key as u32
}

/// 4-ary min-heap over packed `(f_cost, path_idx)` `u64` keys.
#[derive(Debug, Default)]
pub struct FourAryHeap {
    data: Vec<u64>,
}

impl FourAryHeap {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            data: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.data.clear();
    }

    #[inline]
    pub fn shrink_to(&mut self, max_cap: usize) {
        if self.data.capacity() > max_cap {
            self.data.shrink_to(max_cap);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn peek_f_cost(&self) -> Option<i32> {
        self.data.first().map(|&k| unpack_f_cost(k))
    }

    #[inline]
    pub fn push(&mut self, f_cost: i32, path_idx: u32) {
        let key = pack_heap_key(f_cost, path_idx);
        let mut idx = self.data.len();
        self.data.push(key);
        while idx > 0 {
            let parent = (idx - 1) >> 2;
            let pkey = self.data[parent];
            if key >= pkey {
                break;
            }
            self.data[idx] = pkey;
            idx = parent;
        }
        self.data[idx] = key;
    }

    #[inline]
    pub fn pop(&mut self) -> Option<(i32, u32)> {
        let top = *self.data.first()?;
        let last = self.data.pop().unwrap();
        let len = self.data.len();
        if len > 0 {
            let mut idx = 0usize;
            loop {
                let first_child = (idx << 2) + 1;
                if first_child >= len {
                    break;
                }
                let (min_key, min_child) = if first_child + 4 <= len {
                    let k0 = self.data[first_child];
                    let k1 = self.data[first_child + 1];
                    let k2 = self.data[first_child + 2];
                    let k3 = self.data[first_child + 3];
                    let (m01, i01) = if k1 < k0 {
                        (k1, first_child + 1)
                    } else {
                        (k0, first_child)
                    };
                    let (m23, i23) = if k3 < k2 {
                        (k3, first_child + 3)
                    } else {
                        (k2, first_child + 2)
                    };
                    if m23 < m01 { (m23, i23) } else { (m01, i01) }
                } else {
                    let mut min_child = first_child;
                    let mut min_key = self.data[first_child];
                    let mut c = first_child + 1;
                    while c < len {
                        let k = self.data[c];
                        if k < min_key {
                            min_key = k;
                            min_child = c;
                        }
                        c += 1;
                    }
                    (min_key, min_child)
                };
                if last <= min_key {
                    break;
                }
                self.data[idx] = min_key;
                idx = min_child;
            }
            self.data[idx] = last;
        }
        Some((unpack_f_cost(top), unpack_path_idx(top)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_ary_heap_orders_negative_and_fifo_ties() {
        let mut h = FourAryHeap::with_capacity(16);
        let items = [
            (100, 0),
            (-50, 1),
            (100, 2),
            (0, 3),
            (-50, 4),
            (i32::MAX, 5),
            (i32::MIN, 6),
            (42, 7),
            (42, 8),
            (42, 9),
            (10, 10),
        ];
        for &(f, idx) in &items {
            h.push(f, idx);
        }
        let mut out = Vec::new();
        while let Some(v) = h.pop() {
            out.push(v);
        }
        let mut expected = items.to_vec();
        expected.sort();
        assert_eq!(out, expected);
    }
}
