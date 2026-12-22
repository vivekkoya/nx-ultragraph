//! Space-Optimized Radix Tree (`SORT`, RadixGraph, SIGMOD 2026).
//!
//! Pre-computes constrained per-layer fan-outs `[b_0, b_1, ..., b_{k-1}]` over a fixed
//! `key_bits` domain so lookups execute in strictly `O(k)` array hops with **zero node
//! splits/merges** and **zero runtime heap allocations** inside `StaticSortRadixPool`.

pub const EMPTY_SLOT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortError {
    KeyOutOfRange,
    PoolExhausted,
}

/// Computes `SORT` per-layer bit fan-outs summing strictly to `key_bits`.
/// Concentrates fan-out in the top layer proportionally to `log2(expected_keys)` while
/// keeping lower levels narrow (`4..=6` bits) to minimize empty pointer waste.
pub fn optimize_sort_fanouts(key_bits: u8, expected_keys: usize) -> Vec<u8> {
    let bits = key_bits.clamp(4, 64);
    if bits <= 8 {
        return vec![bits];
    }
    let log_n = if expected_keys <= 1 {
        4u8
    } else {
        (usize::BITS - expected_keys.leading_zeros()) as u8
    };
    let top_bits = ((log_n + 1) / 2).clamp(4, 10).min(bits);
    let mut fanouts = vec![top_bits];
    let mut rem = bits - top_bits;
    while rem > 0 {
        let step = if rem >= 10 {
            6
        } else if rem >= 6 {
            rem / 2
        } else {
            rem
        };
        fanouts.push(step);
        rem -= step;
    }
    fanouts
}

/// Upfront-allocated static arena `SORT` radix tree supporting strictly zero-allocation
/// `insert()` and wait-free `get()` for vertex ID -> dense local index mapping.
pub struct StaticSortRadixPool {
    key_bits: u8,
    max_key_exclusive: u64,
    fanouts: Box<[u8]>,
    shifts: Box<[u8]>,
    masks: Box<[u64]>,
    /// Flat arena of child node base offsets (`EMPTY_SLOT` = unallocated child).
    internal_arena: Box<[u32]>,
    next_internal: usize,
    /// Flat arena of leaf values (`EMPTY_SLOT` = absent key).
    leaf_arena: Box<[u32]>,
    next_leaf: usize,
    len: usize,
}

impl StaticSortRadixPool {
    /// Creates a `SORT` tree over `[0, 2^key_bits)` with upfront node arenas.
    /// No heap allocation occurs after construction.
    /// Computes tight worst-case `(internal_arena_slots, leaf_arena_slots)` required to store
    /// up to `max_keys` arbitrary keys under `fanouts` with zero chance of `PoolExhausted`.
    pub fn worst_case_arena_slots(fanouts: &[u8], max_keys: usize) -> (usize, usize) {
        assert!(!fanouts.is_empty(), "SORT requires at least 1 layer");
        let d = fanouts.len();
        if d == 1 {
            return (0, 1usize << fanouts[0]);
        }
        let mut internal = 1usize << fanouts[0];
        let mut leaf = 0usize;
        let mut prefix_bits = 0u32;
        for layer in 0..(d - 1) {
            prefix_bits += fanouts[layer] as u32;
            let max_prefixes = if prefix_bits >= 63 {
                max_keys
            } else {
                max_keys.min(1usize << prefix_bits)
            };
            let child_size = 1usize << fanouts[layer + 1];
            if layer + 1 == d - 1 {
                leaf += max_prefixes.saturating_mul(child_size);
            } else {
                internal += max_prefixes.saturating_mul(child_size);
            }
        }
        (internal, leaf)
    }

    /// Creates a `SORT` tree guaranteed to fit up to `max_keys` arbitrary keys in `[0, 2^key_bits)`
    /// with strictly zero runtime heap allocations after construction.
    pub fn for_max_keys(key_bits: u8, max_keys: usize) -> Self {
        let fanouts = optimize_sort_fanouts(key_bits, max_keys);
        let (int_slots, leaf_slots) = Self::worst_case_arena_slots(&fanouts, max_keys);
        Self::with_fanouts(key_bits, &fanouts, int_slots, leaf_slots)
    }

    pub fn new(
        key_bits: u8,
        expected_keys: usize,
        internal_arena_slots: usize,
        leaf_arena_slots: usize,
    ) -> Self {
        let fanouts = optimize_sort_fanouts(key_bits, expected_keys);
        Self::with_fanouts(key_bits, &fanouts, internal_arena_slots, leaf_arena_slots)
    }

    pub fn with_fanouts(
        key_bits: u8,
        fanouts: &[u8],
        internal_arena_slots: usize,
        leaf_arena_slots: usize,
    ) -> Self {
        assert!(!fanouts.is_empty(), "SORT requires at least 1 layer");
        let total_bits: u8 = fanouts.iter().copied().sum();
        assert_eq!(total_bits, key_bits, "fanout bits must sum to key_bits");

        let mut shifts = Vec::with_capacity(fanouts.len());
        let mut masks = Vec::with_capacity(fanouts.len());
        let mut rem = key_bits;
        for &b in fanouts {
            rem -= b;
            shifts.push(rem);
            masks.push((1u64 << b) - 1);
        }

        let root_size = 1usize << fanouts[0];
        let (int_cap, leaf_cap, init_int, init_leaf) = if fanouts.len() == 1 {
            (0, leaf_arena_slots.max(root_size), 0, root_size)
        } else {
            (
                internal_arena_slots.max(root_size),
                leaf_arena_slots.max(1usize << fanouts[fanouts.len() - 1]),
                root_size,
                0,
            )
        };

        let max_key_exclusive = if key_bits >= 64 {
            u64::MAX
        } else {
            1u64 << key_bits
        };

        Self {
            key_bits,
            max_key_exclusive,
            fanouts: fanouts.to_vec().into_boxed_slice(),
            shifts: shifts.into_boxed_slice(),
            masks: masks.into_boxed_slice(),
            internal_arena: vec![EMPTY_SLOT; int_cap].into_boxed_slice(),
            next_internal: init_int,
            leaf_arena: vec![EMPTY_SLOT; leaf_cap].into_boxed_slice(),
            next_leaf: init_leaf,
            len: 0,
        }
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.fanouts.len()
    }

    #[inline]
    pub fn fanouts(&self) -> &[u8] {
        &self.fanouts
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.internal_arena.len() + self.leaf_arena.len()) * std::mem::size_of::<u32>()
    }

    /// Resets the pool in-place with zero heap allocation.
    pub fn clear(&mut self) {
        self.internal_arena.fill(EMPTY_SLOT);
        self.leaf_arena.fill(EMPTY_SLOT);
        let root_size = 1usize << self.fanouts[0];
        if self.fanouts.len() == 1 {
            self.next_internal = 0;
            self.next_leaf = root_size;
        } else {
            self.next_internal = root_size;
            self.next_leaf = 0;
        }
        self.len = 0;
    }

    #[inline]
    fn key_valid(&self, key: u64) -> bool {
        self.key_bits >= 64 || key < self.max_key_exclusive
    }

    /// Strictly `O(depth)` lookup with zero hashing and zero heap allocation.
    #[inline]
    pub fn get(&self, key: u64) -> Option<u32> {
        if !self.key_valid(key) {
            return None;
        }
        let d = self.fanouts.len();
        if d == 1 {
            let idx = ((key >> self.shifts[0]) & self.masks[0]) as usize;
            let val = self.leaf_arena[idx];
            return if val == EMPTY_SLOT { None } else { Some(val) };
        }

        let mut base = 0usize;
        for layer in 0..(d - 1) {
            let digit = ((key >> self.shifts[layer]) & self.masks[layer]) as usize;
            let child = self.internal_arena[base + digit];
            if child == EMPTY_SLOT {
                return None;
            }
            base = child as usize;
        }
        let leaf_digit = ((key >> self.shifts[d - 1]) & self.masks[d - 1]) as usize;
        let val = self.leaf_arena[base + leaf_digit];
        if val == EMPTY_SLOT {
            None
        } else {
            Some(val)
        }
    }

    /// Strictly zero-allocation insertion bumping pre-allocated slab offsets.
    pub fn insert(&mut self, key: u64, value: u32) -> Result<Option<u32>, SortError> {
        if !self.key_valid(key) {
            return Err(SortError::KeyOutOfRange);
        }
        let d = self.fanouts.len();
        if d == 1 {
            let idx = ((key >> self.shifts[0]) & self.masks[0]) as usize;
            let prev = self.leaf_arena[idx];
            self.leaf_arena[idx] = value;
            if prev == EMPTY_SLOT {
                self.len += 1;
                return Ok(None);
            }
            return Ok(Some(prev));
        }

        let mut base = 0usize;
        for layer in 0..(d - 1) {
            let digit = ((key >> self.shifts[layer]) & self.masks[layer]) as usize;
            let slot = base + digit;
            let mut child = self.internal_arena[slot];
            if child == EMPTY_SLOT {
                let next_fanout = 1usize << self.fanouts[layer + 1];
                if layer + 1 == d - 1 {
                    // Allocate leaf slab
                    if self.next_leaf + next_fanout > self.leaf_arena.len() {
                        return Err(SortError::PoolExhausted);
                    }
                    child = self.next_leaf as u32;
                    self.next_leaf += next_fanout;
                } else {
                    // Allocate internal slab
                    if self.next_internal + next_fanout > self.internal_arena.len() {
                        return Err(SortError::PoolExhausted);
                    }
                    child = self.next_internal as u32;
                    self.next_internal += next_fanout;
                }
                self.internal_arena[slot] = child;
            }
            base = child as usize;
        }

        let leaf_digit = ((key >> self.shifts[d - 1]) & self.masks[d - 1]) as usize;
        let prev = self.leaf_arena[base + leaf_digit];
        self.leaf_arena[base + leaf_digit] = value;
        if prev == EMPTY_SLOT {
            self.len += 1;
            Ok(None)
        } else {
            Ok(Some(prev))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_radix_fanouts_and_insert_get_roundtrip() {
        let f = optimize_sort_fanouts(24, 100_000);
        assert_eq!(f.iter().copied().sum::<u8>(), 24);
        assert!(f.len() <= 5);

        let mut pool = StaticSortRadixPool::for_max_keys(24, 2_000);
        for i in 0..2_000u64 {
            let sparse_key = (i * 7_919) & ((1u64 << 24) - 1);
            assert_eq!(pool.insert(sparse_key, i as u32).unwrap(), None);
        }
        assert_eq!(pool.len(), 2_000);
        for i in 0..2_000u64 {
            let sparse_key = (i * 7_919) & ((1u64 << 24) - 1);
            assert_eq!(pool.get(sparse_key), Some(i as u32));
        }
        assert_eq!(pool.insert(1u64 << 24, 1), Err(SortError::KeyOutOfRange));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_sort_radix_insert_get_exact() {
        let mut pool = StaticSortRadixPool::with_fanouts(8, &[4, 4], 64, 64);
        let k1: u8 = kani::any();
        let k2: u8 = kani::any();
        kani::assume(k1 != k2);
        let v1: u32 = kani::any();
        let v2: u32 = kani::any();
        kani::assume(v1 != EMPTY_SLOT && v2 != EMPTY_SLOT);

        assert_eq!(pool.insert(k1 as u64, v1), Ok(None));
        assert_eq!(pool.insert(k2 as u64, v2), Ok(None));
        assert_eq!(pool.get(k1 as u64), Some(v1));
        assert_eq!(pool.get(k2 as u64), Some(v2));
        assert_eq!(pool.insert(256, 1), Err(SortError::KeyOutOfRange));
    }
}
