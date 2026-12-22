//! Upfront-allocated Elastic Hash Table (Farach-Colton, Krapivin, Kuszmaul, 2025).
//!
//! Uses non-greedy open addressing over geometrically shrinking sub-arrays `A_0, A_1, ..., A_{k-1}`
//! with bounded per-level probe budgets and **zero element relocation**.
//! Guarantees zero runtime heap allocations after construction and supports 95–98% occupancy
//! with wait-free read lookups (`&self`).

pub const EMPTY_KEY: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElasticTableError {
    TableFull,
    ReservedKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
struct ElasticSlot {
    key: u64,
    value: u32,
    _pad: u32,
}

impl ElasticSlot {
    const fn empty() -> Self {
        Self {
            key: EMPTY_KEY,
            value: 0,
            _pad: 0,
        }
    }
}

/// SplitMix64 mixer providing high-avalanche independent hash streams per level.
#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn level_hashes(key: u64, level: usize, mask: usize) -> (usize, usize) {
    let salt = (level as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95);
    let h1 = mix64(key ^ salt);
    let h2 = mix64(h1 ^ 0xA076_1D64_78BD_642F);
    let start = (h1 as usize) & mask;
    // Odd stride guarantees full period over power-of-2 sub-array length
    let stride = ((h2 as usize) | 1) & mask;
    (start, if stride == 0 { 1 } else { stride })
}

/// Geometrically partitioned Elastic Hash Table allocated strictly upfront.
pub struct StaticElasticHashTable {
    slots: Box<[ElasticSlot]>,
    level_offsets: Box<[usize]>,
    level_lens: Box<[usize]>,
    level_occupancy: Box<[usize]>,
    /// Tracks maximum probe depth reached in each level so `get()` stays tightly bounded.
    level_max_probes: Box<[usize]>,
    len: usize,
    total_probes: u64,
}

impl StaticElasticHashTable {
    /// Allocates geometrically shrinking power-of-2 sub-arrays whose total capacity is
    /// at least `min_capacity`. Performs zero heap allocations on all subsequent operations.
    pub fn new(min_capacity: usize) -> Self {
        let target = min_capacity.max(32);
        let mut lens = Vec::new();
        let mut total = 0usize;

        // First level gets half of rounded-up capacity; subsequent levels halve down to >= 16
        let mut cur = (target / 2).next_power_of_two().max(16);
        while total < target {
            lens.push(cur);
            total += cur;
            if cur > 16 {
                cur >>= 1;
            }
            if lens.len() >= 16 && total < target {
                let rem = (target - total).next_power_of_two().max(16);
                lens.push(rem);
                total += rem;
                break;
            }
        }

        let mut offsets = Vec::with_capacity(lens.len());
        let mut off = 0usize;
        for &l in &lens {
            offsets.push(off);
            off += l;
        }

        let num_levels = lens.len();
        Self {
            slots: vec![ElasticSlot::empty(); total].into_boxed_slice(),
            level_offsets: offsets.into_boxed_slice(),
            level_lens: lens.into_boxed_slice(),
            level_occupancy: vec![0usize; num_levels].into_boxed_slice(),
            level_max_probes: vec![0usize; num_levels].into_boxed_slice(),
            len: 0,
            total_probes: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn level_count(&self) -> usize {
        self.level_lens.len()
    }

    #[inline]
    pub fn load_factor(&self) -> f64 {
        self.len as f64 / self.slots.len().max(1) as f64
    }

    #[inline]
    pub fn total_probes(&self) -> u64 {
        self.total_probes
    }

    pub fn allocated_bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<ElasticSlot>()
            + self.level_lens.len() * std::mem::size_of::<usize>() * 4
    }

    /// Resets all slots and occupancy counters in-place with zero heap allocations.
    pub fn clear(&mut self) {
        self.slots.fill(ElasticSlot::empty());
        self.level_occupancy.fill(0);
        self.level_max_probes.fill(0);
        self.len = 0;
        self.total_probes = 0;
    }

    #[inline]
    fn find_slot(&self, key: u64) -> Option<usize> {
        if key == EMPTY_KEY {
            return None;
        }
        for lvl in 0..self.level_lens.len() {
            let max_p = self.level_max_probes[lvl];
            if max_p == 0 {
                continue;
            }
            let base = self.level_offsets[lvl];
            let l_len = self.level_lens[lvl];
            let mask = l_len - 1;
            let (mut pos, stride) = level_hashes(key, lvl, mask);
            for _ in 0..max_p {
                let slot = self.slots[base + pos];
                if slot.key == key {
                    return Some(base + pos);
                }
                pos = (pos + stride) & mask;
            }
        }
        None
    }

    /// Wait-free, zero-allocation lookup. Never relocates or mutates table state.
    #[inline]
    pub fn get(&self, key: u64) -> Option<u32> {
        self.find_slot(key).map(|idx| self.slots[idx].value)
    }

    /// Non-greedy Elastic Hashing insertion (updates existing key in place, otherwise places
    /// into the first level with an empty slot within its elastic probe budget, never moving
    /// previously inserted elements).
    pub fn insert(&mut self, key: u64, value: u32) -> Result<Option<u32>, ElasticTableError> {
        if key == EMPTY_KEY {
            return Err(ElasticTableError::ReservedKey);
        }

        // Update existing key in-place without duplication across levels
        if let Some(existing_idx) = self.find_slot(key) {
            let prev = self.slots[existing_idx].value;
            self.slots[existing_idx].value = value;
            return Ok(Some(prev));
        }

        if self.len >= self.slots.len() {
            return Err(ElasticTableError::TableFull);
        }

        let num_levels = self.level_lens.len();

        // Pass 1: Non-greedy elastic insertion across geometrically shrinking levels.
        // Each level caps probes at a small budget proportional to log(1/delta) before
        // spilling to the next fresher sub-array.
        for lvl in 0..num_levels {
            let l_len = self.level_lens[lvl];
            let occ = self.level_occupancy[lvl];
            if occ >= l_len {
                continue;
            }
            // Elastic threshold: keep primary levels below ~87.5% during non-greedy pass
            let elastic_cap = l_len - (l_len >> 3).max(1);
            if occ >= elastic_cap && lvl + 1 < num_levels {
                continue;
            }
            let budget = (4usize + lvl * 2).min(l_len);
            let base = self.level_offsets[lvl];
            let mask = l_len - 1;
            let (mut pos, stride) = level_hashes(key, lvl, mask);
            for step in 0..budget {
                self.total_probes += 1;
                if self.slots[base + pos].key == EMPTY_KEY {
                    self.slots[base + pos] = ElasticSlot {
                        key,
                        value,
                        _pad: 0,
                    };
                    self.level_occupancy[lvl] += 1;
                    let depth = step + 1;
                    if depth > self.level_max_probes[lvl] {
                        self.level_max_probes[lvl] = depth;
                    }
                    self.len += 1;
                    return Ok(None);
                }
                pos = (pos + stride) & mask;
            }
        }

        // Pass 2: High-load (>90%–100%) completion pass scanning remaining free slots
        // without ever relocating existing keys.
        for lvl in 0..num_levels {
            let l_len = self.level_lens[lvl];
            if self.level_occupancy[lvl] >= l_len {
                continue;
            }
            let base = self.level_offsets[lvl];
            let mask = l_len - 1;
            let (mut pos, stride) = level_hashes(key, lvl, mask);
            for step in 0..l_len {
                self.total_probes += 1;
                if self.slots[base + pos].key == EMPTY_KEY {
                    self.slots[base + pos] = ElasticSlot {
                        key,
                        value,
                        _pad: 0,
                    };
                    self.level_occupancy[lvl] += 1;
                    let depth = step + 1;
                    if depth > self.level_max_probes[lvl] {
                        self.level_max_probes[lvl] = depth;
                    }
                    self.len += 1;
                    return Ok(None);
                }
                pos = (pos + stride) & mask;
            }
        }

        Err(ElasticTableError::TableFull)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elastic_hash_achieves_95_percent_load_with_exact_lookup() {
        let mut tbl = StaticElasticHashTable::new(1024);
        let cap = tbl.capacity();
        let target = (cap * 96) / 100;

        for i in 0..target {
            let k = (i as u64).wrapping_mul(2654435761) ^ 0xCAFE;
            assert_eq!(tbl.insert(k, i as u32).unwrap(), None);
        }
        assert!(tbl.load_factor() >= 0.95);

        for i in 0..target {
            let k = (i as u64).wrapping_mul(2654435761) ^ 0xCAFE;
            assert_eq!(tbl.get(k), Some(i as u32));
        }

        // Update existing key in place
        let k0 = 0xCAFEu64;
        assert_eq!(tbl.insert(k0, 999_999).unwrap(), Some(0));
        assert_eq!(tbl.get(k0), Some(999_999));
        assert_eq!(tbl.len(), target);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(8)]
    fn kani_elastic_hash_insert_get_no_relocation() {
        let mut tbl = StaticElasticHashTable::new(32);
        let k1: u64 = kani::any();
        let k2: u64 = kani::any();
        kani::assume(k1 != EMPTY_KEY && k2 != EMPTY_KEY && k1 != k2);
        let v1: u32 = kani::any();
        let v2: u32 = kani::any();

        assert_eq!(tbl.insert(k1, v1), Ok(None));
        assert_eq!(tbl.insert(k2, v2), Ok(None));
        assert_eq!(tbl.get(k1), Some(v1));
        assert_eq!(tbl.get(k2), Some(v2));
        assert_eq!(tbl.len(), 2);

        // Reserved key must be rejected
        assert_eq!(tbl.insert(EMPTY_KEY, 0), Err(ElasticTableError::ReservedKey));
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn kani_elastic_hash_update_preserves_length() {
        let mut tbl = StaticElasticHashTable::new(32);
        let k: u64 = kani::any();
        kani::assume(k != EMPTY_KEY);
        assert_eq!(tbl.insert(k, 10), Ok(None));
        assert_eq!(tbl.insert(k, 20), Ok(Some(10)));
        assert_eq!(tbl.get(k), Some(20));
        assert_eq!(tbl.len(), 1);
    }
}
