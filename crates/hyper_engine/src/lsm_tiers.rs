//! Multi-level tiered 2D-Grid CSR compaction (`LSMGraph`, SIGMOD/PACMMOD 2024–25).
//!
//! Organizes storage into 4 tiers: `L0` (in-memory delta buffer) -> `L1` -> `L2` -> `L3`
//! on NVMe with **independent per-level Copy-on-Write ping-pong regions**.
//! Eliminates full-region write amplification by compacting small `L0` bursts solely into `L1`,
//! leaving cold `L2`/`L3` tiles untouched until level capacity thresholds are crossed.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use parking_lot::Mutex;

use crate::engine::{HyperEngineError, HyperGraphEngine};
use crate::storage_trait::BlockDevice;
use crate::tile_format::{
    pack_aligned_tile_with_codec, unpack_and_verify_tile, DecodedEdge, TileCodec, TileDescriptor,
    ALIGNMENT,
};

#[derive(Clone, Copy, Debug)]
pub struct LsmTierConfig {
    pub num_vertices: u64,
    pub num_partitions: u16,
    pub l0_flush_threshold: usize,
    pub l1_compact_threshold: usize,
    pub l2_compact_threshold: usize,
    pub cold_codec: TileCodec,
}

impl Default for LsmTierConfig {
    fn default() -> Self {
        Self {
            num_vertices: 1024,
            num_partitions: 4,
            l0_flush_threshold: 64,
            l1_compact_threshold: 256,
            l2_compact_threshold: 1024,
            cold_codec: TileCodec::StreamVByte,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LsmWriteAmpStats {
    pub logical_edges_ingested: u64,
    pub physical_edges_written: u64,
    pub level_compactions: [u64; 4], // [L0->L1, L1->L2, L2->L3, reserved]
}

impl LsmWriteAmpStats {
    pub fn write_amplification(&self) -> f64 {
        if self.logical_edges_ingested == 0 {
            1.0
        } else {
            self.physical_edges_written as f64 / self.logical_edges_ingested as f64
        }
    }
}

#[derive(Clone, Debug, Default)]
struct DiskLevel {
    active_region: u8,
    epoch: u64,
    tiles: Vec<TileDescriptor>,
    tombstones: BTreeSet<(u64, u64)>,
    edge_count: usize,
}

struct LsmState {
    epoch: u64,
    /// `L0`: `Some(w)` = live edge, `None` = tombstone masking older disk levels.
    l0: BTreeMap<(u64, u64), Option<f32>>,
    /// Disk tiers `[L1, L2, L3]`.
    levels: [DiskLevel; 3],
    stats: LsmWriteAmpStats,
}

/// Precedence resolver (`L0` newest -> `L1` -> `L2` -> `L3` oldest).
pub fn resolve_edge_across_tiers(
    l0: Option<Option<f32>>,
    l1: Option<Option<f32>>,
    l2: Option<Option<f32>>,
    l3: Option<f32>,
) -> Option<f32> {
    if let Some(v) = l0 {
        return v;
    }
    if let Some(v) = l1 {
        return v;
    }
    if let Some(v) = l2 {
        return v;
    }
    l3
}

pub struct LsmTieredEngine {
    cfg: LsmTierConfig,
    primary_dev: Arc<dyn BlockDevice>,
    mirror_dev: Arc<dyn BlockDevice>,
    /// `(base_offset, half_len)` for each of `[L1, L2, L3]` ping-pong CoW bands.
    level_bands: [(usize, usize); 3],
    state: Mutex<LsmState>,
}

impl LsmTieredEngine {
    pub fn new(
        primary_dev: Arc<dyn BlockDevice>,
        mirror_dev: Arc<dyn BlockDevice>,
        cfg: LsmTierConfig,
    ) -> Self {
        let cap = primary_dev.capacity_bytes();
        // Split NVMe capacity: 1/8 for L1, 2/8 for L2, 5/8 for L3 (each 4KB aligned into 2 CoW halves)
        let l1_total = ((cap / 8) / (ALIGNMENT * 2)).max(1) * (ALIGNMENT * 2);
        let l2_total = ((cap / 4) / (ALIGNMENT * 2)).max(1) * (ALIGNMENT * 2);
        let l3_base = l1_total + l2_total;
        let l3_total = ((cap.saturating_sub(l3_base)) / (ALIGNMENT * 2)).max(1) * (ALIGNMENT * 2);

        let level_bands = [
            (0, l1_total / 2),
            (l1_total, l2_total / 2),
            (l3_base, l3_total / 2),
        ];

        Self {
            cfg,
            primary_dev,
            mirror_dev,
            level_bands,
            state: Mutex::new(LsmState {
                epoch: 0,
                l0: BTreeMap::new(),
                levels: [DiskLevel::default(), DiskLevel::default(), DiskLevel::default()],
                stats: LsmWriteAmpStats::default(),
            }),
        }
    }

    pub fn stats(&self) -> LsmWriteAmpStats {
        self.state.lock().stats
    }

    pub fn level_edge_counts(&self) -> [usize; 4] {
        let st = self.state.lock();
        [
            st.l0.len(),
            st.levels[0].edge_count,
            st.levels[1].edge_count,
            st.levels[2].edge_count,
        ]
    }

    /// Returns the last committed compaction epoch `[L1, L2, L3]` for each disk tier.
    pub fn level_epochs(&self) -> [u64; 3] {
        let st = self.state.lock();
        [
            st.levels[0].epoch,
            st.levels[1].epoch,
            st.levels[2].epoch,
        ]
    }

    fn read_tile_with_failover(
        &self,
        desc: &TileDescriptor,
    ) -> Result<(Vec<DecodedEdge>, bool), HyperEngineError> {
        let mut buf = vec![0u8; desc.byte_len as usize];
        if self.primary_dev.pread_aligned(desc.byte_offset, &mut buf).is_ok() {
            if let Ok((_, edges)) = unpack_and_verify_tile(desc.tile_id, desc.epoch, &buf) {
                return Ok((edges, false));
            }
        }
        self.mirror_dev.pread_aligned(desc.byte_offset, &mut buf)?;
        let (_, edges) = unpack_and_verify_tile(desc.tile_id, desc.epoch, &buf)?;
        Ok((edges, true))
    }

    fn read_level_edges(
        &self,
        level: &DiskLevel,
    ) -> Result<(BTreeMap<(u64, u64), f32>, bool), HyperEngineError> {
        let mut out = BTreeMap::new();
        let mut recovered_any = false;
        let part_span = HyperGraphEngine::partition_span(self.cfg.num_vertices, self.cfg.num_partitions);

        for desc in &level.tiles {
            let (edges, rec) = self.read_tile_with_failover(desc)?;
            recovered_any |= rec;
            let row_base = desc.row_part as u64 * part_span;
            let col_base = desc.col_part as u64 * part_span;
            for e in edges {
                let u = row_base + e.src_local as u64;
                let v = col_base + e.dst_local as u64;
                out.insert((u, v), e.weight);
            }
        }
        Ok((out, recovered_any))
    }

    fn write_level_cow(
        &self,
        disk_lvl_idx: usize,
        next_epoch: u64,
        active_region: u8,
        edges: &BTreeMap<(u64, u64), f32>,
    ) -> Result<(u8, Vec<TileDescriptor>, u64), HyperEngineError> {
        let target_region = 1 - active_region;
        let (band_base, half_len) = self.level_bands[disk_lvl_idx];
        let mut cursor = band_base + if target_region == 0 { 0 } else { half_len };
        let limit = cursor + half_len;

        let part_span = HyperGraphEngine::partition_span(self.cfg.num_vertices, self.cfg.num_partitions);
        let mut buckets: BTreeMap<(u16, u16), Vec<DecodedEdge>> = BTreeMap::new();
        for (&(u, v), &w) in edges {
            let rp = (u / part_span).min((self.cfg.num_partitions - 1) as u64) as u16;
            let cp = (v / part_span).min((self.cfg.num_partitions - 1) as u64) as u16;
            buckets.entry((rp, cp)).or_default().push(DecodedEdge {
                src_local: (u - rp as u64 * part_span) as u32,
                dst_local: (v - cp as u64 * part_span) as u32,
                weight: w,
            });
        }

        // Cold L3 can use configured succinct codec; hot L1/L2 always use StreamVByte for weights
        let codec = if disk_lvl_idx == 2 {
            self.cfg.cold_codec
        } else {
            TileCodec::StreamVByte
        };

        let mut descriptors = Vec::with_capacity(buckets.len());
        let mut edges_written = 0u64;
        for ((rp, cp), tile_edges) in buckets {
            let tile_id = ((disk_lvl_idx as u32 + 1) << 24) | ((rp as u32) << 16) | (cp as u32);
            let ec = tile_edges.len() as u32;
            let block = pack_aligned_tile_with_codec(tile_id, rp, cp, next_epoch, tile_edges, codec);
            if cursor + block.len() > limit {
                return Err(HyperEngineError::OutOfSpace);
            }
            self.primary_dev.pwrite_aligned(cursor as u64, &block)?;
            self.mirror_dev.pwrite_aligned(cursor as u64, &block)?;

            descriptors.push(TileDescriptor {
                tile_id,
                row_part: rp,
                col_part: cp,
                device_id: 0,
                flags: codec as u16,
                byte_offset: cursor as u64,
                byte_len: block.len() as u32,
                edge_count: ec,
                epoch: next_epoch,
            });
            cursor += block.len();
            edges_written += ec as u64;
        }

        self.primary_dev.fsync()?;
        self.mirror_dev.fsync()?;
        Ok((target_region, descriptors, edges_written))
    }

    /// Ingests adds/deletes into `L0`, automatically triggering tiered `L0->L1` (and cascading
    /// `L1->L2`, `L2->L3`) compactions only when tier budgets are exceeded.
    pub fn insert_batch(
        &self,
        adds: &[(u64, u64, f32)],
        deletes: &[(u64, u64)],
    ) -> Result<u64, HyperEngineError> {
        let mut st = self.state.lock();
        st.epoch += 1;
        for &(u, v, w) in adds {
            st.l0.insert((u, v), Some(w));
            st.stats.logical_edges_ingested += 1;
        }
        for &(u, v) in deletes {
            st.l0.insert((u, v), None);
            st.stats.logical_edges_ingested += 1;
        }

        if st.l0.len() >= self.cfg.l0_flush_threshold {
            self.flush_l0_locked(&mut st)?;
        }
        if st.levels[0].edge_count >= self.cfg.l1_compact_threshold {
            self.compact_disk_level_locked(&mut st, 0)?;
        }
        if st.levels[1].edge_count >= self.cfg.l2_compact_threshold {
            self.compact_disk_level_locked(&mut st, 1)?;
        }
        Ok(st.epoch)
    }

    pub fn flush_l0_to_l1(&self) -> Result<u64, HyperEngineError> {
        let mut st = self.state.lock();
        self.flush_l0_locked(&mut st)?;
        Ok(st.epoch)
    }

    pub fn compact_level(&self, src_disk_level: usize) -> Result<u64, HyperEngineError> {
        let mut st = self.state.lock();
        self.compact_disk_level_locked(&mut st, src_disk_level)?;
        Ok(st.epoch)
    }

    fn flush_l0_locked(&self, st: &mut LsmState) -> Result<(), HyperEngineError> {
        if st.l0.is_empty() {
            return Ok(());
        }
        let (mut l1_edges, _) = self.read_level_edges(&st.levels[0])?;
        let mut l1_tombs = st.levels[0].tombstones.clone();

        for (&k, &val) in &st.l0 {
            match val {
                Some(w) => {
                    l1_tombs.remove(&k);
                    l1_edges.insert(k, w);
                }
                None => {
                    l1_edges.remove(&k);
                    l1_tombs.insert(k);
                }
            }
        }

        let next_epoch = st.epoch + 1;
        let (new_region, descs, written) =
            self.write_level_cow(0, next_epoch, st.levels[0].active_region, &l1_edges)?;
        st.epoch = next_epoch;
        st.levels[0] = DiskLevel {
            active_region: new_region,
            epoch: next_epoch,
            tiles: descs,
            tombstones: l1_tombs,
            edge_count: l1_edges.len(),
        };
        st.l0.clear();
        st.stats.physical_edges_written += written;
        st.stats.level_compactions[0] += 1;
        Ok(())
    }

    /// Compacts `levels[src]` into `levels[src + 1]` (`src = 0` for L1->L2, `src = 1` for L2->L3).
    fn compact_disk_level_locked(
        &self,
        st: &mut LsmState,
        src: usize,
    ) -> Result<(), HyperEngineError> {
        let dst = src + 1;
        if dst >= 3 {
            return Ok(());
        }
        let (src_edges, _) = self.read_level_edges(&st.levels[src])?;
        let (mut dst_edges, _) = self.read_level_edges(&st.levels[dst])?;
        let mut dst_tombs = st.levels[dst].tombstones.clone();

        // Apply tombstones from newer `src` level onto older `dst` level
        for &tomb in &st.levels[src].tombstones {
            dst_edges.remove(&tomb);
            if dst < 2 {
                // Keep tombstone until reaching bottom-most tier L3
                dst_tombs.insert(tomb);
            }
        }
        for (&k, &w) in &src_edges {
            dst_tombs.remove(&k);
            dst_edges.insert(k, w);
        }
        if dst == 2 {
            // Bottom level L3 drops all tombstones after masking
            dst_tombs.clear();
        }

        let next_epoch = st.epoch + 1;
        let (new_region, descs, written) =
            self.write_level_cow(dst, next_epoch, st.levels[dst].active_region, &dst_edges)?;

        st.epoch = next_epoch;
        st.levels[dst] = DiskLevel {
            active_region: new_region,
            epoch: next_epoch,
            tiles: descs,
            tombstones: dst_tombs,
            edge_count: dst_edges.len(),
        };
        st.levels[src].tiles.clear();
        st.levels[src].tombstones.clear();
        st.levels[src].edge_count = 0;

        st.stats.physical_edges_written += written;
        st.stats.level_compactions[dst] += 1;
        Ok(())
    }

    /// Materializes the exact logical edge set across `L3 -> L2 -> L1 -> L0` (newest wins).
    pub fn materialize_all(&self) -> Result<(BTreeMap<(u64, u64), f32>, bool), HyperEngineError> {
        let st = self.state.lock();
        let mut merged: BTreeMap<(u64, u64), f32> = BTreeMap::new();
        let mut recovered_any = false;

        // Fold oldest (L3=2) to newest (L1=0)
        for lvl_idx in (0..3).rev() {
            let lvl = &st.levels[lvl_idx];
            for &tomb in &lvl.tombstones {
                merged.remove(&tomb);
            }
            let (edges, rec) = self.read_level_edges(lvl)?;
            recovered_any |= rec;
            for (k, w) in edges {
                merged.insert(k, w);
            }
        }

        // Fold L0 (newest)
        for (&k, &val) in &st.l0 {
            match val {
                Some(w) => {
                    merged.insert(k, w);
                }
                None => {
                    merged.remove(&k);
                }
            }
        }

        Ok((merged, recovered_any))
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_lsm_tier_tombstone_precedence() {
        let w_l3: f32 = 1.0;
        // L0 tombstone must shadow live edge in L3
        assert_eq!(resolve_edge_across_tiers(Some(None), None, None, Some(w_l3)), None);
        // L0 resurrection must shadow L1 tombstone and L3 edge
        assert_eq!(resolve_edge_across_tiers(Some(Some(5.0)), Some(None), None, Some(w_l3)), Some(5.0));
        // L1 tombstone must shadow L2 and L3 live edges
        assert_eq!(resolve_edge_across_tiers(None, Some(None), Some(Some(3.0)), Some(w_l3)), None);
        // Fallthrough to L3 when newer levels have no record
        assert_eq!(resolve_edge_across_tiers(None, None, None, Some(w_l3)), Some(1.0));
    }
}
