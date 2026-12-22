use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use arc_swap::ArcSwap;
use parking_lot::{Mutex, RwLock};
use thiserror::Error;
use ultragraph::{CsmGraph, DynamicGraph, Freezable, GraphMut, GraphView};

use crate::antithesis_hooks;
use crate::storage_trait::BlockDevice;
use crate::tile_format::{
    pack_aligned_tile, unpack_and_verify_tile, DecodedEdge, TileDescriptor, TileFormatError,
    ALIGNMENT,
};

#[derive(Debug, Error)]
pub enum HyperEngineError {
    #[error("storage I/O failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("tile corruption detected: {0}")]
    TileFormat(#[from] TileFormatError),
    #[error("graph error: {0}")]
    Graph(String),
    #[error("storage capacity exceeded")]
    OutOfSpace,
}

/// Immutable MVCC snapshot published atomically via ArcSwap after every commit or compaction.
#[derive(Clone, Debug)]
pub struct ManifestSnapshot {
    pub epoch: u64,
    /// Copy-on-write NVMe ping-pong region holding `tiles` (0 = lower half, 1 = upper half).
    /// Toggles strictly on successful compaction so failed compactions NEVER clobber live tiles.
    pub active_region: u8,
    pub num_vertices: u64,
    pub num_partitions: u16,
    pub tiles: Vec<TileDescriptor>,
    /// Uncompacted LSM delta edges (canonical BTreeMap guarantees deterministic ordering).
    pub delta_adds: BTreeMap<(u64, u64), f32>,
    /// Tombstone deletions masking older NVMe tiles until next compaction.
    pub delta_tombstones: BTreeSet<(u64, u64)>,
}

impl ManifestSnapshot {
    pub fn empty(num_vertices: u64, num_partitions: u16) -> Self {
        Self {
            epoch: 0,
            active_region: 0,
            num_vertices,
            num_partitions: num_partitions.max(1),
            tiles: Vec::new(),
            delta_adds: BTreeMap::new(),
            delta_tombstones: BTreeSet::new(),
        }
    }
}

/// Hyper-scale single-node graph engine uniting:
/// 1. 2D-Grid compressed BLAKE3-protected NVMe tiles (Primary + Mirror for torn-write recovery)
/// 2. Wait-free MVCC ManifestSnapshot via `ArcSwap`
/// 3. Append-only LSM Delta layer for live mutations
/// 4. On-demand `ultragraph::CsmGraph` hydration for local k-hop / causal / pathfinding queries
pub struct HyperGraphEngine {
    primary_dev: Arc<dyn BlockDevice>,
    mirror_dev: Arc<dyn BlockDevice>,
    live_manifest: ArcSwap<ManifestSnapshot>,
    /// High-degree hub vertices pinned permanently in DRAM.
    hot_hubs: RwLock<BTreeMap<u64, Vec<(u64, f32)>>>,
    /// Serializes commits & background compactions without blocking concurrent MVCC readers.
    write_lock: Mutex<()>,
    hub_degree_threshold: usize,
}

impl HyperGraphEngine {
    pub fn new(
        primary_dev: Arc<dyn BlockDevice>,
        mirror_dev: Arc<dyn BlockDevice>,
        num_vertices: u64,
        num_partitions: u16,
        hub_degree_threshold: usize,
    ) -> Self {
        let initial = Arc::new(ManifestSnapshot::empty(num_vertices, num_partitions));
        Self {
            primary_dev,
            mirror_dev,
            live_manifest: ArcSwap::new(initial),
            hot_hubs: RwLock::new(BTreeMap::new()),
            write_lock: Mutex::new(()),
            hub_degree_threshold,
        }
    }

    pub fn snapshot(&self) -> Arc<ManifestSnapshot> {
        self.live_manifest.load_full()
    }

    /// Commits a batch of edge additions and deletions as an atomic MVCC epoch transition.
    pub fn commit_delta_batch(
        &self,
        adds: &[(u64, u64, f32)],
        deletes: &[(u64, u64)],
    ) -> Result<u64, HyperEngineError> {
        let _guard = self.write_lock.lock();
        let cur = self.live_manifest.load();
        let mut next = (**cur).clone();
        next.epoch += 1;

        for &(u, v, w) in adds {
            next.delta_tombstones.remove(&(u, v));
            next.delta_adds.insert((u, v), w);
        }
        for &(u, v) in deletes {
            next.delta_adds.remove(&(u, v));
            next.delta_tombstones.insert((u, v));
        }

        let new_epoch = next.epoch;
        self.live_manifest.store(Arc::new(next));
        Ok(new_epoch)
    }

    /// Reads and verifies a tile from primary NVMe, automatically falling back to mirror NVMe
    /// if primary hits a torn write, bit-rot checksum mismatch, or EIO.
    pub fn read_verified_tile(
        &self,
        desc: &TileDescriptor,
    ) -> Result<(Vec<DecodedEdge>, bool), HyperEngineError> {
        let mut buf = vec![0u8; desc.byte_len as usize];
        match self.primary_dev.pread_aligned(desc.byte_offset, &mut buf) {
            Ok(_) => match unpack_and_verify_tile(desc.tile_id, desc.epoch, &buf) {
                Ok((_, edges)) => return Ok((edges, false)),
                Err(_) => {
                    // Torn write, stale phantom epoch, or silent bit-rot -> failover to mirror
                }
            },
            Err(_) => {
                // Primary EIO -> failover to mirror
            }
        }

        // Failover path to mirror device
        self.mirror_dev.pread_aligned(desc.byte_offset, &mut buf)?;
        let (_, edges) = unpack_and_verify_tile(desc.tile_id, desc.epoch, &buf)?;
        Ok((edges, true))
    }

    /// Reconstructs the exact logical edge set visible at a given MVCC snapshot.
    pub fn materialize_logical_edges(
        &self,
        snap: &ManifestSnapshot,
    ) -> Result<(BTreeMap<(u64, u64), f32>, bool), HyperEngineError> {
        let mut merged: BTreeMap<(u64, u64), f32> = BTreeMap::new();
        let mut recovered_any = false;
        let part_span = Self::partition_span(snap.num_vertices, snap.num_partitions);

        for desc in &snap.tiles {
            let (edges, recovered) = self.read_verified_tile(desc)?;
            recovered_any |= recovered;
            let row_base = desc.row_part as u64 * part_span;
            let col_base = desc.col_part as u64 * part_span;
            for e in edges {
                let u = row_base + e.src_local as u64;
                let v = col_base + e.dst_local as u64;
                if !snap.delta_tombstones.contains(&(u, v)) {
                    merged.insert((u, v), e.weight);
                }
            }
        }

        for (&(u, v), &w) in &snap.delta_adds {
            merged.insert((u, v), w);
        }

        Ok((merged, recovered_any))
    }

    /// Compacts base 2D-Grid NVMe tiles + LSM delta adds - tombstones into fresh canonical
    /// 4KB-aligned, BLAKE3-verified 2D tiles on both primary and mirror NVMe devices,
    /// calls `fsync()` on both devices, and atomically swaps the `ManifestSnapshot`.
    pub fn compact(&self) -> Result<u64, HyperEngineError> {
        let _guard = self.write_lock.lock();
        let cur = self.live_manifest.load();
        let (logical_edges, recovered_any) = self.materialize_logical_edges(&cur)?;
        let pre_edges = logical_edges.len() as u64;

        let part_span = Self::partition_span(cur.num_vertices, cur.num_partitions);
        let mut tile_buckets: BTreeMap<(u16, u16), Vec<DecodedEdge>> = BTreeMap::new();
        let mut out_degrees: HashMap<u64, Vec<(u64, f32)>> = HashMap::new();

        for (&(u, v), &w) in &logical_edges {
            let rp = (u / part_span).min((cur.num_partitions - 1) as u64) as u16;
            let cp = (v / part_span).min((cur.num_partitions - 1) as u64) as u16;
            tile_buckets.entry((rp, cp)).or_default().push(DecodedEdge {
                src_local: (u - rp as u64 * part_span) as u32,
                dst_local: (v - cp as u64 * part_span) as u32,
                weight: w,
            });
            out_degrees.entry(u).or_default().push((v, w));
        }

        let next_epoch = cur.epoch + 1;
        let target_region = 1 - cur.active_region;
        let mut new_descriptors = Vec::with_capacity(tile_buckets.len());
        // Strict copy-on-write ping-pong: always write into the INACTIVE half of the NVMe device
        // so mid-compaction EIO or power loss never clobbers the live manifest's tiles.
        let half_cap = ((self.primary_dev.capacity_bytes() / 2) / ALIGNMENT) * ALIGNMENT;
        let mut cursor = if target_region == 0 { 0usize } else { half_cap };
        let limit = if target_region == 0 { half_cap } else { self.primary_dev.capacity_bytes() };

        for ((rp, cp), edges) in tile_buckets {
            let tile_id = ((rp as u32) << 16) | (cp as u32);
            let edge_count = edges.len() as u32;
            let block = pack_aligned_tile(tile_id, rp, cp, next_epoch, edges);

            if cursor + block.len() > limit {
                return Err(HyperEngineError::OutOfSpace);
            }

            self.primary_dev.pwrite_aligned(cursor as u64, &block)?;
            self.mirror_dev.pwrite_aligned(cursor as u64, &block)?;

            new_descriptors.push(TileDescriptor {
                tile_id,
                row_part: rp,
                col_part: cp,
                device_id: 0,
                flags: 1,
                byte_offset: cursor as u64,
                byte_len: block.len() as u32,
                edge_count,
                epoch: next_epoch,
            });
            cursor += block.len();
        }

        // Strict durability barrier BEFORE publishing the new MVCC manifest
        self.primary_dev.fsync()?;
        self.mirror_dev.fsync()?;

        // Update DRAM hot-hub index for power-law vertices
        let mut hub_sharded = false;
        {
            let mut hubs = self.hot_hubs.write();
            hubs.clear();
            for (u, mut nbrs) in out_degrees {
                if nbrs.len() >= self.hub_degree_threshold {
                    hub_sharded = true;
                    nbrs.sort_unstable_by_key(|&(v, _)| v);
                    hubs.insert(u, nbrs);
                }
            }
        }

        let post_edges: u64 = new_descriptors.iter().map(|t| t.edge_count as u64).sum();
        antithesis_hooks::verify_compaction_commit(
            cur.epoch,
            next_epoch,
            pre_edges,
            post_edges,
            recovered_any,
            hub_sharded,
        );

        let next_manifest = ManifestSnapshot {
            epoch: next_epoch,
            active_region: target_region,
            num_vertices: cur.num_vertices,
            num_partitions: cur.num_partitions,
            tiles: new_descriptors,
            delta_adds: BTreeMap::new(),
            delta_tombstones: BTreeSet::new(),
        };
        self.live_manifest.store(Arc::new(next_manifest));
        Ok(next_epoch)
    }

    /// Mode C Execution: Hydrates an induced k-hop subgraph into a contiguous `ultragraph::CsmGraph`
    /// for microsecond-scale exact shortest-path, topological sort, or DeepCausality evaluation.
    pub fn hydrate_ego_csm(
        &self,
        seed_global_id: u64,
        hops: usize,
        max_nodes: usize,
    ) -> Result<(CsmGraph<u64, f32>, BTreeMap<u64, usize>), HyperEngineError> {
        let snap = self.snapshot();
        let (all_edges, _) = self.materialize_logical_edges(&snap)?;

        // Build adjacency list for fast k-hop BFS gathering
        let mut adj: BTreeMap<u64, Vec<(u64, f32)>> = BTreeMap::new();
        for (&(u, v), &w) in &all_edges {
            adj.entry(u).or_default().push((v, w));
        }

        let mut local_g = DynamicGraph::<u64, f32>::with_capacity(max_nodes.min(65_536), None);
        let mut global_to_local: BTreeMap<u64, usize> = BTreeMap::new();

        let intern = |g: &mut DynamicGraph<u64, f32>,
                      map: &mut BTreeMap<u64, usize>,
                      gid: u64|
         -> Result<usize, HyperEngineError> {
            if let Some(&idx) = map.get(&gid) {
                return Ok(idx);
            }
            let idx = g
                .add_node(gid)
                .map_err(|e| HyperEngineError::Graph(e.to_string()))?;
            map.insert(gid, idx);
            Ok(idx)
        };

        let mut frontier = vec![seed_global_id];
        let mut visited: BTreeSet<u64> = BTreeSet::new();
        visited.insert(seed_global_id);
        intern(&mut local_g, &mut global_to_local, seed_global_id)?;

        for _ in 0..hops {
            if frontier.is_empty() || global_to_local.len() >= max_nodes {
                break;
            }
            let mut next_frontier = Vec::new();
            for u in frontier {
                if let Some(nbrs) = adj.get(&u) {
                    let u_loc = intern(&mut local_g, &mut global_to_local, u)?;
                    for &(v, w) in nbrs {
                        if !global_to_local.contains_key(&v) && global_to_local.len() >= max_nodes {
                            continue;
                        }
                        let v_loc = intern(&mut local_g, &mut global_to_local, v)?;
                        local_g
                            .add_edge(u_loc, v_loc, w)
                            .map_err(|e| HyperEngineError::Graph(e.to_string()))?;
                        if visited.insert(v) {
                            next_frontier.push(v);
                        }
                    }
                }
            }
            frontier = next_frontier;
        }

        let csm = local_g.freeze();
        debug_assert!(csm.number_nodes() == global_to_local.len());
        Ok((csm, global_to_local))
    }

    /// Rebuilds the engine from a persisted manifest after a simulated crash/reboot.
    pub fn recover_from_manifest(
        primary_dev: Arc<dyn BlockDevice>,
        mirror_dev: Arc<dyn BlockDevice>,
        durable_manifest: ManifestSnapshot,
        hub_degree_threshold: usize,
    ) -> Self {
        Self {
            primary_dev,
            mirror_dev,
            live_manifest: ArcSwap::new(Arc::new(durable_manifest)),
            hot_hubs: RwLock::new(BTreeMap::new()),
            write_lock: Mutex::new(()),
            hub_degree_threshold,
        }
    }

    pub fn partition_span(num_vertices: u64, num_partitions: u16) -> u64 {
        let p = num_partitions.max(1) as u64;
        (num_vertices + p - 1) / p
    }
}
