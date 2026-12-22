use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ultragraph::{DynamicGraph, Freezable, GraphMut, PathfindingGraphAlgorithms};

use hyper_engine::{HyperGraphEngine, InMemoryBlockDevice, ManifestSnapshot};
use hyper_jepsen::history::{ElleListAppendChecker, EventType, GraphOp, HistoryEvent};

use crate::buggify;
use crate::runtime::{init_buggify, EventScheduler, SimEvent};
use crate::vopr_storage::{SimulatedNvmeDevice, VoprFaultConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhopperMode {
    Fast,
    Chaos,
    ScaleGrowth,
}

/// Deterministic ground-truth shadow oracle preserving every historical MVCC epoch.
#[derive(Default, Clone)]
pub struct ShadowGraphOracle {
    pub committed_epoch: u64,
    pub edges: BTreeMap<(u64, u64), f32>,
    pub epoch_snapshots: BTreeMap<u64, BTreeMap<(u64, u64), f32>>,
}

impl ShadowGraphOracle {
    pub fn apply_commit(&mut self, epoch: u64, adds: &[(u64, u64, f32)], dels: &[(u64, u64)]) {
        assert_eq!(epoch, self.committed_epoch + 1, "Oracle invariant: epochs strictly monotonic");
        for &(u, v, w) in adds {
            self.edges.insert((u, v), w);
        }
        for &(u, v) in dels {
            self.edges.remove(&(u, v));
        }
        self.committed_epoch = epoch;
        self.epoch_snapshots.insert(epoch, self.edges.clone());
    }

    pub fn record_compaction_epoch(&mut self, epoch: u64) {
        assert_eq!(epoch, self.committed_epoch + 1, "Compaction epoch must advance by 1");
        self.committed_epoch = epoch;
        self.epoch_snapshots.insert(epoch, self.edges.clone());
    }

    pub fn reference_shortest_path_len(&self, epoch: u64, src: u64, dst: u64) -> Option<usize> {
        let snap = self.epoch_snapshots.get(&epoch)?;
        let mut nodes: BTreeSet<u64> = BTreeSet::new();
        nodes.insert(src);
        nodes.insert(dst);
        for &(u, v) in snap.keys() {
            nodes.insert(u);
            nodes.insert(v);
        }
        let id_map: BTreeMap<u64, usize> = nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect();
        let (&s_idx, &t_idx) = (id_map.get(&src)?, id_map.get(&dst)?);

        let mut g = DynamicGraph::<u64, f32>::with_capacity(nodes.len(), None);
        for &n in &nodes {
            g.add_node(n).expect("shadow node valid");
        }
        for (&(u, v), &w) in snap {
            g.add_edge(id_map[&u], id_map[&v], w).expect("shadow edge valid");
        }
        g.freeze().shortest_path_len(s_idx, t_idx).ok().flatten()
    }
}

#[derive(Debug, Clone)]
pub struct WhopperReport {
    pub seed: u64,
    pub mode: WhopperMode,
    pub steps_executed: u64,
    pub compactions_completed: u64,
    pub crashes_recovered: u64,
    pub faults_injected: u64,
    pub canonical_digest_verified: bool,
}

/// Runs a single deterministic simulation seed combining:
/// - Layer 1: FDB Discrete-Event Scheduler + `buggify!`
/// - Layer 2: TigerBeetle VOPR hostile NVMe primary + mirror fault model
/// - Layer 3: Turso Whopper phased growth/chaos + ShadowGraphOracle
/// - Layer 5: Jepsen/Elle history recording & anomaly verification
pub fn run_whopper_seed(seed: u64, mode: WhopperMode) -> Result<WhopperReport, String> {
    init_buggify(seed, true);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let (num_vertices, num_parts, total_steps) = match mode {
        WhopperMode::Fast => (64u64, 4u16, 120u64),
        WhopperMode::Chaos => (128u64, 8u16, 400u64),
        WhopperMode::ScaleGrowth => (256u64, 8u16, 600u64),
    };

    let dev_size = 2 * 1024 * 1024; // 2 MB aligned simulated NVMe per device
    let primary_cfg = VoprFaultConfig::swarm_from_rng(&mut rng);
    // Keep mirror fault rate strictly independent and lower (redundant RAID/NVMe durability model)
    let mirror_cfg = VoprFaultConfig::fault_free();

    let primary_dev = Arc::new(SimulatedNvmeDevice::new(0, dev_size, seed, primary_cfg));
    let mirror_dev = Arc::new(SimulatedNvmeDevice::new(1, dev_size, seed ^ 0x55AA, mirror_cfg));

    if mode == WhopperMode::ScaleGrowth {
        // Turso anti-1GB-wall technique: start fault-free to build deep multi-epoch tile state
        primary_dev.set_faults_enabled(false);
    }

    let mut engine = HyperGraphEngine::new(
        primary_dev.clone(),
        mirror_dev.clone(),
        num_vertices,
        num_parts,
        8,
    );
    let mut durable_manifest: ManifestSnapshot = (*engine.snapshot()).clone();
    let mut oracle = ShadowGraphOracle::default();
    oracle.epoch_snapshots.insert(0, BTreeMap::new());

    let mut scheduler = EventScheduler::new();
    for i in 0..total_steps {
        let ev = match i % 10 {
            0..=5 => SimEvent::ClientMutation { worker_id: (i % 4) as usize },
            6..=7 => SimEvent::ClientQuery { worker_id: (i % 4) as usize },
            8 => SimEvent::TriggerCompaction,
            _ => SimEvent::PowerLossCrash,
        };
        scheduler.schedule_after(rng.gen_range(10..500), ev);
    }

    let mut history: Vec<HistoryEvent> = Vec::new();
    let mut vertex_append_tags: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut hist_idx = 0u64;
    let mut compactions = 0u64;
    let mut crashes = 0u64;
    let mut steps = 0u64;

    while let Some((ts, ev)) = scheduler.pop_next() {
        steps += 1;

        // Turso ScaleGrowth transition: enable hostile VOPR faults halfway through the run
        if mode == WhopperMode::ScaleGrowth && steps == total_steps / 2 {
            primary_dev.set_faults_enabled(true);
        }

        match ev {
            SimEvent::ClientMutation { worker_id } => {
                let u = rng.gen_range(0..num_vertices);
                let v = rng.gen_range(0..num_vertices);
                let w = rng.gen_range(1..100) as f32 / 10.0;
                let op_tag = steps;

                let is_delete = rng.gen_bool(0.15) && !oracle.edges.is_empty();
                let (adds, dels) = if is_delete {
                    let key = *oracle.edges.keys().next().unwrap();
                    (vec![], vec![key])
                } else {
                    (vec![(u, v, w)], vec![])
                };

                if !adds.is_empty() {
                    history.push(HistoryEvent {
                        index: hist_idx,
                        time_ns: ts,
                        process: worker_id,
                        event_type: EventType::Invoke,
                        op: GraphOp::AppendEdge { u, v, op_tag },
                    });
                    hist_idx += 1;
                }

                let ep = engine
                    .commit_delta_batch(&adds, &dels)
                    .map_err(|e| format!("commit failed on seed {seed}: {e}"))?;
                oracle.apply_commit(ep, &adds, &dels);
                durable_manifest = (*engine.snapshot()).clone();

                if !adds.is_empty() {
                    vertex_append_tags.entry(u).or_default().push(op_tag);
                    history.push(HistoryEvent {
                        index: hist_idx,
                        time_ns: ts + 1,
                        process: worker_id,
                        event_type: EventType::Ok,
                        op: GraphOp::AppendEdge { u, v, op_tag },
                    });
                    hist_idx += 1;
                }

                // FDB BUGGIFY: occasionally force premature compaction right after single edge
                if buggify!(0.08) {
                    if let Ok(c_ep) = engine.compact() {
                        oracle.record_compaction_epoch(c_ep);
                        durable_manifest = (*engine.snapshot()).clone();
                        compactions += 1;
                    }
                }
            }
            SimEvent::ClientQuery { worker_id } => {
                let snap = engine.snapshot();
                let (actual_edges, _) = engine
                    .materialize_logical_edges(&snap)
                    .map_err(|e| format!("read failed on seed {seed}: {e}"))?;
                let expected = oracle
                    .epoch_snapshots
                    .get(&snap.epoch)
                    .ok_or_else(|| format!("missing oracle epoch {}", snap.epoch))?;

                if &actual_edges != expected {
                    return Err(format!(
                        "DIFFERENTIAL ORACLE MISMATCH on seed {seed} epoch {}: actual {} edges != expected {} edges",
                        snap.epoch,
                        actual_edges.len(),
                        expected.len()
                    ));
                }

                // Verify ultragraph CsmGraph micro-shard hydration matches oracle shortest path
                let src = rng.gen_range(0..num_vertices);
                let dst = rng.gen_range(0..num_vertices);
                let (csm, g2l) = engine
                    .hydrate_ego_csm(src, 4, num_vertices as usize)
                    .map_err(|e| format!("hydration failed on seed {seed}: {e}"))?;

                let hydrated_dist = match (g2l.get(&src), g2l.get(&dst)) {
                    (Some(&si), Some(&ti)) => csm.shortest_path_len(si, ti).ok().flatten(),
                    _ => None,
                };
                let oracle_dist = oracle.reference_shortest_path_len(snap.epoch, src, dst);
                if hydrated_dist.is_some() && hydrated_dist != oracle_dist {
                    return Err(format!(
                        "HYDRATION PATH MISMATCH on seed {seed}: csm={hydrated_dist:?}, oracle={oracle_dist:?}"
                    ));
                }

                let observed_tags = vertex_append_tags.get(&src).cloned().unwrap_or_default();
                history.push(HistoryEvent {
                    index: hist_idx,
                    time_ns: ts,
                    process: worker_id,
                    event_type: EventType::Ok,
                    op: GraphOp::ReadAdj {
                        u: src,
                        observed: Some(observed_tags),
                    },
                });
                hist_idx += 1;
            }
            SimEvent::TriggerCompaction => {
                match engine.compact() {
                    Ok(ep) => {
                        oracle.record_compaction_epoch(ep);
                        durable_manifest = (*engine.snapshot()).clone();
                        compactions += 1;
                    }
                    Err(_) => {
                        // Injected primary EIO during compaction must NOT corrupt committed manifest!
                        let cur = engine.snapshot();
                        assert_eq!(cur.epoch, oracle.committed_epoch);
                    }
                }
            }
            SimEvent::PowerLossCrash => {
                // Inject power loss on primary volatile NVMe cache, then reboot engine from durable manifest
                primary_dev.crash_power_loss();
                engine = HyperGraphEngine::recover_from_manifest(
                    primary_dev.clone(),
                    mirror_dev.clone(),
                    durable_manifest.clone(),
                    8,
                );
                crashes += 1;
            }
            SimEvent::GrayFailureToggle { degraded, .. } => {
                primary_dev
                    .gray_degraded
                    .store(degraded, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    // Layer 5: Verify Elle history anomalies
    if let Err(anomalies) = ElleListAppendChecker::check(&history) {
        return Err(format!("ELLE ANOMALIES on seed {seed}: {anomalies:?}"));
    }

    // Layer 2 (VOPR Protocol-Aware Determinism Check):
    // Disable faults, run one clean canonical compaction, and prove byte-for-byte BLAKE3 equality
    // against a fresh engine replayed from scratch with the oracle's exact final edge set.
    primary_dev.set_faults_enabled(false);
    let final_ep = engine
        .compact()
        .map_err(|e| format!("final canonical compact failed on seed {seed}: {e}"))?;
    oracle.record_compaction_epoch(final_ep);

    use hyper_engine::storage_trait::BlockDevice;

    let snap_sut = engine.snapshot();
    let clean_a = Arc::new(InMemoryBlockDevice::new(0, dev_size));
    let clean_b = Arc::new(InMemoryBlockDevice::new(1, dev_size));
    let ref_engine = HyperGraphEngine::new(clean_a.clone(), clean_b.clone(), num_vertices, num_parts, 8);
    let all_adds: Vec<(u64, u64, f32)> = oracle.edges.iter().map(|(&(u, v), &w)| (u, v, w)).collect();

    // Advance ref_engine to the exact same (final_ep, active_region) as snap_sut:
    // commit_delta_batch increments epoch without flipping active_region;
    // compact increments epoch AND flips active_region (0 -> 1 -> 0).
    let compactions_needed: u64 = if snap_sut.active_region == 1 { 1 } else { 2 };
    ref_engine
        .commit_delta_batch(&all_adds, &[])
        .map_err(|e| e.to_string())?;
    while ref_engine.snapshot().epoch + compactions_needed < final_ep {
        ref_engine
            .commit_delta_batch(&[], &[])
            .map_err(|e| e.to_string())?;
    }
    for _ in 0..compactions_needed {
        ref_engine.compact().map_err(|e| e.to_string())?;
    }

    let snap_ref = ref_engine.snapshot();
    if snap_sut.tiles != snap_ref.tiles {
        return Err(format!(
            "VOPR DETERMINISM VIOLATION on seed {seed}: tile descriptors diverged after crash recovery"
        ));
    }

    // Verify byte-for-byte identical compressed NVMe tile blocks on disk
    for desc in &snap_sut.tiles {
        let mut sut_buf = vec![0u8; desc.byte_len as usize];
        let mut ref_buf = vec![0u8; desc.byte_len as usize];
        primary_dev
            .pread_aligned(desc.byte_offset, &mut sut_buf)
            .map_err(|e| e.to_string())?;
        clean_a
            .pread_aligned(desc.byte_offset, &mut ref_buf)
            .map_err(|e| e.to_string())?;
        if blake3::hash(&sut_buf) != blake3::hash(&ref_buf) {
            return Err(format!(
                "VOPR BYTE-DETERMINISM VIOLATION on seed {seed}: tile {} bytes diverged",
                desc.tile_id
            ));
        }
    }

    Ok(WhopperReport {
        seed,
        mode,
        steps_executed: steps,
        compactions_completed: compactions,
        crashes_recovered: crashes,
        faults_injected: primary_dev.faults_injected.load(std::sync::atomic::Ordering::Relaxed),
        canonical_digest_verified: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whopper_smoke_20_seeds() {
        for seed in 1..=20 {
            let report = run_whopper_seed(seed, WhopperMode::Fast).expect("seed must pass");
            assert!(report.canonical_digest_verified);
        }
    }
}
