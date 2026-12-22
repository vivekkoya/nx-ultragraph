use std::thread;
use crate::engine::{HyperEngineError, HyperGraphEngine};
use crate::tile_format::TileDescriptor;
use crate::tpc_runtime::{pin_current_thread_to_core, recommended_tpc_cores};

/// Pure Shared-Nothing Thread-Per-Core (TPC) 2D-grid PageRank.
/// Each core-pinned worker exclusively owns column partitions `{c | c % num_workers == tid}`,
/// reads its own partition tiles, and maintains core-private state slabs with zero Rayon
/// work-stealing and zero cross-NUMA atomics.
pub fn pagerank_2d_grid(
    engine: &HyperGraphEngine,
    damping: f32,
    max_iters: usize,
    tol: f32,
) -> Result<Vec<f32>, HyperEngineError> {
    let snap = engine.snapshot();
    let n = snap.num_vertices as usize;
    if n == 0 {
        return Ok(Vec::new());
    }

    let part_span = HyperGraphEngine::partition_span(snap.num_vertices, snap.num_partitions) as usize;
    let num_parts = snap.num_partitions as usize;

    let mut col_tiles: Vec<Vec<TileDescriptor>> = vec![Vec::new(); num_parts];
    for t in &snap.tiles {
        col_tiles[t.col_part as usize].push(*t);
    }

    // Pass 0: compute exact out-degrees across tiles + deltas
    let mut out_degree = vec![0u32; n];
    for t in &snap.tiles {
        let (edges, _) = engine.read_verified_tile(t)?;
        let row_base = t.row_part as usize * part_span;
        let col_base = t.col_part as usize * part_span;
        for e in edges {
            let u = row_base + e.src_local as usize;
            let v = col_base + e.dst_local as usize;
            let edge_key = (u as u64, v as u64);
            if !snap.delta_tombstones.contains(&edge_key)
                && !snap.delta_adds.contains_key(&edge_key)
                && u < n
            {
                out_degree[u] += 1;
            }
        }
    }
    for &(u, _) in snap.delta_adds.keys() {
        if (u as usize) < n {
            out_degree[u as usize] += 1;
        }
    }

    let inv_n = 1.0f32 / (n as f32);
    let mut rank = vec![inv_n; n];
    let mut next_rank = vec![0.0f32; n];
    let num_workers = recommended_tpc_cores().min(num_parts.max(1));

    for _ in 0..max_iters {
        let mut dangling_sum = 0.0f32;
        for i in 0..n {
            if out_degree[i] == 0 {
                dangling_sum += rank[i];
            }
        }

        let base_val = (1.0 - damping) * inv_n + damping * dangling_sum * inv_n;

        let worker_results: Vec<Result<Vec<(usize, Vec<f32>)>, HyperEngineError>> =
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(num_workers);
                for tid in 0..num_workers {
                    let owned_parts: Vec<(usize, Vec<TileDescriptor>)> = (tid..num_parts)
                        .step_by(num_workers)
                        .map(|cp| (cp, col_tiles[cp].clone()))
                        .collect();
                    let rank_priv = rank.clone();
                    let deg_priv = out_degree.clone();
                    let snap_priv = (*snap).clone();

                    handles.push(scope.spawn(move || {
                        let _ = pin_current_thread_to_core(tid);
                        let mut local_slabs = Vec::with_capacity(owned_parts.len());
                        for (col_p, tiles_for_col) in owned_parts {
                            let col_start = col_p * part_span;
                            let col_end = (col_start + part_span).min(n);
                            let mut local_slab = vec![base_val; col_end.saturating_sub(col_start)];

                            for desc in &tiles_for_col {
                                let (edges, _) = engine.read_verified_tile(desc)?;
                                let row_base = desc.row_part as usize * part_span;
                                for e in edges {
                                    let u = row_base + e.src_local as usize;
                                    let v_local = e.dst_local as usize;
                                    let v_global = col_start + v_local;
                                    let edge_key = (u as u64, v_global as u64);
                                    if u < n
                                        && v_local < local_slab.len()
                                        && !snap_priv.delta_tombstones.contains(&edge_key)
                                        && !snap_priv.delta_adds.contains_key(&edge_key)
                                        && deg_priv[u] > 0
                                    {
                                        local_slab[v_local] +=
                                            damping * (rank_priv[u] / deg_priv[u] as f32);
                                    }
                                }
                            }
                            local_slabs.push((col_start, local_slab));
                        }
                        Ok(local_slabs)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("TPC PageRank worker"))
                    .collect()
            });

        for res in worker_results {
            for (col_start, slab) in res? {
                next_rank[col_start..col_start + slab.len()].copy_from_slice(&slab);
            }
        }

        for &(u, v) in snap.delta_adds.keys() {
            let (ui, vi) = (u as usize, v as usize);
            if ui < n && vi < n && out_degree[ui] > 0 {
                next_rank[vi] += damping * (rank[ui] / out_degree[ui] as f32);
            }
        }

        let mut l1_diff = 0.0f32;
        for i in 0..n {
            l1_diff += (rank[i] - next_rank[i]).abs();
        }

        std::mem::swap(&mut rank, &mut next_rank);
        if l1_diff < tol {
            break;
        }
    }

    Ok(rank)
}
