//! CXL 3.0 Memory-Tiered CSR Slab (`LocalDram` hot vertex arrays + `CxlPooled` cold edge arrays)
//! with portable software prefetch hints.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTier {
    LocalDram,
    CxlPooled,
}

/// Portable non-faulting read prefetch hint (compiles to `_mm_prefetch` on x86_64).
#[inline(always)]
pub fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// Tier-separated CSR graph layout:
/// - Hot vertex arrays (`row_ptr`) pinned to `LocalDram` (~80 ns latency)
/// - Cold bulk edge arrays (`col_idx`, `weights`) placed on `CxlPooled` (~250–400 ns)
///   with configurable software prefetch lookahead to hide CXL fabric latency.
pub struct TieredCsrSlab {
    pub num_vertices: usize,
    pub vertex_tier: MemoryTier,
    pub edge_tier: MemoryTier,
    pub prefetch_distance: usize,
    pub row_ptr: Box<[u32]>,
    pub col_idx: Box<[u32]>,
    pub weights: Box<[f32]>,
}

impl TieredCsrSlab {
    pub fn from_csr(
        num_vertices: usize,
        row_ptr: Box<[u32]>,
        col_idx: Box<[u32]>,
        weights: Box<[f32]>,
        prefetch_distance: usize,
    ) -> Self {
        assert_eq!(row_ptr.len(), num_vertices + 1);
        assert_eq!(col_idx.len(), weights.len());
        Self {
            num_vertices,
            vertex_tier: MemoryTier::LocalDram,
            edge_tier: MemoryTier::CxlPooled,
            prefetch_distance: prefetch_distance.max(1),
            row_ptr,
            col_idx,
            weights,
        }
    }

    /// Zero-allocation prefetched PageRank pull/push step hiding CXL edge-array latency.
    /// Returns L1 convergence residual.
    pub fn pagerank_step_prefetched(
        &self,
        rank_in: &[f32],
        rank_out: &mut [f32],
        damping: f32,
    ) -> f32 {
        let n = self.num_vertices;
        if n == 0 {
            return 0.0;
        }
        let inv_n = 1.0f32 / (n as f32);
        let mut dangling = 0.0f32;
        for u in 0..n {
            if self.row_ptr[u + 1] == self.row_ptr[u] {
                dangling += rank_in[u];
            }
        }
        let base = (1.0 - damping) * inv_n + damping * dangling * inv_n;
        rank_out[..n].fill(base);

        let pf = self.prefetch_distance;
        for u in 0..n {
            let start = self.row_ptr[u] as usize;
            let end = self.row_ptr[u + 1] as usize;
            let deg = end - start;
            if deg > 0 {
                let contrib = damping * (rank_in[u] / deg as f32);
                for idx in start..end {
                    if idx + pf < end {
                        let next_v = self.col_idx[idx + pf] as usize;
                        if next_v < n {
                            prefetch_read(rank_out.as_ptr().wrapping_add(next_v));
                        }
                    }
                    let v = self.col_idx[idx] as usize;
                    if v < n {
                        rank_out[v] += contrib;
                    }
                }
            }
        }

        let mut l1 = 0.0f32;
        for u in 0..n {
            l1 += (rank_in[u] - rank_out[u]).abs();
        }
        l1
    }
}
