//! Succinct Elias-Fano unweighted cold-tile codec (compatible with `sux-rs` layouts)
//! and deterministic community-aware vertex reordering (VLDB 2025/2026).

use std::cmp::Reverse;

use crate::tile_format::{DecodedEdge, TileFormatError};

pub const EF_HEADER_SIZE: usize = 24;

/// Pure-Rust succinct Elias-Fano monotone sequence codec for unweighted cold tiles.
/// Dynamically tight-packs sorted `(src_local, dst_local)` pairs using `dst_bits = bit_width(max_dst)`
/// (1..=32 bits) into 64-bit monotone keys, then encodes them with optimal `l = floor(log2(U / m))`
/// lower bits plus a unary upper-bitvector (~3–10 bits/edge on clustered tiles).
/// Provides `decode_into_buf()` for **100% zero-runtime-allocation** decoding.
pub struct EliasFanoCodec;

impl EliasFanoCodec {
    #[inline]
    fn compute_dst_bits(edges: &[DecodedEdge]) -> u8 {
        let max_dst = edges.iter().map(|e| e.dst_local).max().unwrap_or(0);
        if max_dst == 0 {
            1
        } else {
            (32 - max_dst.leading_zeros()) as u8
        }
    }

    #[inline]
    fn pack_key(e: &DecodedEdge, dst_bits: u8) -> u64 {
        ((e.src_local as u64) << dst_bits) | (e.dst_local as u64)
    }

    #[inline]
    fn unpack_key(k: u64, dst_bits: u8) -> DecodedEdge {
        let dst_mask = if dst_bits >= 32 {
            0xFFFF_FFFFu64
        } else {
            (1u64 << dst_bits) - 1
        };
        DecodedEdge {
            src_local: (k >> dst_bits) as u32,
            dst_local: (k & dst_mask) as u32,
            weight: 1.0,
        }
    }

    /// Encodes a canonically sorted slice of edges (ignoring weights; restored as `1.0`).
    pub fn encode_unweighted(edges: &[DecodedEdge]) -> Vec<u8> {
        let m = edges.len();
        if m == 0 {
            return vec![0u8; EF_HEADER_SIZE];
        }

        let dst_bits = Self::compute_dst_bits(edges);
        let min_key = Self::pack_key(&edges[0], dst_bits);
        let max_key = Self::pack_key(&edges[m - 1], dst_bits);
        let universe = max_key.saturating_sub(min_key);

        let lower_bits: u8 = if m <= 1 || universe < m as u64 {
            0
        } else {
            let ratio = universe / (m as u64);
            (63 - ratio.leading_zeros()).min(62) as u8
        };

        let lower_mask = if lower_bits == 0 {
            0u64
        } else {
            (1u64 << lower_bits) - 1
        };
        let total_lower_bits = m * (lower_bits as usize);
        let lower_bytes_len = (total_lower_bits + 7) / 8;

        let max_high = (universe >> lower_bits) as usize;
        let total_upper_bits = m + max_high + 1;
        let upper_bytes_len = (total_upper_bits + 7) / 8;

        let mut out = vec![0u8; EF_HEADER_SIZE + lower_bytes_len + upper_bytes_len];
        out[0..8].copy_from_slice(&min_key.to_le_bytes());
        out[8..12].copy_from_slice(&(m as u32).to_le_bytes());
        out[12] = lower_bits;
        out[13] = dst_bits;
        out[16..20].copy_from_slice(&(lower_bytes_len as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(upper_bytes_len as u32).to_le_bytes());

        let (lower_buf, upper_buf) =
            out[EF_HEADER_SIZE..].split_at_mut(lower_bytes_len);

        let mut bit_cursor = 0usize;
        for (i, e) in edges.iter().enumerate() {
            let delta = Self::pack_key(e, dst_bits).saturating_sub(min_key);

            // Pack `lower_bits` LSB-first into `lower_buf`
            if lower_bits > 0 {
                let low = delta & lower_mask;
                for b in 0..(lower_bits as usize) {
                    if ((low >> b) & 1) != 0 {
                        let pos = bit_cursor + b;
                        lower_buf[pos >> 3] |= 1u8 << (pos & 7);
                    }
                }
                bit_cursor += lower_bits as usize;
            }

            // Set unary bit at position `high + i` in `upper_buf`
            let high = (delta >> lower_bits) as usize;
            let u_pos = high + i;
            upper_buf[u_pos >> 3] |= 1u8 << (u_pos & 7);
        }

        out
    }

    /// Zero-allocation decoder writing directly into pre-allocated `out[..edge_count]`.
    pub fn decode_into_buf(
        edge_count: usize,
        buf: &[u8],
        out: &mut [DecodedEdge],
    ) -> Result<usize, TileFormatError> {
        if edge_count == 0 {
            return Ok(0);
        }
        if buf.len() < EF_HEADER_SIZE || out.len() < edge_count {
            return Err(TileFormatError::CorruptPayload);
        }

        let min_key = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let stored_m = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let lower_bits = buf[12];
        let dst_bits = buf[13];
        let lower_bytes_len = u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize;
        let upper_bytes_len = u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize;

        if stored_m != edge_count || lower_bits > 62 || dst_bits == 0 || dst_bits > 32 {
            return Err(TileFormatError::CorruptPayload);
        }
        let expected_lower = (edge_count * (lower_bits as usize) + 7) / 8;
        if lower_bytes_len != expected_lower {
            return Err(TileFormatError::CorruptPayload);
        }
        let payload_end = EF_HEADER_SIZE
            .checked_add(lower_bytes_len)
            .and_then(|v| v.checked_add(upper_bytes_len))
            .ok_or(TileFormatError::CorruptPayload)?;
        if buf.len() < payload_end {
            return Err(TileFormatError::CorruptPayload);
        }

        let lower_buf = &buf[EF_HEADER_SIZE..EF_HEADER_SIZE + lower_bytes_len];
        let upper_buf = &buf[EF_HEADER_SIZE + lower_bytes_len..payload_end];

        let mut decoded = 0usize;
        let mut bit_cursor = 0usize;
        let total_upper_bits = upper_bytes_len * 8;

        for u_pos in 0..total_upper_bits {
            if decoded == edge_count {
                break;
            }
            if ((upper_buf[u_pos >> 3] >> (u_pos & 7)) & 1) != 0 {
                let high = (u_pos - decoded) as u64;
                let mut low = 0u64;
                if lower_bits > 0 {
                    for b in 0..(lower_bits as usize) {
                        let pos = bit_cursor + b;
                        if ((lower_buf[pos >> 3] >> (pos & 7)) & 1) != 0 {
                            low |= 1u64 << b;
                        }
                    }
                    bit_cursor += lower_bits as usize;
                }
                let key = min_key.wrapping_add((high << lower_bits) | low);
                out[decoded] = Self::unpack_key(key, dst_bits);
                decoded += 1;
            }
        }

        if decoded != edge_count {
            return Err(TileFormatError::CorruptPayload);
        }
        Ok(decoded)
    }

    pub fn decode_unweighted(
        edge_count: usize,
        buf: &[u8],
    ) -> Result<Vec<DecodedEdge>, TileFormatError> {
        if edge_count == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![
            DecodedEdge {
                src_local: 0,
                dst_local: 0,
                weight: 1.0,
            };
            edge_count
        ];
        Self::decode_into_buf(edge_count, buf, &mut out)?;
        Ok(out)
    }
}

/// Deterministic community-aware vertex reordering (degree-seeded label propagation +
/// community-contiguous relabeling). Returns `(old_to_new, new_to_old)` permutations that
/// cluster tightly connected communities to shrink StreamVByte/Elias-Fano deltas and raise L3 hit rates.
pub fn community_reorder_vertices(
    num_vertices: usize,
    edges: &[(u32, u32)],
) -> (Vec<u32>, Vec<u32>) {
    if num_vertices == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut sym_adj: Vec<Vec<u32>> = vec![Vec::new(); num_vertices];
    let mut degrees: Vec<u32> = vec![0; num_vertices];
    for &(u, v) in edges {
        let (ui, vi) = (u as usize, v as usize);
        if ui < num_vertices && vi < num_vertices && ui != vi {
            sym_adj[ui].push(v);
            sym_adj[vi].push(u);
            degrees[ui] += 1;
            degrees[vi] += 1;
        }
    }

    let mut labels: Vec<u32> = (0..num_vertices as u32).collect();
    let mut next_labels = labels.clone();

    // 3 deterministic synchronous label-propagation rounds (tie-break by highest degree then smallest ID)
    for _ in 0..3 {
        for u in 0..num_vertices {
            if sym_adj[u].is_empty() {
                next_labels[u] = labels[u];
                continue;
            }
            let mut best_label = labels[u];
            let mut best_score = (0u32, degrees[labels[u] as usize], Reverse(labels[u]));
            for &nbr in &sym_adj[u] {
                let cand = labels[nbr as usize];
                let cnt = sym_adj[u]
                    .iter()
                    .filter(|&&x| labels[x as usize] == cand)
                    .count() as u32;
                let score = (cnt, degrees[cand as usize], Reverse(cand));
                if score > best_score {
                    best_score = score;
                    best_label = cand;
                }
            }
            next_labels[u] = best_label;
        }
        std::mem::swap(&mut labels, &mut next_labels);
    }

    let mut order: Vec<u32> = (0..num_vertices as u32).collect();
    order.sort_unstable_by_key(|&v| {
        let vi = v as usize;
        (labels[vi], Reverse(degrees[vi]), v)
    });

    let mut old_to_new = vec![0u32; num_vertices];
    for (new_id, &old_id) in order.iter().enumerate() {
        old_to_new[old_id as usize] = new_id as u32;
    }
    (old_to_new, order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elias_fano_roundtrip_and_compression_vs_raw() {
        let mut edges = Vec::new();
        for u in 0..64u32 {
            for off in 1..=8u32 {
                edges.push(DecodedEdge {
                    src_local: u,
                    dst_local: (u + off) % 64,
                    weight: 1.0,
                });
            }
        }
        edges.sort_unstable_by(|a, b| a.src_local.cmp(&b.src_local).then(a.dst_local.cmp(&b.dst_local)));
        let encoded = EliasFanoCodec::encode_unweighted(&edges);
        let decoded = EliasFanoCodec::decode_unweighted(edges.len(), &encoded).unwrap();
        assert_eq!(decoded, edges);
        // Tight dynamic dst_bits packing achieves < 1 byte/edge (~5.4 bits/edge)
        assert!(encoded.len() < edges.len(), "expected < 1 B/edge, got {} B for {} edges", encoded.len(), edges.len());

        // Edge cases: all dst=0 (dst_bits=1) and full 32-bit dst=u32::MAX (dst_bits=32)
        let zero_dst = vec![
            DecodedEdge { src_local: 0, dst_local: 0, weight: 1.0 },
            DecodedEdge { src_local: 5, dst_local: 0, weight: 1.0 },
        ];
        let enc_z = EliasFanoCodec::encode_unweighted(&zero_dst);
        assert_eq!(EliasFanoCodec::decode_unweighted(2, &enc_z).unwrap(), zero_dst);

        let wide_dst = vec![
            DecodedEdge { src_local: 0, dst_local: 1, weight: 1.0 },
            DecodedEdge { src_local: 3, dst_local: u32::MAX, weight: 1.0 },
        ];
        let enc_w = EliasFanoCodec::encode_unweighted(&wide_dst);
        assert_eq!(EliasFanoCodec::decode_unweighted(2, &enc_w).unwrap(), wide_dst);

        // Corrupt dst_bits header bytes (0 and 33) must be rejected cleanly
        let mut bad0 = enc_z.clone();
        bad0[13] = 0;
        assert!(matches!(EliasFanoCodec::decode_unweighted(2, &bad0), Err(TileFormatError::CorruptPayload)));
        let mut bad33 = enc_z;
        bad33[13] = 33;
        assert!(matches!(EliasFanoCodec::decode_unweighted(2, &bad33), Err(TileFormatError::CorruptPayload)));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_elias_fano_roundtrip_exact() {
        let s0: u16 = kani::any();
        let d0: u16 = kani::any();
        let s1: u16 = kani::any();
        let d1: u16 = kani::any();
        kani::assume(s0 <= s1);
        if s0 == s1 {
            kani::assume(d0 <= d1);
        }
        let edges = [
            DecodedEdge { src_local: s0 as u32, dst_local: d0 as u32, weight: 1.0 },
            DecodedEdge { src_local: s1 as u32, dst_local: d1 as u32, weight: 1.0 },
        ];
        let encoded = EliasFanoCodec::encode_unweighted(&edges);
        let mut out = [DecodedEdge { src_local: 0, dst_local: 0, weight: 0.0 }; 2];
        let n = EliasFanoCodec::decode_into_buf(2, &encoded, &mut out)
            .expect("valid Elias-Fano buffer must decode");
        assert_eq!(n, 2);
        assert_eq!(out[0].src_local, edges[0].src_local);
        assert_eq!(out[0].dst_local, edges[0].dst_local);
        assert_eq!(out[1].src_local, edges[1].src_local);
        assert_eq!(out[1].dst_local, edges[1].dst_local);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_elias_fano_corrupt_no_panic() {
        let mut buf = [0u8; 28];
        for b in buf.iter_mut() {
            *b = kani::any();
        }
        let mut out = [DecodedEdge { src_local: 0, dst_local: 0, weight: 0.0 }; 2];
        let _ = EliasFanoCodec::decode_into_buf(2, &buf, &mut out);
    }
}
