use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hyper_engine::formal_model::{
    verify_cow_protocol_exhaustively, verify_phase_gates_exhaustively,
};
use hyper_engine::io_uring_streamer::DoubleBufferedTileStreamer;
use hyper_engine::pagerank::pagerank_2d_grid;
use hyper_engine::storage_trait::{BlockDevice, InMemoryBlockDevice};
use hyper_engine::tile_format::{
    pack_aligned_tile, unpack_and_verify_tile, DecodedEdge, StreamVByteCodec, TileFormatError,
    ALIGNMENT, TILE_HEADER_SIZE,
};
use hyper_engine::HyperGraphEngine;

/// Fault-injecting BlockDevice wrapper for deterministic failover and mutation testing.
struct FaultyDevice {
    inner: InMemoryBlockDevice,
    fail_reads: AtomicBool,
    fail_writes: AtomicBool,
    corrupt_reads: AtomicBool,
}

impl FaultyDevice {
    fn new(id: u16, size: usize) -> Self {
        Self {
            inner: InMemoryBlockDevice::new(id, size),
            fail_reads: AtomicBool::new(false),
            fail_writes: AtomicBool::new(false),
            corrupt_reads: AtomicBool::new(false),
        }
    }
}

impl BlockDevice for FaultyDevice {
    fn device_id(&self) -> u16 {
        self.inner.device_id()
    }
    fn capacity_bytes(&self) -> usize {
        self.inner.capacity_bytes()
    }
    fn pread_aligned(&self, offset: u64, out: &mut [u8]) -> io::Result<usize> {
        if self.fail_reads.load(Ordering::SeqCst) {
            return Err(io::Error::from_raw_os_error(5));
        }
        let n = self.inner.pread_aligned(offset, out)?;
        if self.corrupt_reads.load(Ordering::SeqCst) && !out.is_empty() {
            out[TILE_HEADER_SIZE] ^= 0x80;
        }
        Ok(n)
    }
    fn pwrite_aligned(&self, offset: u64, data: &[u8]) -> io::Result<usize> {
        if self.fail_writes.load(Ordering::SeqCst) {
            return Err(io::Error::from_raw_os_error(5));
        }
        self.inner.pwrite_aligned(offset, data)
    }
    fn fsync(&self) -> io::Result<()> {
        if self.fail_writes.load(Ordering::SeqCst) {
            return Err(io::Error::from_raw_os_error(5));
        }
        self.inner.fsync()
    }
    fn durable_checksum(&self) -> [u8; 32] {
        self.inner.durable_checksum()
    }
}

// --- Mutation Killers: StreamVByteCodec across all 4 varint byte-width classes ---

#[test]
fn streamvbyte_kills_all_varint_width_and_delta_mutants() {
    let edges = vec![
        // 1-byte deltas (<= 0xFF)
        DecodedEdge { src_local: 0, dst_local: 1, weight: 0.25 },
        DecodedEdge { src_local: 0, dst_local: 255, weight: 0.5 },
        // 2-byte deltas (0x100..=0xFFFF)
        DecodedEdge { src_local: 0, dst_local: 0x0200, weight: 1.0 },
        DecodedEdge { src_local: 0x0300, dst_local: 0x0105, weight: 2.0 },
        // 3-byte deltas (0x1_0000..=0xFF_FFFF)
        DecodedEdge { src_local: 0x0300, dst_local: 0x05_0105, weight: 3.5 },
        DecodedEdge { src_local: 0x08_0300, dst_local: 0x0002_0001, weight: 4.5 },
        // 4-byte deltas (> 0xFF_FFFF)
        DecodedEdge { src_local: 0x0208_0300, dst_local: 0x0300_0007, weight: 9.75 },
    ];
    let encoded = StreamVByteCodec::encode_edges(&edges);
    let decoded = StreamVByteCodec::decode_edges(edges.len(), &encoded).unwrap();
    assert_eq!(decoded, edges);

    // Empty edge list boundary
    assert_eq!(StreamVByteCodec::decode_edges(0, &[]).unwrap(), Vec::new());

    // Truncation & corruption rejection
    assert!(matches!(
        StreamVByteCodec::decode_edges(1, &[0u8; 7]),
        Err(TileFormatError::CorruptPayload)
    ));
    assert!(matches!(
        StreamVByteCodec::decode_edges(edges.len(), &encoded[..encoded.len() - 1]),
        Err(TileFormatError::CorruptPayload)
    ));
}

// --- Mutation Killers: TileHeader 128B layout, BLAKE3 coverage, & error discrimination ---

#[test]
fn tile_header_kills_magic_id_epoch_padding_and_alignment_mutants() {
    let edges = vec![
        DecodedEdge { src_local: 10, dst_local: 2, weight: 3.0 },
        DecodedEdge { src_local: 1, dst_local: 9, weight: 1.0 },
    ];
    let block = pack_aligned_tile(42, 2, 3, 99, edges);
    assert_eq!(block.len(), ALIGNMENT);

    let (hdr, decoded) = unpack_and_verify_tile(42, 99, &block).unwrap();
    assert_eq!(hdr.row_part, 2);
    assert_eq!(hdr.col_part, 3);
    assert_eq!(hdr.tile_id, 42);
    assert_eq!(hdr.epoch, 99);
    // Canonical sort verified
    assert_eq!(decoded[0].src_local, 1);
    assert_eq!(decoded[1].src_local, 10);

    // Unaligned buffer rejected
    assert!(matches!(
        unpack_and_verify_tile(42, 99, &block[..ALIGNMENT - 1]),
        Err(TileFormatError::BufferTooSmall(_))
    ));
    // Wrong tile_id rejected
    assert!(matches!(
        unpack_and_verify_tile(43, 99, &block),
        Err(TileFormatError::InvalidMagic)
    ));
    // Wrong epoch rejected (phantom fsync guard)
    assert!(matches!(
        unpack_and_verify_tile(42, 100, &block),
        Err(TileFormatError::StaleEpoch { expected: 100, found: 99 })
    ));
    // Corrupt magic rejected
    let mut bad_magic = block.clone();
    bad_magic[0] ^= 0xFF;
    assert!(matches!(
        unpack_and_verify_tile(42, 99, &bad_magic),
        Err(TileFormatError::InvalidMagic)
    ));
    // Flip bit in header metadata region [10..96] -> BLAKE3 mismatch
    let mut bad_hdr = block.clone();
    bad_hdr[10] ^= 0x01;
    assert!(matches!(
        unpack_and_verify_tile(42, 99, &bad_hdr),
        Err(TileFormatError::ChecksumMismatch)
    ));
    // Flip bit in trailing zero-padding at end of 4KB block -> BLAKE3 mismatch
    let mut bad_pad = block.clone();
    bad_pad[ALIGNMENT - 1] ^= 0x01;
    assert!(matches!(
        unpack_and_verify_tile(42, 99, &bad_pad),
        Err(TileFormatError::ChecksumMismatch)
    ));
}

// --- Verification: CoW Ping-Pong Compaction, Tombstone Resurrection, & Mirror Failover ---

#[test]
fn cow_pingpong_tombstone_resurrection_and_failover() {
    let prim = Arc::new(FaultyDevice::new(0, 512 * 1024));
    let mirr = Arc::new(FaultyDevice::new(1, 512 * 1024));
    let engine = HyperGraphEngine::new(prim.clone(), mirr.clone(), 32, 4, 3);

    assert_eq!(engine.snapshot().active_region, 0);
    let e1 = engine.commit_delta_batch(&[(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0)], &[]).unwrap();
    assert_eq!(e1, 1);

    let c1 = engine.compact().unwrap();
    assert_eq!(c1, 2);
    assert_eq!(engine.snapshot().active_region, 1);

    // Delete (1, 2) and compact -> flips back to region 0
    engine.commit_delta_batch(&[], &[(1, 2)]).unwrap();
    let c2 = engine.compact().unwrap();
    assert_eq!(c2, 4);
    assert_eq!(engine.snapshot().active_region, 0);

    let (edges_after_del, _) = engine.materialize_logical_edges(&engine.snapshot()).unwrap();
    assert_eq!(edges_after_del.len(), 2);
    assert!(!edges_after_del.contains_key(&(1, 2)));

    // Resurrect (1, 2) with new weight 9.5 and inject EIO during compaction -> live state intact!
    engine.commit_delta_batch(&[(1, 2, 9.5)], &[]).unwrap();
    prim.fail_writes.store(true, Ordering::SeqCst);
    assert!(engine.compact().is_err());
    prim.fail_writes.store(false, Ordering::SeqCst);

    // Active region stayed 0, and logical state includes resurrected (1, 2)
    assert_eq!(engine.snapshot().active_region, 0);
    let (edges_resurrected, _) = engine.materialize_logical_edges(&engine.snapshot()).unwrap();
    assert_eq!(edges_resurrected.get(&(1, 2)), Some(&9.5));

    // Corrupt primary reads -> transparent failover to mirror recovers exact tiles
    engine.compact().unwrap();
    prim.corrupt_reads.store(true, Ordering::SeqCst);
    let (edges_failover, recovered) = engine.materialize_logical_edges(&engine.snapshot()).unwrap();
    assert!(recovered, "Expected failover recovery flag to be true");
    assert_eq!(edges_failover.get(&(1, 2)), Some(&9.5));
    prim.corrupt_reads.store(false, Ordering::SeqCst);

    // Primary EIO on reads -> transparent failover to mirror
    prim.fail_reads.store(true, Ordering::SeqCst);
    let (edges_eio_failover, recovered_eio) = engine.materialize_logical_edges(&engine.snapshot()).unwrap();
    assert!(recovered_eio);
    assert_eq!(edges_eio_failover.len(), 3);
}

// --- Verification + Mutation Killer: PageRank Conservation & Delta Overwrite Parity ---

#[test]
fn pagerank_conservation_dangling_mass_and_delta_overwrite_parity() {
    let p1 = Arc::new(InMemoryBlockDevice::new(0, 512 * 1024));
    let m1 = Arc::new(InMemoryBlockDevice::new(1, 512 * 1024));
    let eng_mixed = HyperGraphEngine::new(p1, m1, 8, 2, 16);

    // Compact initial edges including a dangling node (vertex 7 has out-degree 0)
    eng_mixed
        .commit_delta_batch(&[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (2, 7, 1.0)], &[])
        .unwrap();
    eng_mixed.compact().unwrap();

    // Overwrite existing edge (0, 1) in delta_adds AND add new edge (3, 0) AND delete (2, 7)
    eng_mixed
        .commit_delta_batch(&[(0, 1, 5.0), (3, 0, 1.0)], &[(2, 7)])
        .unwrap();

    let pr_uncompacted = pagerank_2d_grid(&eng_mixed, 0.85, 50, 1e-6).unwrap();
    let sum: f32 = pr_uncompacted.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-4,
        "PageRank must conserve probability mass = 1.0, got {sum}"
    );
    assert!(pr_uncompacted.iter().all(|&r| r > 0.0));

    // Compact and verify PageRank matches uncompacted (proves no double-counting of overwritten delta edges!)
    eng_mixed.compact().unwrap();
    let pr_compacted = pagerank_2d_grid(&eng_mixed, 0.85, 50, 1e-6).unwrap();
    for i in 0..8 {
        assert!(
            (pr_uncompacted[i] - pr_compacted[i]).abs() < 1e-5,
            "Mismatch at vertex {i}: uncompacted={} vs compacted={}",
            pr_uncompacted[i],
            pr_compacted[i]
        );
    }

    // DoubleBufferedTileStreamer sanity check
    let dev = InMemoryBlockDevice::new(0, 64 * 1024);
    let tile_bytes = pack_aligned_tile(1, 0, 0, 1, vec![DecodedEdge { src_local: 0, dst_local: 1, weight: 1.0 }]);
    dev.pwrite_aligned(0, &tile_bytes).unwrap();
    let devs: [&dyn BlockDevice; 1] = [&dev];
    let mut streamer = DoubleBufferedTileStreamer::new(&devs, ALIGNMENT);
    let mut seen = 0usize;
    let desc = hyper_engine::TileDescriptor {
        tile_id: 1,
        row_part: 0,
        col_part: 0,
        device_id: 0,
        flags: 1,
        byte_offset: 0,
        byte_len: ALIGNMENT as u32,
        edge_count: 1,
        epoch: 1,
    };
    streamer
        .stream_column(&[desc], |d, buf| {
            let (_, e) = unpack_and_verify_tile(d.tile_id, d.epoch, buf).unwrap();
            seen += e.len();
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, 1);
}

#[test]
fn formal_state_space_models_verified_in_integration() {
    let cow_states = verify_cow_protocol_exhaustively(4).unwrap();
    let gate_states = verify_phase_gates_exhaustively().unwrap();
    assert!(cow_states > 50);
    assert!(gate_states > 10);
}
