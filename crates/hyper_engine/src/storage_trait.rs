use std::io;
use parking_lot::Mutex;
use crate::tile_format::ALIGNMENT;

/// Unified storage abstraction shared by production O_DIRECT/io_uring NVMe stripes
/// and TigerBeetle VOPR SimulatedNvmeDevice under deterministic simulation.
pub trait BlockDevice: Send + Sync {
    fn device_id(&self) -> u16;
    fn capacity_bytes(&self) -> usize;
    fn pread_aligned(&self, offset: u64, out: &mut [u8]) -> io::Result<usize>;
    fn pwrite_aligned(&self, offset: u64, data: &[u8]) -> io::Result<usize>;
    fn fsync(&self) -> io::Result<()>;
    fn durable_checksum(&self) -> [u8; 32];
}

/// Clean in-memory block device for unit testing and benchmarking.
pub struct InMemoryBlockDevice {
    id: u16,
    buf: Mutex<Vec<u8>>,
}

impl InMemoryBlockDevice {
    pub fn new(id: u16, size_bytes: usize) -> Self {
        assert_eq!(size_bytes % ALIGNMENT, 0);
        Self {
            id,
            buf: Mutex::new(vec![0u8; size_bytes]),
        }
    }
}

impl BlockDevice for InMemoryBlockDevice {
    fn device_id(&self) -> u16 {
        self.id
    }

    fn capacity_bytes(&self) -> usize {
        self.buf.lock().len()
    }

    fn pread_aligned(&self, offset: u64, out: &mut [u8]) -> io::Result<usize> {
        assert_eq!(offset as usize % ALIGNMENT, 0);
        assert_eq!(out.len() % ALIGNMENT, 0);
        let guard = self.buf.lock();
        let start = offset as usize;
        out.copy_from_slice(&guard[start..start + out.len()]);
        Ok(out.len())
    }

    fn pwrite_aligned(&self, offset: u64, data: &[u8]) -> io::Result<usize> {
        assert_eq!(offset as usize % ALIGNMENT, 0);
        assert_eq!(data.len() % ALIGNMENT, 0);
        let mut guard = self.buf.lock();
        let start = offset as usize;
        guard[start..start + data.len()].copy_from_slice(data);
        Ok(data.len())
    }

    fn fsync(&self) -> io::Result<()> {
        Ok(())
    }

    fn durable_checksum(&self) -> [u8; 32] {
        let guard = self.buf.lock();
        *blake3::hash(&guard).as_bytes()
    }
}
