use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use parking_lot::Mutex;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use hyper_engine::storage_trait::BlockDevice;
use hyper_engine::tile_format::ALIGNMENT;

pub const SECTOR_SIZE: usize = 512;

/// TigerBeetle VOPR hostile NVMe fault profile randomized per swarm seed.
#[derive(Clone, Debug)]
pub struct VoprFaultConfig {
    pub unfsynced_drop_prob: f64,
    pub torn_write_prob: f64,
    pub misdirected_write_prob: f64,
    pub bit_rot_read_prob: f64,
    pub phantom_write_prob: f64,
    pub io_error_prob: f64,
}

impl VoprFaultConfig {
    pub fn fault_free() -> Self {
        Self {
            unfsynced_drop_prob: 0.0,
            torn_write_prob: 0.0,
            misdirected_write_prob: 0.0,
            bit_rot_read_prob: 0.0,
            phantom_write_prob: 0.0,
            io_error_prob: 0.0,
        }
    }

    pub fn swarm_from_rng(rng: &mut ChaCha8Rng) -> Self {
        Self {
            unfsynced_drop_prob: rng.gen_range(0.1..0.6),
            torn_write_prob: rng.gen_range(0.05..0.35),
            misdirected_write_prob: rng.gen_range(0.0..0.02),
            bit_rot_read_prob: rng.gen_range(0.01..0.08),
            phantom_write_prob: rng.gen_range(0.0..0.01),
            io_error_prob: rng.gen_range(0.005..0.04),
        }
    }
}

#[derive(Clone)]
struct PendingWrite {
    offset: u64,
    data: Vec<u8>,
}

struct NvmeInner {
    durable_flash: Vec<u8>,
    volatile_cache: Vec<PendingWrite>,
    rng: ChaCha8Rng,
    cfg: VoprFaultConfig,
}

/// Deterministic NVMe block device modeling durable NAND flash vs. volatile DRAM controller cache.
pub struct SimulatedNvmeDevice {
    device_id: u16,
    inner: Mutex<NvmeInner>,
    pub faults_enabled: AtomicBool,
    pub gray_degraded: AtomicBool,
    pub faults_injected: AtomicU64,
}

impl SimulatedNvmeDevice {
    pub fn new(device_id: u16, size_bytes: usize, seed: u64, cfg: VoprFaultConfig) -> Self {
        assert_eq!(size_bytes % ALIGNMENT, 0, "VOPR invariant: NVMe size must be 4KB aligned");
        Self {
            device_id,
            inner: Mutex::new(NvmeInner {
                durable_flash: vec![0u8; size_bytes],
                volatile_cache: Vec::new(),
                rng: ChaCha8Rng::seed_from_u64(seed ^ ((device_id as u64 + 1) * 0x9E37_79B9)),
                cfg,
            }),
            faults_enabled: AtomicBool::new(true),
            gray_degraded: AtomicBool::new(false),
            faults_injected: AtomicU64::new(0),
        }
    }

    pub fn set_faults_enabled(&self, enabled: bool) {
        self.faults_enabled.store(enabled, Ordering::SeqCst);
    }

    /// Simulates instantaneous power loss: reorders, drops, or tears unfsynced writes at 512B sectors.
    pub fn crash_power_loss(&self) {
        let mut guard = self.inner.lock();
        let inner = &mut *guard;
        let active = self.faults_enabled.load(Ordering::Relaxed);
        let mut pending = std::mem::take(&mut inner.volatile_cache);

        // Shuffle volatile cache to emulate NVMe controller write reordering
        for i in (1..pending.len()).rev() {
            let j = inner.rng.gen_range(0..=i);
            pending.swap(i, j);
        }

        for w in pending {
            if active && inner.rng.gen_bool(inner.cfg.unfsynced_drop_prob) {
                self.faults_injected.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let start = w.offset as usize;
            if active && inner.rng.gen_bool(inner.cfg.torn_write_prob) && w.data.len() > SECTOR_SIZE {
                self.faults_injected.fetch_add(1, Ordering::Relaxed);
                let sectors = w.data.len() / SECTOR_SIZE;
                let split = inner.rng.gen_range(1..sectors);
                let bytes = split * SECTOR_SIZE;
                inner.durable_flash[start..start + bytes].copy_from_slice(&w.data[..bytes]);
            } else {
                inner.durable_flash[start..start + w.data.len()].copy_from_slice(&w.data);
            }
        }
    }
}

impl BlockDevice for SimulatedNvmeDevice {
    fn device_id(&self) -> u16 {
        self.device_id
    }

    fn capacity_bytes(&self) -> usize {
        self.inner.lock().durable_flash.len()
    }

    fn pread_aligned(&self, offset: u64, out: &mut [u8]) -> io::Result<usize> {
        assert_eq!(offset as usize % ALIGNMENT, 0, "O_DIRECT read offset unaligned");
        assert_eq!(out.len() % ALIGNMENT, 0, "O_DIRECT read length unaligned");

        let mut guard = self.inner.lock();
        let inner = &mut *guard;
        let active = self.faults_enabled.load(Ordering::Relaxed);

        if active && inner.rng.gen_bool(inner.cfg.io_error_prob) {
            self.faults_injected.fetch_add(1, Ordering::Relaxed);
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }

        let start = offset as usize;
        let end = start + out.len();
        out.copy_from_slice(&inner.durable_flash[start..end]);

        for w in &inner.volatile_cache {
            let ws = w.offset as usize;
            let we = ws + w.data.len();
            if ws < end && we > start {
                let os = ws.max(start);
                let oe = we.min(end);
                out[(os - start)..(oe - start)].copy_from_slice(&w.data[(os - ws)..(oe - ws)]);
            }
        }

        if active && inner.rng.gen_bool(inner.cfg.bit_rot_read_prob) && !out.is_empty() {
            self.faults_injected.fetch_add(1, Ordering::Relaxed);
            let idx = inner.rng.gen_range(0..out.len());
            let bit = 1u8 << inner.rng.gen_range(0..8);
            out[idx] ^= bit;
        }

        Ok(out.len())
    }

    fn pwrite_aligned(&self, offset: u64, data: &[u8]) -> io::Result<usize> {
        assert_eq!(offset as usize % ALIGNMENT, 0, "O_DIRECT write offset unaligned");
        assert_eq!(data.len() % ALIGNMENT, 0, "O_DIRECT write length unaligned");

        let mut guard = self.inner.lock();
        let inner = &mut *guard;
        let active = self.faults_enabled.load(Ordering::Relaxed);
        assert!(offset as usize + data.len() <= inner.durable_flash.len());

        if active && inner.rng.gen_bool(inner.cfg.io_error_prob) {
            self.faults_injected.fetch_add(1, Ordering::Relaxed);
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }

        let target_offset = if active && inner.rng.gen_bool(inner.cfg.misdirected_write_prob) {
            self.faults_injected.fetch_add(1, Ordering::Relaxed);
            let max_pages = (inner.durable_flash.len() - data.len()) / ALIGNMENT;
            (inner.rng.gen_range(0..=max_pages) * ALIGNMENT) as u64
        } else {
            offset
        };

        inner.volatile_cache.push(PendingWrite {
            offset: target_offset,
            data: data.to_vec(),
        });
        Ok(data.len())
    }

    fn fsync(&self) -> io::Result<()> {
        let mut guard = self.inner.lock();
        let inner = &mut *guard;
        let active = self.faults_enabled.load(Ordering::Relaxed);

        if active && inner.rng.gen_bool(inner.cfg.io_error_prob) {
            self.faults_injected.fetch_add(1, Ordering::Relaxed);
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }

        let pending = std::mem::take(&mut inner.volatile_cache);
        for w in pending {
            if active && inner.rng.gen_bool(inner.cfg.phantom_write_prob) {
                self.faults_injected.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let s = w.offset as usize;
            inner.durable_flash[s..s + w.data.len()].copy_from_slice(&w.data);
        }
        Ok(())
    }

    fn durable_checksum(&self) -> [u8; 32] {
        let inner = self.inner.lock();
        *blake3::hash(&inner.durable_flash).as_bytes()
    }
}
