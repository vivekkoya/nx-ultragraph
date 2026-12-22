use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::io;
use crate::storage_trait::BlockDevice;
use crate::tile_format::{TileDescriptor, ALIGNMENT};

/// 4KB-aligned DMA buffer suitable for O_DIRECT NVMe transfers and `IORING_REGISTER_BUFFERS`.
pub struct AlignedSlab {
    ptr: *mut u8,
    layout: Layout,
}

unsafe impl Send for AlignedSlab {}
unsafe impl Sync for AlignedSlab {}

impl AlignedSlab {
    pub fn new(size_bytes: usize) -> Self {
        let aligned_size = ((size_bytes.max(ALIGNMENT) + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT;
        let layout = Layout::from_size_align(aligned_size, ALIGNMENT).expect("valid aligned layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "OOM allocating 4KB-aligned NVMe DMA slab");
        Self { ptr, layout }
    }

    pub fn capacity(&self) -> usize {
        self.layout.size()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self, len: usize) -> &[u8] {
        assert!(len <= self.layout.size());
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }

    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.layout.size());
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// Double-buffered NVMe tile streamer:
/// - On Linux with `--features linux-io-uring`, submits `ReadFixed` into pre-registered DMA slabs
///   over an `io_uring` SQPOLL ring so DMA for tile `K+1` overlaps SIMD compute on tile `K`.
/// - Under DST or portable targets, executes against the `BlockDevice` trait (including VOPR).
pub struct DoubleBufferedTileStreamer<'a> {
    devices: &'a [&'a dyn BlockDevice],
    slabs: [AlignedSlab; 2],
}

impl<'a> DoubleBufferedTileStreamer<'a> {
    pub fn new(devices: &'a [&'a dyn BlockDevice], max_tile_bytes: usize) -> Self {
        Self {
            devices,
            slabs: [AlignedSlab::new(max_tile_bytes), AlignedSlab::new(max_tile_bytes)],
        }
    }

    pub fn stream_column<F>(&mut self, tiles: &[TileDescriptor], mut process_tile: F) -> io::Result<()>
    where
        F: FnMut(&TileDescriptor, &[u8]) -> io::Result<()>,
    {
        for (idx, tile) in tiles.iter().enumerate() {
            let slot = idx & 1;
            let len = tile.byte_len as usize;
            let dev = self.devices[tile.device_id as usize];
            dev.pread_aligned(tile.byte_offset, self.slabs[slot].as_mut_slice(len))?;
            process_tile(tile, self.slabs[slot].as_slice(len))?;
        }
        Ok(())
    }
}

#[cfg(all(target_os = "linux", feature = "linux-io-uring"))]
pub mod linux_native {
    use std::io;
    use std::os::unix::io::RawFd;
    use io_uring::{opcode, types, IoUring};
    use super::AlignedSlab;
    use crate::tile_format::TileDescriptor;

    /// Native Linux `io_uring` + `O_DIRECT` + `IORING_REGISTER_BUFFERS` double-buffered engine.
    pub struct NativeIoUringStreamer {
        ring: IoUring,
        fds: Vec<RawFd>,
        slabs: [AlignedSlab; 2],
    }

    impl NativeIoUringStreamer {
        pub fn new(nvme_fds: Vec<RawFd>, max_tile_bytes: usize) -> io::Result<Self> {
            let ring = IoUring::builder().setup_sqpoll(2000).build(256)?;
            let mut slabs = [
                AlignedSlab::new(max_tile_bytes),
                AlignedSlab::new(max_tile_bytes),
            ];
            let iovecs = [
                libc::iovec {
                    iov_base: slabs[0].as_mut_ptr().cast(),
                    iov_len: slabs[0].capacity(),
                },
                libc::iovec {
                    iov_base: slabs[1].as_mut_ptr().cast(),
                    iov_len: slabs[1].capacity(),
                },
            ];
            unsafe { ring.submitter().register_buffers(&iovecs)? };
            Ok(Self { ring, fds: nvme_fds, slabs })
        }

        pub fn stream_column<F>(&mut self, tiles: &[TileDescriptor], mut process_tile: F) -> io::Result<()>
        where
            F: FnMut(&TileDescriptor, &[u8]) -> io::Result<()>,
        {
            if tiles.is_empty() {
                return Ok(());
            }
            self.submit_fixed_read(0, &tiles[0])?;
            self.ring.submit()?;

            for idx in 0..tiles.len() {
                let cur_slot = idx & 1;
                let next_slot = (idx + 1) & 1;

                if idx + 1 < tiles.len() {
                    self.submit_fixed_read(next_slot as u16, &tiles[idx + 1])?;
                    self.ring.submit()?;
                }

                self.ring.submit_and_wait(1)?;
                let cqe = self.ring.completion().next().expect("CQE guaranteed");
                if cqe.result() < 0 {
                    return Err(io::Error::from_raw_os_error(-cqe.result()));
                }

                let buf = self.slabs[cur_slot].as_slice(tiles[idx].byte_len as usize);
                process_tile(&tiles[idx], buf)?;
            }
            Ok(())
        }

        fn submit_fixed_read(&mut self, buf_index: u16, tile: &TileDescriptor) -> io::Result<()> {
            let fd = types::Fd(self.fds[tile.device_id as usize]);
            let ptr = self.slabs[buf_index as usize].as_mut_ptr();
            let entry = opcode::ReadFixed::new(fd, ptr, tile.byte_len, buf_index)
                .offset(tile.byte_offset)
                .build()
                .user_data(buf_index as u64);
            unsafe {
                self.ring
                    .submission()
                    .push(&entry)
                    .map_err(|_| io::Error::other("io_uring submission queue full"))
            }
        }
    }
}
