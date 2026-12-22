use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Snapshot of allocator telemetry captured across a strictly guarded hot phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocStats {
    pub total_alloc_calls: u64,
    pub total_realloc_calls: u64,
    pub total_dealloc_calls: u64,
    pub live_bytes: usize,
    pub peak_bytes: usize,
    pub guarded_alloc_violations: u64,
    pub guarded_realloc_violations: u64,
    pub guarded_dealloc_violations: u64,
    pub first_violation_size: usize,
    pub first_violation_align: usize,
}

impl AllocStats {
    pub fn total_violations(&self) -> u64 {
        self.guarded_alloc_violations
            + self.guarded_realloc_violations
            + self.guarded_dealloc_violations
    }
}

/// Global allocator wrapper over `std::alloc::System` enforcing zero runtime heap activity
/// during armed hot execution windows. All recording uses lock-free atomics (never allocates).
pub struct StrictZeroAlloc {
    armed: AtomicBool,
    total_allocs: AtomicU64,
    total_reallocs: AtomicU64,
    total_deallocs: AtomicU64,
    live_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
    viol_allocs: AtomicU64,
    viol_reallocs: AtomicU64,
    viol_deallocs: AtomicU64,
    first_viol_size: AtomicUsize,
    first_viol_align: AtomicUsize,
}

impl StrictZeroAlloc {
    pub const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            total_allocs: AtomicU64::new(0),
            total_reallocs: AtomicU64::new(0),
            total_deallocs: AtomicU64::new(0),
            live_bytes: AtomicUsize::new(0),
            peak_bytes: AtomicUsize::new(0),
            viol_allocs: AtomicU64::new(0),
            viol_reallocs: AtomicU64::new(0),
            viol_deallocs: AtomicU64::new(0),
            first_viol_size: AtomicUsize::new(0),
            first_viol_align: AtomicUsize::new(0),
        }
    }

    /// Resets violation counters and arms zero-allocation enforcement across ALL threads.
    pub fn arm(&self) {
        self.viol_allocs.store(0, Ordering::SeqCst);
        self.viol_reallocs.store(0, Ordering::SeqCst);
        self.viol_deallocs.store(0, Ordering::SeqCst);
        self.first_viol_size.store(0, Ordering::SeqCst);
        self.first_viol_align.store(0, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
    }

    /// Disarms enforcement and returns the captured allocator telemetry.
    pub fn disarm(&self) -> AllocStats {
        self.armed.store(false, Ordering::SeqCst);
        self.snapshot()
    }

    pub fn snapshot(&self) -> AllocStats {
        AllocStats {
            total_alloc_calls: self.total_allocs.load(Ordering::SeqCst),
            total_realloc_calls: self.total_reallocs.load(Ordering::SeqCst),
            total_dealloc_calls: self.total_deallocs.load(Ordering::SeqCst),
            live_bytes: self.live_bytes.load(Ordering::SeqCst),
            peak_bytes: self.peak_bytes.load(Ordering::SeqCst),
            guarded_alloc_violations: self.viol_allocs.load(Ordering::SeqCst),
            guarded_realloc_violations: self.viol_reallocs.load(Ordering::SeqCst),
            guarded_dealloc_violations: self.viol_deallocs.load(Ordering::SeqCst),
            first_violation_size: self.first_viol_size.load(Ordering::SeqCst),
            first_violation_align: self.first_viol_align.load(Ordering::SeqCst),
        }
    }

    #[inline]
    fn record_peak(&self, current: usize) {
        let mut prev = self.peak_bytes.load(Ordering::Relaxed);
        while current > prev {
            match self.peak_bytes.compare_exchange_weak(
                prev,
                current,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
    }

    #[inline]
    fn record_first_violation(&self, layout: Layout) {
        let _ = self.first_viol_size.compare_exchange(
            0,
            layout.size(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        let _ = self.first_viol_align.compare_exchange(
            0,
            layout.align(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }
}

unsafe impl GlobalAlloc for StrictZeroAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.total_allocs.fetch_add(1, Ordering::Relaxed);
        if self.armed.load(Ordering::Relaxed) {
            self.viol_allocs.fetch_add(1, Ordering::Relaxed);
            self.record_first_violation(layout);
        }
        // SAFETY: Delegates directly to `std::alloc::System` with caller-validated `layout`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let cur = self.live_bytes.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            self.record_peak(cur);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.total_deallocs.fetch_add(1, Ordering::Relaxed);
        if self.armed.load(Ordering::Relaxed) {
            self.viol_deallocs.fetch_add(1, Ordering::Relaxed);
            self.record_first_violation(layout);
        }
        self.live_bytes.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: Caller guarantees `ptr` was allocated by `System` with matching `layout`.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        self.total_reallocs.fetch_add(1, Ordering::Relaxed);
        if self.armed.load(Ordering::Relaxed) {
            self.viol_reallocs.fetch_add(1, Ordering::Relaxed);
            let _ = self.first_viol_size.compare_exchange(
                0,
                new_size,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            let _ = self.first_viol_align.compare_exchange(
                0,
                layout.align(),
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        // SAFETY: Caller guarantees `ptr`/`layout` validity and non-zero `new_size` contract.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                let diff = new_size - layout.size();
                let cur = self.live_bytes.fetch_add(diff, Ordering::Relaxed) + diff;
                self.record_peak(cur);
            } else {
                let diff = layout.size() - new_size;
                self.live_bytes.fetch_sub(diff, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}
