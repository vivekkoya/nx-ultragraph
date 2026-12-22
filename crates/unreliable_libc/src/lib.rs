//! Turso-style `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` syscall fault injector.
//! Intercepts POSIX `pwrite`/`pwrite64`, `pread`/`pread64`, and `fsync` to inject
//! short writes, `EINTR`, `ENOSPC`, and `EIO` into unmodified Rust + Python binaries.
//! Updated for Rust 2024 Edition (`#[unsafe(no_mangle)]` & explicit `unsafe` blocks).

#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use libc::{c_int, c_void, off_t, size_t, ssize_t};

#[cfg(any(target_os = "linux", target_os = "macos"))]
static CALL_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn should_inject(modulus: u64) -> bool {
    let n = CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    modulus > 0 && (n % modulus == modulus - 1)
}

#[cfg(target_os = "linux")]
unsafe fn set_errno(val: c_int) {
    // SAFETY: `__errno_location()` returns a valid thread-local pointer on Linux.
    unsafe {
        *libc::__errno_location() = val;
    }
}

#[cfg(target_os = "macos")]
unsafe fn set_errno(val: c_int) {
    // SAFETY: `__error()` returns a valid thread-local pointer on macOS.
    unsafe {
        *libc::__error() = val;
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
unsafe fn intercept_pwrite(
    sym_name: &[u8],
    fd: c_int,
    buf: *const c_void,
    count: size_t,
    offset: off_t,
) -> ssize_t {
    // SAFETY: `sym_name` is NUL-terminated; `dlsym(RTLD_NEXT, ...)` resolves the real libc symbol
    // whose C ABI matches `extern "C" fn(c_int, *const c_void, size_t, off_t) -> ssize_t`.
    let real_fn: unsafe extern "C" fn(c_int, *const c_void, size_t, off_t) -> ssize_t = unsafe {
        let sym = libc::dlsym(libc::RTLD_NEXT, sym_name.as_ptr().cast());
        assert!(!sym.is_null(), "failed to resolve next pwrite symbol");
        std::mem::transmute(sym)
    };

    if should_inject(997) && count > 512 {
        // SAFETY: Forwarding half of caller's valid buffer `[buf, buf + count)` to libc `pwrite`.
        return unsafe { real_fn(fd, buf, count / 2, offset) };
    }
    if should_inject(1999) {
        // SAFETY: Setting thread-local `errno` before returning `-1`.
        unsafe { set_errno(libc::EINTR) };
        return -1;
    }
    if should_inject(4999) {
        // SAFETY: Setting thread-local `errno` before returning `-1`.
        unsafe { set_errno(libc::ENOSPC) };
        return -1;
    }
    // SAFETY: Forwarding caller arguments unchanged to the underlying libc `pwrite` symbol.
    unsafe { real_fn(fd, buf, count, offset) }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
unsafe fn intercept_pread(
    sym_name: &[u8],
    fd: c_int,
    buf: *mut c_void,
    count: size_t,
    offset: off_t,
) -> ssize_t {
    // SAFETY: `sym_name` is NUL-terminated; `dlsym(RTLD_NEXT, ...)` resolves the real libc symbol
    // whose C ABI matches `extern "C" fn(c_int, *mut c_void, size_t, off_t) -> ssize_t`.
    let real_fn: unsafe extern "C" fn(c_int, *mut c_void, size_t, off_t) -> ssize_t = unsafe {
        let sym = libc::dlsym(libc::RTLD_NEXT, sym_name.as_ptr().cast());
        assert!(!sym.is_null(), "failed to resolve next pread symbol");
        std::mem::transmute(sym)
    };

    if should_inject(1499) && count > 512 {
        // SAFETY: Forwarding half of caller's valid buffer `[buf, buf + count)` to libc `pread`.
        return unsafe { real_fn(fd, buf, count / 2, offset) };
    }
    if should_inject(2999) {
        // SAFETY: Setting thread-local `errno` before returning `-1`.
        unsafe { set_errno(libc::EINTR) };
        return -1;
    }
    // SAFETY: Forwarding caller arguments unchanged to the underlying libc `pread` symbol.
    unsafe { real_fn(fd, buf, count, offset) }
}

#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pwrite64(
    fd: c_int,
    buf: *const c_void,
    count: size_t,
    offset: off_t,
) -> ssize_t {
    // SAFETY: Exported preload shim delegating with caller-validated POSIX arguments.
    unsafe { intercept_pwrite(b"pwrite64\0", fd, buf, count, offset) }
}

#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pread64(
    fd: c_int,
    buf: *mut c_void,
    count: size_t,
    offset: off_t,
) -> ssize_t {
    // SAFETY: Exported preload shim delegating with caller-validated POSIX arguments.
    unsafe { intercept_pread(b"pread64\0", fd, buf, count, offset) }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pwrite(
    fd: c_int,
    buf: *const c_void,
    count: size_t,
    offset: off_t,
) -> ssize_t {
    // SAFETY: Exported preload shim delegating with caller-validated POSIX arguments.
    unsafe { intercept_pwrite(b"pwrite\0", fd, buf, count, offset) }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pread(
    fd: c_int,
    buf: *mut c_void,
    count: size_t,
    offset: off_t,
) -> ssize_t {
    // SAFETY: Exported preload shim delegating with caller-validated POSIX arguments.
    unsafe { intercept_pread(b"pread\0", fd, buf, count, offset) }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fsync(fd: c_int) -> c_int {
    // SAFETY: Resolves underlying libc `fsync` symbol matching `extern "C" fn(c_int) -> c_int`.
    let real_fn: unsafe extern "C" fn(c_int) -> c_int = unsafe {
        let sym = libc::dlsym(libc::RTLD_NEXT, b"fsync\0".as_ptr().cast());
        assert!(!sym.is_null(), "failed to resolve next fsync symbol");
        std::mem::transmute(sym)
    };

    if should_inject(3989) {
        // SAFETY: Setting thread-local `errno` before returning `-1`.
        unsafe { set_errno(libc::EIO) };
        return -1;
    }
    // SAFETY: Forwarding `fd` to the underlying libc `fsync`.
    unsafe { real_fn(fd) }
}
