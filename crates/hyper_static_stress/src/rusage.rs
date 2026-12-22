/// Returns process peak Resident Set Size (maxrss) in bytes without heap allocation.
#[cfg(unix)]
pub fn max_rss_bytes() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            #[cfg(target_os = "macos")]
            {
                // macOS reports ru_maxrss in bytes
                usage.ru_maxrss as u64
            }
            #[cfg(not(target_os = "macos"))]
            {
                // Linux/BSD report ru_maxrss in KiB
                (usage.ru_maxrss as u64) * 1024
            }
        } else {
            0
        }
    }
}

#[cfg(not(unix))]
pub fn max_rss_bytes() -> u64 {
    0
}
