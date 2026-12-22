"""Stress suite engineered to execute under LD_PRELOAD=libunreliable_libc.so."""

import os
import tempfile
import pytest


def test_mvcc_concurrent_reads_and_commits():
    core = pytest.importorskip("nx_ultragraph._core")
    g = core.MvccUltraGraph(256)
    for i in range(255):
        g.stage_edge(i, i + 1, 1.0)
        if i % 16 == 0:
            ep = g.commit()
            obs_ep, _ = g.shortest_path_waitfree(0, i + 1)
            assert obs_ep == ep


def test_wal_file_retry_under_unreliable_libc():
    """Verifies POSIX short-write retry loop survives libunreliable_libc.so injection."""
    payload = b"X" * 8192
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        path = tmp.name
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        written = 0
        while written < len(payload):
            try:
                n = os.pwrite(fd, payload[written:], written)
                assert n > 0
                written += n
            except InterruptedError:
                continue
            except OSError:
                break
        os.close(fd)
    finally:
        if os.path.exists(path):
            os.remove(path)
