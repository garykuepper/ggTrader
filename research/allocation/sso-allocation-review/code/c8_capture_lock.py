"""Serialize C8 readers and writers with both collector locks."""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_TIMEOUT = 180.0


@contextmanager
def capture_lock(root: Path, *, timeout: float = LOCK_TIMEOUT) -> Iterator[None]:
    """Acquire the timer lock and collector's directory lock with a bounded wait."""
    lock_path = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    lock_path /= "ggtrader-c8-capture.lock"
    deadline = time.monotonic() + timeout
    with lock_path.open("a") as lock:
        descriptor = None
        try:
            _acquire(lock.fileno(), deadline, str(lock_path))
            descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            _acquire(descriptor, deadline, str(root))
            yield
        finally:
            if descriptor is not None:
                os.close(descriptor)
            fcntl.flock(lock, fcntl.LOCK_UN)


def _acquire(descriptor: int, deadline: float, name: str) -> None:
    """Wait briefly for an exclusive advisory lock."""
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for capture lock: {name}") from None
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
