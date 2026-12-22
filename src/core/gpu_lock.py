#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU serialization lock that works across threads AND processes.

A plain threading.Lock does not protect the GPU when the CLI, a stdio server and an SSE server run side by side
(the A1111 backend has no queue at all). GpuLock combines an in-process lock with an advisory OS file lock
(msvcrt on Windows, fcntl elsewhere) kept in the artifact workflows directory. If the lock file cannot be used
(no output dir configured, read-only filesystem) it degrades to the thread lock only and says so once on stderr.
"""

from __future__ import annotations
import sys
import time
import threading
from pathlib import Path
from typing import Callable, Optional

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

POLL_INTERVAL_SEC = 0.25
LOCK_FILE_NAME = ".gpu.lock"


def _try_lock(fh) -> bool:
    try:
        if sys.platform == "win32":
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh) -> None:
    try:
        if sys.platform == "win32":
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


class GpuLock:
    """Context-manager lock with the subset of the threading.Lock API used by the project."""

    def __init__(self, path_provider: Callable[[], str]):
        self._path_provider = path_provider
        self._tlock = threading.Lock()
        self._fh = None
        self._warned = False

    def _open_file(self):
        raw = self._path_provider()
        if not raw:
            return None
        try:
            p = Path(raw)
            p.parent.mkdir(parents=True, exist_ok=True)
            fh = open(p, "a+b")
            fh.seek(0, 2)
            if fh.tell() == 0:
                fh.write(b"\0")
                fh.flush()
            return fh
        except OSError as ex:
            if not self._warned:
                self._warned = True
                sys.stderr.write(f"[gpu-lock] cross-process lock unavailable ({ex}); using in-process lock only\n")
                sys.stderr.flush()
            return None

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
        if not self._tlock.acquire(blocking, timeout if (blocking and timeout is not None and timeout >= 0) else -1):
            return False
        fh = self._open_file()
        if fh is None:
            return True
        while not _try_lock(fh):
            if not blocking or (deadline is not None and time.monotonic() >= deadline):
                fh.close()
                self._tlock.release()
                return False
            time.sleep(POLL_INTERVAL_SEC)
        self._fh = fh
        return True

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is not None:
            _unlock(fh)
            fh.close()
        self._tlock.release()

    def locked(self) -> bool:
        """True while any thread of this process or any other process holds the GPU."""
        if self._tlock.locked():
            return True
        fh = self._open_file()
        if fh is None:
            return False
        try:
            if _try_lock(fh):
                _unlock(fh)
                return False
            return True
        finally:
            fh.close()

    def __enter__(self) -> "GpuLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def default_lock_path() -> str:
    from . import config
    return (Path(config.WORKFLOWS_DIR) / LOCK_FILE_NAME).as_posix() if config.WORKFLOWS_DIR else ""
