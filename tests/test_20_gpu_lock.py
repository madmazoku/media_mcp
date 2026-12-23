#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GpuLock: in-process exclusion plus an OS file lock that a second lock object (= another process) must respect."""

import sys
import tempfile
import threading
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.gpu_lock import GpuLock


class GpuLockTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.path = (Path(self._td.name) / "workflows" / ".gpu.lock").as_posix()

    def tearDown(self):
        self._td.cleanup()

    def test_thread_exclusion_and_locked_flag(self):
        lock = GpuLock(lambda: self.path)
        self.assertFalse(lock.locked())
        with lock:
            self.assertTrue(lock.locked())
            self.assertFalse(lock.acquire(blocking=False))
        self.assertFalse(lock.locked())

    def test_second_lock_object_models_another_process(self):
        a, b = GpuLock(lambda: self.path), GpuLock(lambda: self.path)
        with a:
            self.assertTrue(b.locked(), "other process must see the GPU as busy")
            self.assertFalse(b.acquire(blocking=False))
            self.assertFalse(b.acquire(timeout=0.3))
            self.assertFalse(b._tlock.locked(), "failed acquire must not leak the thread lock")
        self.assertTrue(b.acquire(blocking=False))
        b.release()

    def test_blocking_acquire_waits_for_release(self):
        a, b = GpuLock(lambda: self.path), GpuLock(lambda: self.path)
        got = []
        a.acquire()
        t = threading.Thread(target=lambda: (b.acquire(), got.append(True), b.release()))
        t.start()
        t.join(0.5)
        self.assertFalse(got)
        a.release()
        t.join(3)
        self.assertEqual(got, [True])

    def test_degrades_to_thread_lock_without_path(self):
        lock = GpuLock(lambda: "")
        with lock:
            self.assertTrue(lock.locked())
        self.assertFalse(lock.locked())


if __name__ == "__main__":
    unittest.main()
