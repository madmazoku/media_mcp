#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automatic cleanup of the temp folder: old files and the folders they leave empty."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import config


def touch(path: Path, age_hours: float = 0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    ts = time.time() - age_hours * 3600
    os.utime(path, (ts, ts))


def age_dir(path: Path, age_hours: float):
    ts = time.time() - age_hours * 3600
    os.utime(path, (ts, ts))


class TempCleanupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for p in (patch.object(config, "get_temp_dir", return_value=self.root),
                  patch.object(config, "TEMP_RETENTION_HOURS", 24),
                  patch.object(config, "_last_temp_cleanup", 0.0)):
            p.start()
            self.addCleanup(p.stop)

    def test_old_files_go_recent_files_stay_in_every_subfolder(self):
        touch(self.root / "old.png", 30)
        touch(self.root / "new.png", 1)
        touch(self.root / "uploads" / "old-up.png", 48)
        touch(self.root / "uploads" / "new-up.png", 2)
        removed = config.cleanup_temp_dir(force=True)
        self.assertEqual(removed, 2)
        self.assertFalse((self.root / "old.png").exists())
        self.assertFalse((self.root / "uploads" / "old-up.png").exists())
        self.assertTrue((self.root / "new.png").exists())
        self.assertTrue((self.root / "uploads" / "new-up.png").exists())

    def test_empty_old_folders_are_removed_nested_and_the_root_is_kept(self):
        touch(self.root / "a" / "b" / "c" / "f.png", 40)
        for d in (self.root / "a" / "b" / "c", self.root / "a" / "b", self.root / "a"):
            age_dir(d, 40)
        config.cleanup_temp_dir(force=True)
        self.assertFalse((self.root / "a").exists())
        self.assertTrue(self.root.is_dir())

    def test_young_empty_folder_and_non_empty_folder_are_kept(self):
        (self.root / "fresh").mkdir()
        touch(self.root / "busy" / "recent.png", 1)
        age_dir(self.root / "busy", 40)
        config.cleanup_temp_dir(force=True)
        self.assertTrue((self.root / "fresh").is_dir())
        self.assertTrue((self.root / "busy" / "recent.png").exists())

    def test_zero_disables_and_throttle_skips_repeat_runs(self):
        touch(self.root / "old.png", 100)
        with patch.object(config, "TEMP_RETENTION_HOURS", 0):
            self.assertEqual(config.cleanup_temp_dir(force=True), 0)
        self.assertTrue((self.root / "old.png").exists())
        self.assertEqual(config.cleanup_temp_dir(), 1)
        touch(self.root / "old2.png", 100)
        self.assertEqual(config.cleanup_temp_dir(), 0)  # throttled
        self.assertTrue((self.root / "old2.png").exists())
        self.assertEqual(config.cleanup_temp_dir(force=True), 1)


if __name__ == "__main__":
    unittest.main()
