#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for core.ffmpeg_engine: stdin isolation, timeouts, error propagation,
concat list escaping and temp-file cleanup.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import config, ffmpeg_engine


def _completed(returncode=0, stdout=b"", stderr=b""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class TestFfmpegEngine(unittest.TestCase):

    def setUp(self):
        self._saved = (config.FFMPEG_BIN, config.FFPROBE_BIN)
        config.FFMPEG_BIN = "ffmpeg"
        config.FFPROBE_BIN = "ffprobe"

    def tearDown(self):
        config.FFMPEG_BIN, config.FFPROBE_BIN = self._saved

    def test_run_isolates_stdin_and_sets_timeout(self):
        with patch("subprocess.run", return_value=_completed(stdout=b"12.5\n")) as run:
            self.assertEqual(ffmpeg_engine.get_duration("a.mp4"), 12.5)
        kwargs = run.call_args.kwargs
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["timeout"], ffmpeg_engine.PROBE_TIMEOUT_SEC)

    def test_get_duration_raises_with_stderr_tail(self):
        with patch("subprocess.run", return_value=_completed(returncode=1, stderr=b"moov atom not found")):
            with self.assertRaises(RuntimeError) as ctx:
                ffmpeg_engine.get_duration("broken.mp4")
        self.assertIn("moov atom not found", str(ctx.exception))

    def test_get_duration_rejects_unparsable_output(self):
        with patch("subprocess.run", return_value=_completed(stdout=b"N/A\n")):
            with self.assertRaises(RuntimeError):
                ffmpeg_engine.get_duration("weird.mp4")

    def test_timeout_is_reported(self):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="ffprobe", timeout=60)):
            with self.assertRaises(RuntimeError) as ctx:
                ffmpeg_engine.get_duration("hung.mp4")
        self.assertIn("timed out", str(ctx.exception))

    def test_concat_escapes_quotes_uses_hyphen_name_and_cleans_up_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            seen = {}

            def fake_run(cmd, **kwargs):
                list_path = Path(cmd[cmd.index("-i") + 1])
                seen["name"] = list_path.name
                seen["content"] = list_path.read_text(encoding="utf-8")
                seen["nostdin"] = "-nostdin" in cmd
                return _completed(returncode=1, stderr=b"boom")

            with patch.object(config, "get_temp_dir", return_value=Path(td)), \
                 patch("subprocess.run", side_effect=fake_run):
                with self.assertRaises(RuntimeError):
                    ffmpeg_engine.concat_videos(["it's-a.mp4", "b.mp4"], str(Path(td) / "out.mp4"))

            self.assertIn("'\\''", seen["content"])
            self.assertRegex(seen["name"], r"^\d{8}-\d{6}-[0-9a-f]{6}-concat\.txt$")
            self.assertTrue(seen["nostdin"])
            self.assertEqual(list(Path(td).glob("*-concat.txt")), [], "concat list must be removed even on failure")

    def test_extract_poster_fails_loudly_when_no_file_created(self):
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "poster.png")
            with patch("subprocess.run", return_value=_completed()):
                with self.assertRaises(RuntimeError):
                    ffmpeg_engine.extract_poster("v.mp4", out)


if __name__ == "__main__":
    unittest.main()
