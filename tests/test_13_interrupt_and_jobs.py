#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regression tests for interrupt-flag hygiene and JobManager cancellation races.
"""

import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import comfy_client, tools, video_pipeline
from core.job_manager import JobManager


class TestInterruptHygiene(unittest.TestCase):

    def tearDown(self):
        comfy_client.reset_interrupt()
        video_pipeline._INTERRUPT_REQUESTED = False

    def test_stale_interrupt_does_not_abort_next_image_job(self):
        comfy_client._INTERRUPT_FLAG = True  # media_interrupt received while the server was idle
        seen = {}

        def fake_generate(args):
            seen["interrupted_at_start"] = comfy_client.is_interrupted()
            return False, None, None, {"error": "stop here"}

        with patch("core.image_engine.generate_image", side_effect=fake_generate):
            tools.execute_image_generate({"engine": "sdxl", "model": "m", "prompt": "p"})

        self.assertFalse(seen["interrupted_at_start"])

    def test_media_interrupt_posts_backend_interrupt_once(self):
        calls = []

        def fake_request(endpoint, data=None, method="GET", raw=False, timeout=30):
            calls.append(endpoint)
            return {}

        with patch.object(comfy_client, "make_request", side_effect=fake_request), \
             patch.object(tools.a1111_client, "interrupt", return_value=True):
            res = tools.execute_media_interrupt({})

        self.assertFalse(res["interrupted"])  # nothing was running: the answer must not claim an interruption
        self.assertIn("Nothing was running", res["message"])
        self.assertEqual(calls.count("/interrupt"), 1)

    def test_media_interrupt_reports_true_while_gpu_is_busy(self):
        with patch.object(comfy_client, "make_request", return_value={}), \
             patch.object(tools.a1111_client, "interrupt", return_value=True), \
             tools._GPU_LOCK:
            res = tools.execute_media_interrupt({})
        self.assertTrue(res["interrupted"])

    def test_reload_modules_refuses_while_generation_runs(self):
        with patch.object(tools, "RELOAD_LOCK_TIMEOUT_SEC", 0.05), \
             patch.object(tools, "reload_core_modules") as reload_mock:
            holder_ready = threading.Event()
            release = threading.Event()

            def hold():
                with tools._GPU_LOCK:
                    holder_ready.set()
                    release.wait(5)

            t = threading.Thread(target=hold)
            t.start()
            holder_ready.wait(5)
            try:
                with self.assertRaises(RuntimeError):
                    tools.execute_media_reload_modules({})
                reload_mock.assert_not_called()
            finally:
                release.set()
                t.join()

    def test_request_interrupt_can_skip_backend_notification(self):
        with patch.object(comfy_client, "interrupt") as ci:
            video_pipeline.request_interrupt(notify_backend=False)
            ci.assert_not_called()
            video_pipeline.request_interrupt()
            ci.assert_called_once()


class TestJobManagerRaces(unittest.TestCase):

    def test_create_job_refuses_to_overwrite_active_record(self):
        mgr = JobManager(maxlen=10)
        mgr.create_job("DUP-1", "s.json", {})
        with self.assertRaises(RuntimeError):
            mgr.create_job("DUP-1", "s.json", {})

    def test_create_job_allows_reusing_finished_prefix(self):
        mgr = JobManager(maxlen=10)
        mgr.create_job("DUP-2", "s.json", {})
        mgr.fail_job("DUP-2", "boom")
        mgr.create_job("DUP-2", "s.json", {})  # terminal record may be replaced

    def test_cancelled_between_snapshot_and_start_never_runs_pipeline(self):
        job = MagicMock()
        job.run_prefix = "RACE-1"
        with patch.object(tools.JOB_MANAGER, "mark_started", return_value=False), \
             patch.object(video_pipeline, "execute_scenario_pipeline") as pipe:
            tools._execute_video_job_pipeline(job, {"run_prefix": "RACE-1"})
        pipe.assert_not_called()

    def test_cancel_running_job_interrupts_only_when_still_active(self):
        mgr = JobManager(maxlen=10)
        mgr.create_job("RUN-1", "s.json", {})
        self.assertTrue(mgr.mark_started("RUN-1"))
        with patch.object(comfy_client, "interrupt") as ci, \
             patch("core.a1111_client.interrupt") as ai:
            status, _ = mgr.cancel_or_remove_job("RUN-1")
        self.assertEqual(status, "cancelled")
        ci.assert_called_once()
        ai.assert_called_once()
        self.assertEqual(mgr.get_job("RUN-1").status, "cancelled")
        self.assertIsNone(mgr.get_queue_info()["active_job"])

        # A second cancel of the (now terminal) job purges it and must not touch the backends.
        with patch.object(comfy_client, "interrupt") as ci2:
            status2, _ = mgr.cancel_or_remove_job("RUN-1")
        self.assertEqual(status2, "removed")
        ci2.assert_not_called()


if __name__ == "__main__":
    unittest.main()
