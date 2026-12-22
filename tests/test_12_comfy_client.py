#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for ComfyUI client cancellation semantics and the video disk-fallback guard.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import comfy_client
from core.generators import HunyuanVideoGenerator


class TestMakeRequestEmptyBody(unittest.TestCase):

    def test_empty_200_body_returns_empty_dict(self):
        resp = MagicMock()
        resp.content = b""
        resp.raise_for_status.return_value = None
        sess = MagicMock()
        sess.post.return_value = resp
        with patch.object(comfy_client, "get_session", return_value=sess), \
             patch.object(comfy_client, "_format_url", return_value="http://x/interrupt"):
            self.assertEqual(comfy_client.make_request("/interrupt", data={}, method="POST"), {})
        resp.json.assert_not_called()

    def test_interrupt_reports_success_on_empty_body(self):
        try:
            with patch.object(comfy_client, "make_request", return_value={}):
                self.assertTrue(comfy_client.interrupt())
        finally:
            comfy_client.reset_interrupt()


class TestCancelPrompt(unittest.TestCase):

    def test_cancel_prompt_is_targeted(self):
        calls = []

        def fake_request(endpoint, data=None, method="GET", raw=False, timeout=30):
            calls.append((endpoint, data, method))
            return {}

        with patch.object(comfy_client, "make_request", side_effect=fake_request):
            comfy_client.cancel_prompt("pid-123")

        self.assertIn(("/interrupt", {"prompt_id": "pid-123"}, "POST"), calls)
        self.assertIn(("/queue", {"delete": ["pid-123"]}, "POST"), calls)

    def test_wait_for_prompt_cancels_own_prompt_when_interrupted(self):
        comfy_client._INTERRUPT_FLAG = True
        try:
            with patch.object(comfy_client, "cancel_prompt") as cancel:
                ok, info = comfy_client.wait_for_prompt("pid-abc", timeout=5)
            self.assertFalse(ok)
            self.assertTrue(info.get("interrupted"))
            self.assertTrue(info.get("abandoned"))
            cancel.assert_called_once_with("pid-abc")
        finally:
            comfy_client.reset_interrupt()

    def test_wait_for_prompt_does_not_cancel_on_success(self):
        hist = {"pid-ok": {"status": {"completed": True}, "outputs": {"9": {}}}}
        with patch.object(comfy_client, "make_request", return_value=hist), \
             patch.object(comfy_client, "cancel_prompt") as cancel:
            ok, info = comfy_client.wait_for_prompt("pid-ok", timeout=5)
        self.assertTrue(ok)
        cancel.assert_not_called()


class TestExecErrorFormatting(unittest.TestCase):

    def test_execution_error_message_is_flattened_to_string(self):
        status = {"messages": [["execution_start", {}], ["execution_error", {
            "node_type": "KSampler", "node_id": "7", "exception_message": "CUDA out of memory"}]]}
        msg = comfy_client._format_exec_error(status)
        self.assertIsInstance(msg, str)
        self.assertIn("KSampler", msg)
        self.assertIn("CUDA out of memory", msg)


class TestVideoDiskFallbackGuard(unittest.TestCase):

    def _run(self, wait_result, found_file):
        gen = HunyuanVideoGenerator(name="hunyuan")
        with patch("core.comfy_client.queue_prompt", return_value=(True, "pid")), \
             patch("core.comfy_client.wait_for_prompt", return_value=wait_result), \
             patch.object(HunyuanVideoGenerator, "_locate_direct_output", return_value=found_file), \
             patch.object(HunyuanVideoGenerator, "_is_output_stable", return_value=True), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("core.comfy_client.find_comfy_output_file", return_value=None), \
             patch("shutil.copy2"):
            return gen._execute_comfy_workflow(wf={}, prefix_str="20250101-000000-abcdef", out_video_name="x.mp4")

    def test_interrupted_prompt_never_accepts_partial_file(self):
        res = self._run((False, {"error": "Execution interrupted by user request", "interrupted": True, "abandoned": True}),
                        "/out/20250101-000000-abcdef-partial.mp4")
        self.assertFalse(res.success)
        self.assertIn("interrupted", res.error)

    def test_timeout_never_accepts_partial_file(self):
        res = self._run((False, {"error": "Execution timeout after 1800s", "abandoned": True}),
                        "/out/20250101-000000-abcdef-partial.mp4")
        self.assertFalse(res.success)

    def test_unresponsive_loop_accepts_finished_file(self):
        res = self._run((False, {"error": "ComfyUI HTTP event loop remained unresponsive", "unresponsive": True}),
                        "/out/20250101-000000-abcdef-final.mp4")
        self.assertTrue(res.success)


if __name__ == "__main__":
    unittest.main()
