#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Klein BASE (non-distilled) uses CFGGuider + 20 steps + empty negative (official Comfy-Org templates); distilled is unchanged."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.generators import create_image_generator, ImageRequest
from core.generators.image_generators import Flux2ImageGenerator as F2


def _graph(model, **kw):
    gen = create_image_generator("flux2", settings={})
    req = ImageRequest(prompt="a cat", model=model, width=1024, height=1024, run_prefix="20261222-120000-abcdef", **kw)
    with patch("core.discovery._locate_comfy_file", return_value=""), \
         patch("core.comfy_client.queue_prompt", return_value=(True, "pid")) as q, \
         patch("core.comfy_client.wait_for_prompt", return_value=(True, {"outputs": {"1011": {"images": [{"filename": "o.png"}]}}})), \
         patch("core.comfy_client.download_output_file", return_value=b"\x89PNG"):
        res = gen.generate(req)
    assert res.success, res.error
    return q.call_args[0][0], res


class KleinBaseTests(unittest.TestCase):
    def test_profile_keys(self):
        self.assertEqual(F2.resolve_profile_key("flux-2-klein-base-4b.safetensors"), "klein_4b_base")
        self.assertEqual(F2.resolve_profile_key("flux-2-klein-base-9b-fp8.safetensors"), "klein_9b_base")
        self.assertEqual(F2.resolve_profile_key("flux-2-klein-4b.safetensors"), "klein_4b")
        self.assertEqual(F2.resolve_profile_key("flux-2-klein-9b.safetensors"), "klein_9b")
        self.assertEqual(F2.resolve_profile_key("flux2_dev_fp8mixed.safetensors"), "dev")
        self.assertEqual(F2.resolve_profile_key("flux-2-klein-database-9b.safetensors"), "klein_9b")

    def test_base_workflow_uses_cfg_guider(self):
        # image_engine feeds the profile defaults (cfg 5) into ImageRequest.guidance; the dataclass default is 3.5
        comps = F2.resolve_components("flux-2-klein-base-4b.safetensors")
        self.assertEqual((comps["guidance"], comps["steps"]), (5.0, 20))
        wf, res = _graph("flux-2-klein-base-4b.safetensors", guidance=comps["guidance"])
        self.assertEqual(wf["1006"]["class_type"], "CFGGuider")
        self.assertEqual(wf["1006"]["inputs"]["cfg"], 5.0)
        self.assertEqual(wf["1006"]["inputs"]["positive"], ["1004", 0])
        self.assertEqual(wf["1006"]["inputs"]["negative"], ["1005", 0])
        self.assertEqual(wf["1005"]["inputs"]["text"], "")
        self.assertNotIn("1025", wf)
        self.assertEqual(wf["1024"]["inputs"]["steps"], 20)
        self.assertEqual(wf["1002"]["inputs"]["clip_name"], "qwen_3_4b.safetensors")

    def test_base_guidance_override_is_cfg(self):
        wf, _ = _graph("flux-2-klein-base-9b.safetensors", guidance=4.0, steps=30)
        self.assertEqual(wf["1006"]["inputs"]["cfg"], 4.0)
        self.assertEqual(wf["1024"]["inputs"]["steps"], 30)

    def test_uses_native_flux2_latent_node(self):
        for model in ("flux-2-klein-base-9b.safetensors", "flux-2-klein-9b.safetensors"):
            wf, _ = _graph(model)
            self.assertEqual(wf["1007"]["class_type"], "EmptyFlux2LatentImage", model)

    def test_distilled_workflow_unchanged(self):
        wf, _ = _graph("flux-2-klein-9b.safetensors")
        self.assertEqual(wf["1006"]["class_type"], "BasicGuider")
        self.assertEqual(wf["1025"]["class_type"], "FluxGuidance")
        self.assertNotIn("1005", wf)
        self.assertEqual(wf["1024"]["inputs"]["steps"], 4)


if __name__ == "__main__":
    unittest.main()
