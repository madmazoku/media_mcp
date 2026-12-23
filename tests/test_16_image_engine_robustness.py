#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regression tests for image_engine: aspect-ratio preserving native resolution, JSON-null tolerance,
structured errors for backend failures, POSIX path serialization, passive-crop output location.
"""

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PIL import Image

from core import config, image_engine
from core.generators import GenerationResult

_TMP = None
_SAVED_CFG = None


def setUpModule():
    global _TMP, _SAVED_CFG
    _SAVED_CFG = dict(config.cfg_json)
    _TMP = tempfile.TemporaryDirectory()
    root = Path(_TMP.name)
    (root / "ComfyUI" / "input").mkdir(parents=True)
    (root / "ComfyUI" / "output").mkdir(parents=True)
    config.load_config_dict({
        "output_dir": str(root / "media_mcp"),
        "comfy_dir": str(root / "ComfyUI"),
        "comfy_url": "http://127.0.0.1:8188",
        "sd_webui_url": "http://127.0.0.1:7860",
        "media_mcp_port": 7865,
    })


def tearDownModule():
    if _TMP is not None:
        _TMP.cleanup()
    config.cfg_json = {}
    if _SAVED_CFG:
        config.load_config_dict(_SAVED_CFG)


class TestNativeDimensions(unittest.TestCase):

    def test_aspect_ratio_is_preserved_within_grid_tolerance(self):
        cases = [(1, 1), (4, 3), (3, 2), (16, 9), (2, 1), (2.4, 1), (3, 1), (1, 2), (9, 16), (3, 4)]
        for engine, tol in (("flux2", 0.04), ("sdxl", 0.07)):
            for w, h in cases:
                nw, nh = image_engine.calculate_native_dimensions((int(w * 1000), int(h * 1000)), engine=engine)
                src_ar = w / h
                err = abs(nw / nh - src_ar) / src_ar
                self.assertLessEqual(err, tol, f"{engine} {w}:{h} -> {nw}x{nh} (AR error {err:.3f})")
                self.assertGreaterEqual(min(nw, nh), 512)
                self.assertLessEqual(max(nw, nh), 1536)

    def test_three_to_one_is_not_squashed(self):
        # used to become 1536x592 (2.59:1) because each axis was clamped independently
        self.assertEqual(image_engine.calculate_native_dimensions((1536, 512), engine="flux2"), (1536, 512))
        self.assertEqual(image_engine.calculate_native_dimensions((1536, 512), engine="sdxl"), (1536, 512))

    def test_grid_alignment_and_square(self):
        nw, nh = image_engine.calculate_native_dimensions((1000, 700), engine="sdxl")
        self.assertEqual((nw % 64, nh % 64), (0, 0))
        self.assertEqual(image_engine.calculate_native_dimensions((512, 512), engine="flux1"), (1024, 1024))


class TestGenerateImageRobustness(unittest.TestCase):

    def _fake_gen(self, tmp):
        def fake_generate(req):
            out = Path(tmp) / (req.custom_filename or "out.png")
            Image.new("RGB", (req.width, req.height), (10, 20, 30)).save(out)
            return GenerationResult(success=True, image_path=out.as_posix(), metadata={"seed": req.seed})
        return fake_generate

    def test_explicit_json_nulls_use_defaults(self):
        with tempfile.TemporaryDirectory() as tmp, patch("core.image_engine.create_image_generator") as factory:
            factory.return_value.generate.side_effect = self._fake_gen(tmp)
            ok, path, _, meta = image_engine.generate_image({
                "engine": "flux1", "model": "m.safetensors", "prompt": "p",
                "seed": None, "cfg": None, "guidance": None, "denoise": None,
                "width": None, "height": None, "steps": None,
            })
        self.assertTrue(ok, meta)
        self.assertEqual((meta["width"], meta["height"]), (1024, 1024))

    def test_backend_exception_becomes_structured_error(self):
        with patch("core.image_engine.create_image_generator") as factory:
            factory.return_value.generate.side_effect = RuntimeError("ComfyUI HTTP 500 on /view")
            ok, path, _, meta = image_engine.generate_image({
                "engine": "flux1", "model": "m.safetensors", "prompt": "p"})
        self.assertFalse(ok)
        self.assertIsNone(path)
        self.assertIn("HTTP 500", meta["error"])

    def test_keyframe_and_resolved_paths_are_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            kf = Path(tmp) / "kf.png"
            Image.new("RGB", (64, 64)).save(kf)
            ok, out_path, _, _ = image_engine.generate_anchor_frame({"keyframe_path": str(kf)})
        self.assertTrue(ok)
        self.assertNotIn("\\", out_path)

    def test_passive_crop_goes_to_images_dir_and_reports_engine_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.png"
            Image.new("RGB", (400, 300), (1, 2, 3)).save(src)
            ok, out_path, _, meta = image_engine.generate_image({
                "engine": "flux2", "model": "m.safetensors",
                "image_path": str(src), "fit": "crop", "width": 320, "height": 320,
            })
        self.assertTrue(ok, meta)
        self.assertTrue(meta.get("passive_crop"))
        self.assertEqual(meta["engine"], "flux2")
        self.assertEqual(meta["model"], "m.safetensors")
        self.assertEqual(Path(out_path).parent.as_posix(), Path(config.OUTPUT_IMG_DIR).resolve().as_posix())
        self.assertNotIn("\\", out_path)

    def test_passive_crop_write_failure_is_a_structured_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.png"
            Image.new("RGB", (400, 300)).save(src)
            blocker = Path(tmp) / "blocker"
            blocker.write_text("x")  # a file where a directory is needed
            ok, path, _, meta = image_engine.generate_image({
                "engine": "flux2", "model": "m.safetensors", "image_path": str(src), "fit": "crop",
                "width": 320, "height": 320, "custom_filename": str(blocker / "sub" / "out.png"),
            })
        self.assertFalse(ok)
        self.assertIsNone(path)
        self.assertIn("error", meta)


if __name__ == "__main__":
    unittest.main()
