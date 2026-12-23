#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small regression tests for review fixes that have no better home."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.generators import LtxVideoGenerator


class LegacyLtxSettingsTests(unittest.TestCase):
    def test_old_text_encoder_proj_key_is_still_honoured(self):
        comps = LtxVideoGenerator.resolve_components("", settings={"text_encoder_proj": "my-proj.safetensors"})
        self.assertEqual(comps["text_encoder_projection"], "my-proj.safetensors")

    def test_new_key_wins_over_the_old_spelling(self):
        comps = LtxVideoGenerator.resolve_components(
            "", settings={"text_encoder_proj": "old.safetensors", "text_encoder_projection": "new.safetensors"}
        )
        self.assertEqual(comps["text_encoder_projection"], "new.safetensors")


class SizeAdjustmentWarningTests(unittest.TestCase):
    def test_ltx_rounds_to_64_and_says_so(self):
        from core import video_pipeline as vp
        msg = vp.size_adjustment_warning("ltx", 832, 480)
        self.assertIn("832x448", msg)
        self.assertIn("multiple of 64", msg)

    def test_exact_sizes_produce_no_warning(self):
        from core import video_pipeline as vp
        self.assertIsNone(vp.size_adjustment_warning("ltx", 1280, 704))
        self.assertIsNone(vp.size_adjustment_warning("wan-fast", 832, 480))
        self.assertIsNone(vp.size_adjustment_warning("hunyuan", 848, 480))

    def test_unknown_engine_is_silent(self):
        from core import video_pipeline as vp
        self.assertIsNone(vp.size_adjustment_warning("no-such-engine", 833, 481))


class FrameBudgetTests(unittest.TestCase):
    def test_modes_match_the_documented_arithmetic(self):
        from core import video_pipeline as vp
        # stride 4, 24 fps, 2 s block -> 12 core latents
        self.assertEqual(vp.frame_budget("start", 2.0, 24, 4),
                         {"k_core": 12, "prefix_frames": 0, "core_frames": 49, "num_frames": 49})
        self.assertEqual(vp.frame_budget("image", 2.0, 24, 4),
                         {"k_core": 12, "prefix_frames": 1, "core_frames": 48, "num_frames": 49})
        # 3 prefix latents -> (3 - 1) * 4 + 1 = 9 prefix frames
        self.assertEqual(vp.frame_budget("latent", 2.0, 24, 4, prefix_latents=3),
                         {"k_core": 12, "prefix_frames": 9, "core_frames": 48, "num_frames": 57})

    def test_validator_budget_is_built_on_the_same_function(self):
        from core import video_pipeline as vp
        for overlap in (0.0, 0.5, 1.0, 2.0):
            planned = vp.block_frame_budget(3.0, overlap, 24, 4, is_first=False)
            mode = "latent" if overlap > 0 else "image"
            direct = vp.frame_budget(mode, 3.0, 24, 4, vp.tail_latent_count(overlap, 24, 4))
            self.assertEqual(planned, direct)
        self.assertEqual(vp.block_frame_budget(3.0, 1.0, 24, 4, is_first=True), vp.frame_budget("start", 3.0, 24, 4))

    def test_unknown_mode_is_rejected(self):
        from core import video_pipeline as vp
        with self.assertRaises(ValueError):
            vp.frame_budget("nope", 1.0, 24, 4)


if __name__ == "__main__":
    unittest.main()
