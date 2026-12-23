#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The timing validator must use the same frame arithmetic as the runtime (latent quantization, chain prefix)."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import video_pipeline as vp


class FrameBudgetTests(unittest.TestCase):
    def test_first_block(self):
        b = vp.block_frame_budget(5.0, 0.0, 16, 4, is_first=True)
        self.assertEqual((b["k_core"], b["prefix_frames"], b["core_frames"], b["num_frames"]), (20, 0, 81, 81))

    def test_image_chain_prefix_is_one_frame(self):
        b = vp.block_frame_budget(5.0, 0.0, 16, 4, is_first=False)
        self.assertEqual((b["prefix_frames"], b["core_frames"], b["num_frames"]), (1, 80, 81))

    def test_latent_chain_prefix_matches_tail_latents(self):
        # 1.0s overlap at 16 fps, stride 4 -> 16 px -> ceil(15/4)+1 = 5 latents -> 17 pixel frames
        self.assertEqual(vp.tail_latent_count(1.0, 16, 4), 5)
        b = vp.block_frame_budget(5.0, 1.0, 16, 4, is_first=False)
        self.assertEqual((b["prefix_frames"], b["core_frames"], b["num_frames"]), (17, 80, 97))

    def test_no_tail_without_overlap(self):
        self.assertEqual(vp.tail_latent_count(0.0, 16, 4), 0)


class ValidatorMatchesRuntimeTests(unittest.TestCase):
    def _scenes(self, d1, ov, d2):
        return [{"scene_name": "S", "blocks": [{"name": "a", "duration": d1, "overlap": ov}, {"name": "b", "duration": d2}]}]

    def test_overlap_prefix_pushes_second_block_over_limit(self):
        # block 2: prefix 17 + core 80 = 97 frames -> allowed (limit 97)
        self.assertEqual(vp.collect_scenario_timing_errors(self._scenes(5.0, 1.0, 5.0), "wan-fast", 16), [])
        # block 2 at 5.25s: k=21 -> core 84, prefix 17 -> 101 frames -> rejected
        errs = vp.collect_scenario_timing_errors(self._scenes(5.0, 1.0, 5.25), "wan-fast", 16)
        self.assertEqual(len(errs), 1)
        self.assertIn("block #2", errs[0])

    def test_exact_limit_is_allowed(self):
        # 6.0s @16fps: k=24 -> core 97 == max_frames
        scenes = [{"scene_name": "S", "blocks": [{"name": "a", "duration": 6.0}]}]
        self.assertEqual(vp.collect_scenario_timing_errors(scenes, "wan-fast", 16), [])


if __name__ == "__main__":
    unittest.main()
