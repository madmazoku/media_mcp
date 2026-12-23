#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small regression tests for review fixes that have no better home."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.generators import LtxVideoGenerator, WanFastVideoGenerator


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


class ComponentDefaultsTests(unittest.TestCase):
    """Values moved out of the code into resolve_components() must keep their old defaults and stay overridable."""

    LEGACY_UNET = [
        ("", "ltx-2.3-22b-dev-fp8.safetensors"),
        ("ltx", "ltx-2.3-22b-dev-fp8.safetensors"),
        ("bf16", "ltx-2.3-22b-dev.safetensors"),
        ("LTX-BF16", "ltx-2.3-22b-dev.safetensors"),
        ("custom.safetensors", "custom.safetensors"),
        ("my-bf16.safetensors", "my-bf16.safetensors"),
        ("sulphur", "sulphur_dev_model_fp8mixed.safetensors"),
        ("sulfur", "sulphur_dev_model_fp8mixed.safetensors"),
        ("sulphur-bf16", "sulphur_dev_bf16_model.safetensors"),
        ("sulphur_x.safetensors", "sulphur_x.safetensors"),
        ("sulphur_bf16.safetensors", "sulphur_bf16.safetensors"),
    ]

    def test_ltx_unet_aliases_resolve_as_before(self):
        comps = LtxVideoGenerator.resolve_components("")
        for given, expected in self.LEGACY_UNET:
            with self.subTest(given=given):
                self.assertEqual(LtxVideoGenerator.resolve_unet_name(given, comps), expected)

    def test_ltx_unet_file_names_can_be_overridden(self):
        comps = LtxVideoGenerator.resolve_components("", settings={"unet_fp8": "mine-fp8.safetensors"})
        self.assertEqual(LtxVideoGenerator.resolve_unet_name("ltx", comps), "mine-fp8.safetensors")
        self.assertEqual(LtxVideoGenerator.resolve_unet_name("bf16", comps), "ltx-2.3-22b-dev.safetensors")

    def test_wan_defaults_are_unchanged(self):
        comps = WanFastVideoGenerator.resolve_components("")
        self.assertEqual(comps["shift"], 5.0)
        self.assertEqual(comps["fast_lora_high"], "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors")
        self.assertEqual(comps["fast_lora_low"], "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors")
        self.assertEqual(comps["fast_lora_strength"], 1.0)

    def test_wan_values_can_be_overridden(self):
        comps = WanFastVideoGenerator.resolve_components(
            "", settings={"shift": 8, "fast_lora_high": "h.safetensors", "fast_lora_strength": 0.5}
        )
        self.assertEqual(comps["shift"], 8)
        self.assertEqual(comps["fast_lora_high"], "h.safetensors")
        self.assertEqual(comps["fast_lora_strength"], 0.5)


if __name__ == "__main__":
    unittest.main()
