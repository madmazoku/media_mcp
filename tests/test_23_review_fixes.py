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


class CheckpointNameFallbackTests(unittest.TestCase):
    def test_bare_1_5_in_a_name_is_not_sd15(self):
        from core import lora_inspector as li
        self.assertEqual(li.detect_checkpoint_architecture("ace_step_1.5_turbo_aio.safetensors", default="unknown"), "unknown")

    def test_real_sd15_names_still_match(self):
        from core import lora_inspector as li
        for name in ("v1-5-pruned-emaonly.safetensors", "dreamshaper_sd15.safetensors", "model_sd_1_5.ckpt", "sd1.5-base.safetensors"):
            with self.subTest(name=name):
                self.assertEqual(li.detect_checkpoint_architecture(name, default="unknown"), "sd15")


class VideoOutputBuilderTests(unittest.TestCase):
    """Graph snapshot of the shared VFI / rescale / CreateVideo / SaveVideo tail."""

    def _build(self, **kw):
        gen = LtxVideoGenerator(name="ltx", settings={})
        wf = {}
        base = dict(width=832, height=448, fps=24, fps_mult=1, size_mult=1.0, final_fps=24, prefix_str="out")
        base.update(kw)
        gen._append_video_output(wf, ["vae_decode", 0], **base)
        return wf

    def test_plain_output_goes_straight_to_the_video_nodes(self):
        wf = self._build()
        self.assertEqual(list(wf), ["create_video", "save_video"])
        self.assertEqual(wf["create_video"], {"inputs": {"images": ["vae_decode", 0], "fps": 24}, "class_type": "CreateVideo"})
        self.assertEqual(wf["save_video"]["inputs"], {
            "video": ["create_video", 0], "filename_prefix": "out", "format": "mp4", "codec": "h264"})

    def test_interpolation_and_upscale_chain_in_order(self):
        wf = self._build(fps_mult=2, size_mult=2.0, final_fps=48)
        self.assertEqual(wf["vfi_core"]["inputs"]["frames"], ["vae_decode", 0])
        self.assertEqual(wf["vfi_core"]["inputs"]["multiplier"], 2)
        self.assertEqual(wf["scale_core"]["inputs"]["image"], ["vfi_core", 0])
        self.assertEqual((wf["scale_core"]["inputs"]["width"], wf["scale_core"]["inputs"]["height"]), (1664, 896))
        self.assertEqual(wf["create_video"]["inputs"], {"images": ["scale_core", 0], "fps": 48})

    def test_downscale_only_when_allowed(self):
        self.assertNotIn("scale_core", self._build(size_mult=0.5))
        wf = self._build(size_mult=0.5, allow_downscale=True, snap=lambda w, h: (int(w), int(h)))
        self.assertEqual((wf["scale_core"]["inputs"]["width"], wf["scale_core"]["inputs"]["height"]), (416, 224))


class ImageRequestValidationTests(unittest.TestCase):
    """generate_image keeps answering validation problems as structured errors after being split into helpers."""

    def _err(self, params):
        from core import image_engine
        ok, path, _, meta = image_engine.generate_image(params)
        self.assertFalse(ok)
        self.assertIsNone(path)
        return meta["error"]

    def test_missing_arguments(self):
        self.assertIn("'prompt'", self._err({"engine": "sdxl", "model": "m"}))
        self.assertIn("'engine'", self._err({"prompt": "x", "model": "m"}))
        self.assertIn("Unsupported image engine", self._err({"prompt": "x", "engine": "nope", "model": "m"}))
        self.assertIn("'model'", self._err({"prompt": "x", "engine": "sdxl"}))

    def test_fit_and_size_rules(self):
        base = {"prompt": "x", "engine": "sdxl", "model": "m"}
        self.assertIn("requires 'image_path'", self._err({**base, "fit": "crop"}))
        self.assertIn("Invalid fit mode", self._err({**base, "fit": "stretch", "image_path": "a.png"}))
        self.assertIn("both 'width' and 'height'", self._err({**base, "fit": "crop", "image_path": "a.png"}))
        self.assertIn("cannot be combined", self._err({**base, "image_path": "a.png", "width": 512}))
        self.assertIn("requires 'image_path'", self._err({**base, "mask_path": "m.png"}))

    def test_missing_source_image(self):
        err = self._err({"prompt": "x", "engine": "sdxl", "model": "m", "image_path": "definitely-missing-123.png"})
        self.assertIn("not found on disk", err)


class ComfyImageHelperTests(unittest.TestCase):
    def setUp(self):
        from core.generators.image_generators import BaseImageGenerator
        self.base = BaseImageGenerator

    def test_model_only_lora_chain_skips_disabled_entries(self):
        wf = {}
        model, clip = self.base._chain_loras(
            wf, [{"name": "a.safetensors", "strength": 0.5}, {"name": "none"}, {"name": "b.safetensors"}],
            ["1", 0], start_id=20,
        )
        self.assertEqual(sorted(wf), ["20", "21"])
        self.assertEqual(wf["20"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(wf["20"]["inputs"]["model"], ["1", 0])
        self.assertEqual(wf["21"]["inputs"]["model"], ["20", 0])
        self.assertEqual((model, clip), (["21", 0], None))

    def test_lora_chain_with_clip_patches_both(self):
        wf = {}
        model, clip = self.base._chain_loras(wf, [{"name": "a.safetensors", "strength": 0.4}], ["1", 0], start_id=20, clip=["1", 1])
        self.assertEqual(wf["20"]["class_type"], "LoraLoader")
        self.assertEqual(wf["20"]["inputs"]["clip"], ["1", 1])
        self.assertEqual(wf["20"]["inputs"]["strength_clip"], 0.4)
        self.assertEqual((model, clip), (["20", 0], ["20", 1]))

    def test_no_loras_leaves_graph_and_references_alone(self):
        wf = {}
        self.assertEqual(self.base._chain_loras(wf, None, ["1", 0], start_id=20), (["1", 0], None))
        self.assertEqual(wf, {})

    def test_missing_input_file_is_a_failure_result(self):
        from core.generators.image_generators import _GenerationFailure
        with self.assertRaises(_GenerationFailure):
            self.base._upload_input("definitely-missing.png", "run", "input", "Source image")

    def test_result_metadata_modes(self):
        from core.generators.base import ImageRequest
        meta = self.base._result_metadata(ImageRequest(prompt="x"), {})
        self.assertEqual(meta, {"mode": "txt2img"})
        meta = self.base._result_metadata(ImageRequest(prompt="x", image_path="a.png", mask_path="m.png", denoise=0.5, fit="crop"), {})
        self.assertEqual((meta["mode"], meta["denoise"], meta["mask_path"], meta["fit"]), ("inpaint", 0.5, "m.png", "crop"))


if __name__ == "__main__":
    unittest.main()
