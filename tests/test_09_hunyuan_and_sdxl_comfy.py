#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for HunyuanVideo 1.5 and SDXL ComfyUI generators.
Validates workflow graph construction, parameter resolution, LoRA chaining,
temporal/spatial stride snapping, discovery trees, and schema validation.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.generators import (
    create_image_generator,
    create_video_generator,
    get_image_generator_class,
    get_video_generator_class,
    ImageRequest,
    VideoRequest,
    SdxlComfyImageGenerator,
    HunyuanVideoGenerator,
    IMAGE_GENERATOR_REGISTRY,
    VIDEO_GENERATOR_REGISTRY,
)
from core.generators.base import GenerationResult
from core import discovery, schema_validator


class TestHunyuanAndSdxlComfyGenerators(unittest.TestCase):

    def test_factory_registrations(self):
        """Verifies canonical registration in generator registries and factory creation."""
        self.assertIn("sdxl-comfy", IMAGE_GENERATOR_REGISTRY)
        self.assertIn("hunyuan", VIDEO_GENERATOR_REGISTRY)

        img_gen = create_image_generator("sdxl-comfy")
        self.assertIsInstance(img_gen, SdxlComfyImageGenerator)
        self.assertEqual(img_gen.engine_id, "sdxl-comfy")
        self.assertEqual(img_gen.family, "sdxl")
        self.assertEqual(img_gen.service, "comfyui")
        self.assertEqual(img_gen.spatial_stride, 64)

        vid_gen = create_video_generator("hunyuan")
        self.assertIsInstance(vid_gen, HunyuanVideoGenerator)
        self.assertEqual(vid_gen.engine_id, "hunyuan")
        self.assertEqual(vid_gen.family, "hunyuan")
        self.assertEqual(vid_gen.service, "comfyui")
        self.assertEqual(vid_gen.temporal_stride, 4)
        self.assertEqual(vid_gen.spatial_stride, 16)

    def test_sdxl_comfy_resolution_and_workflow(self):
        """Verifies SDXL ComfyUI workflow generation and LoRA chaining."""
        gen = SdxlComfyImageGenerator(name="sdxl-comfy")

        req = ImageRequest(
            prompt="anime warrior girl in cyberpunk city",
            negative_prompt="blurry, bad hands",
            model="sd_xl_base_1.0.safetensors",
            width=1000,   # Not multiple of 64 -> should snap to 960 or 1024
            height=1000,
            steps=28,
            cfg=6.5,
            sampler="Euler a",
            loras=[{"name": "test_style_lora", "strength": 0.75}]
        )

        captured_wf = {}

        def mock_queue(wf):
            nonlocal captured_wf
            captured_wf = wf
            return True, "test_prompt_id"

        def mock_wait(pid, timeout=600, progress_callback=None):
            return True, {
                "outputs": {
                    "9": {
                        "images": [{"filename": "out.png", "subfolder": "", "type": "output"}]
                    }
                }
            }

        with patch("core.comfy_client.queue_prompt", side_effect=mock_queue), \
             patch("core.comfy_client.wait_for_prompt", side_effect=mock_wait), \
             patch("core.comfy_client.download_output_file", return_value=b"fake_png"), \
             patch("core.discovery._locate_comfy_file", return_value=""):

            res = gen.generate(req)
            self.assertTrue(res.success)
            self.assertEqual(res.metadata["engine"], "sdxl-comfy")
            self.assertEqual(res.metadata["sampler"], "euler_ancestral")
            self.assertEqual(res.metadata["width"] % 64, 0)
            self.assertEqual(res.metadata["height"] % 64, 0)

            # Check workflow structure
            self.assertIn("1", captured_wf)
            self.assertEqual(captured_wf["1"]["class_type"], "CheckpointLoaderSimple")
            self.assertEqual(captured_wf["1"]["inputs"]["ckpt_name"], "sd_xl_base_1.0.safetensors")

            # Check LoRA loader node
            self.assertIn("20", captured_wf)
            self.assertEqual(captured_wf["20"]["class_type"], "LoraLoader")
            self.assertEqual(captured_wf["20"]["inputs"]["lora_name"], "test_style_lora.safetensors")
            self.assertEqual(captured_wf["20"]["inputs"]["strength_model"], 0.75)

            # Positive and negative prompt connected to LoRA clip
            self.assertEqual(captured_wf["2"]["inputs"]["clip"], ["20", 1])
            self.assertEqual(captured_wf["3"]["inputs"]["clip"], ["20", 1])

            # KSampler receives LoRA model
            self.assertEqual(captured_wf["7"]["inputs"]["model"], ["20", 0])
            self.assertEqual(captured_wf["7"]["inputs"]["sampler_name"], "euler_ancestral")
            self.assertEqual(captured_wf["7"]["inputs"]["steps"], 28)
            self.assertEqual(captured_wf["7"]["inputs"]["cfg"], 6.5)

    def test_hunyuan_stride_and_workflow(self):
        """Verifies HunyuanVideo 1.5 workflow, temporal 4k+1 snapping, and SigLIP conditioning."""
        gen = HunyuanVideoGenerator(name="hunyuan")

        # Frame snapping test: 80 frames -> snaps to 81 (4*20 + 1)
        req = VideoRequest(
            prompt="cinematic drone shot through mystical mountains",
            image_path="test_anchor.png",
            model="hunyuanvideo1.5_720p_i2v_fp16.safetensors",
            width=850,    # snap to 16 -> 848
            height=490,   # snap to 16 -> 480
            num_frames=80,
            fps=24,
            steps=35,
            cfg=6.0,
            save_tail=True,
            tail_frames=8,
            save_tail_image=True,
            loras=[{"name": "hunyuan_motion_lora", "strength": 0.8}]
        )

        captured_wf = {}

        def mock_queue(wf):
            nonlocal captured_wf
            captured_wf = wf
            return True, "test_hunyuan_pid"

        def mock_wait(pid, timeout=1800, progress_callback=None):
            return True, {
                "outputs": {
                    "save_video": {
                        "videos": [{"filename": "out.mp4", "subfolder": ""}]
                    }
                }
            }

        with patch("pathlib.Path.is_file", return_value=True), \
             patch("core.comfy_client.upload_file_to_comfy", return_value="uploaded_anchor.png"), \
             patch("core.comfy_client.queue_prompt", side_effect=mock_queue), \
             patch("core.comfy_client.wait_for_prompt", side_effect=mock_wait), \
             patch("core.comfy_client.find_comfy_output_file", return_value=""), \
             patch("core.comfy_client.download_output_file", return_value=b"fake_mp4"), \
             patch("core.discovery._locate_comfy_file", return_value=""):

            res = gen.generate(req)
            self.assertTrue(res.success)

            # Node checks
            self.assertEqual(captured_wf["unet_loader"]["class_type"], "UNETLoader")
            self.assertEqual(captured_wf["clip_loader"]["class_type"], "DualCLIPLoader")
            self.assertEqual(captured_wf["clip_loader"]["inputs"]["type"], "hunyuan_video_15")
            self.assertEqual(captured_wf["clip_vision_loader"]["class_type"], "CLIPVisionLoader")
            self.assertEqual(captured_wf["clip_vision_encode"]["class_type"], "CLIPVisionEncode")

            # HunyuanVideo15ImageToVideo conditioning
            i2v = captured_wf["hunyuan_i2v"]
            self.assertEqual(i2v["class_type"], "HunyuanVideo15ImageToVideo")
            self.assertEqual(i2v["inputs"]["length"], 81)  # 4 * 20 + 1
            self.assertEqual(i2v["inputs"]["width"] % 16, 0)
            self.assertEqual(i2v["inputs"]["height"] % 16, 0)

            # LoRA chaining
            self.assertIn("lora_1", captured_wf)
            self.assertEqual(captured_wf["lora_1"]["class_type"], "LoraLoaderModelOnly")

            # Model sampling shift = 7.0
            self.assertEqual(captured_wf["model_sampling"]["inputs"]["shift"], 7.0)

            # Tail latent and tail image nodes
            self.assertIn("cut_tail_latent", captured_wf)
            self.assertEqual(captured_wf["cut_tail_latent"]["inputs"]["amount"], 8)
            self.assertIn("save_tail_latent", captured_wf)
            self.assertIn("slice_tail_image", captured_wf)
            self.assertEqual(captured_wf["slice_tail_image"]["inputs"]["batch_index"], 80) # 81 - 1
            self.assertIn("save_tail_image", captured_wf)

    def test_hunyuan_post_processing_multipliers(self):
        """Verifies RIFE VFI and ImageScale wiring (input name 'image') for Hunyuan multipliers."""
        gen = HunyuanVideoGenerator(name="hunyuan")
        req = VideoRequest(
            prompt="slow pan across a valley",
            image_path="test_anchor.png",
            model="hunyuanvideo1.5_720p_i2v_fp16.safetensors",
            width=848,
            height=480,
            num_frames=81,
            fps=24,
            fps_multiplier=2,
            size_multiplier=1.5,
        )

        captured_wf = {}

        def mock_queue(wf):
            nonlocal captured_wf
            captured_wf = wf
            return True, "test_hunyuan_post_pid"

        def mock_wait(pid, timeout=1800, progress_callback=None):
            return True, {"outputs": {"save_video": {"videos": [{"filename": "out.mp4", "subfolder": ""}]}}}

        with patch("pathlib.Path.is_file", return_value=True), \
             patch("core.comfy_client.upload_file_to_comfy", return_value="uploaded_anchor.png"), \
             patch("core.comfy_client.queue_prompt", side_effect=mock_queue), \
             patch("core.comfy_client.wait_for_prompt", side_effect=mock_wait), \
             patch("core.comfy_client.find_comfy_output_file", return_value=""), \
             patch("core.comfy_client.download_output_file", return_value=b"fake_mp4"), \
             patch("core.discovery._locate_comfy_file", return_value=""):
            res = gen.generate(req)

        self.assertTrue(res.success)
        self.assertEqual(captured_wf["vfi_core"]["class_type"], "RIFE VFI")
        self.assertEqual(captured_wf["vfi_core"]["inputs"]["frames"], ["vae_decode", 0])
        self.assertEqual(captured_wf["vfi_core"]["inputs"]["multiplier"], 2)
        scale = captured_wf["scale_core"]
        self.assertEqual(scale["class_type"], "ImageScale")
        self.assertIn("image", scale["inputs"])
        self.assertNotIn("images", scale["inputs"])
        self.assertEqual(scale["inputs"]["image"], ["vfi_core", 0])
        self.assertEqual(captured_wf["create_video"]["inputs"]["images"], ["scale_core", 0])
        self.assertEqual(captured_wf["create_video"]["inputs"]["fps"], 48)

    def test_hunyuan_core_slice_for_tail_image_chaining(self):
        """Block 2+ drops the repeated first frame: ImageFromBatch(start=prefix_frames, length=core_frames) before post-processing."""
        gen = HunyuanVideoGenerator(name="hunyuan")
        req = VideoRequest(
            prompt="continue the pan", image_path="tail.png", model="hunyuanvideo1.5_720p_i2v_fp16.safetensors",
            width=848, height=480, num_frames=81, core_frames=80, prefix_frames=1, fps=24, fps_multiplier=2,
        )
        captured = {}

        def mock_queue(wf):
            captured.update(wf)
            return True, "pid"

        def mock_wait(pid, timeout=1800, progress_callback=None):
            return True, {"outputs": {"save_video": {"videos": [{"filename": "out.mp4", "subfolder": ""}]}}}

        with patch("pathlib.Path.is_file", return_value=True), \
             patch("core.comfy_client.upload_file_to_comfy", return_value="up.png"), \
             patch("core.comfy_client.queue_prompt", side_effect=mock_queue), \
             patch("core.comfy_client.wait_for_prompt", side_effect=mock_wait), \
             patch("core.comfy_client.find_comfy_output_file", return_value=""), \
             patch("core.comfy_client.download_output_file", return_value=b"x"), \
             patch("core.discovery._locate_comfy_file", return_value=""):
            res = gen.generate(req)
        self.assertTrue(res.success)
        sl = captured["slice_core"]
        self.assertEqual((sl["inputs"]["batch_index"], sl["inputs"]["length"]), (1, 80))
        self.assertEqual(captured["vfi_core"]["inputs"]["frames"], ["slice_core", 0])

    def test_hunyuan_missing_prefix_latent_is_refused(self):
        gen = HunyuanVideoGenerator(name="hunyuan")
        req = VideoRequest(prompt="x", image_path="a.png", prefix_latent_path="missing.latent")
        res = gen.generate(req)
        self.assertFalse(res.success)
        self.assertIn("Prefix latent file not found", res.error)

    def test_hunyuan_bad_request_does_not_touch_the_disk(self):
        gen = HunyuanVideoGenerator(name="hunyuan")
        with patch("core.discovery._locate_comfy_file") as locate, \
             patch("core.lora_inspector.read_safetensors_header") as read_header:
            res = gen.generate(VideoRequest(prompt="x", image_path="missing.png"))
        self.assertFalse(res.success)
        self.assertIn("Anchor image is required", res.error)
        locate.assert_not_called()
        read_header.assert_not_called()

    def test_hunyuan_latent_prefix_workflow(self):
        gen = HunyuanVideoGenerator(name="hunyuan")
        req = VideoRequest(
            prompt="x", image_path=None, prefix_latent_path="p.latent", prefix_frames=21, core_frames=96,
            num_frames=117, save_tail=True, tail_frames=3, width=848, height=480, fps=24, model="hy.safetensors",
        )
        captured = {}

        def fake_exec(wf, **kwargs):
            captured["wf"] = wf
            captured["kwargs"] = kwargs
            return GenerationResult(success=True, file_path="out.mp4")

        with patch("pathlib.Path.is_file", return_value=True), \
             patch("core.comfy_client.upload_file_to_comfy", return_value="p.latent"), \
             patch("core.discovery._locate_comfy_file", return_value=""), \
             patch.object(gen, "_execute_comfy_workflow", side_effect=fake_exec):
            res = gen.generate(req)
        self.assertTrue(res.success)
        wf = captured["wf"]
        self.assertNotIn("start_image", wf["hunyuan_i2v"]["inputs"])
        self.assertNotIn("load_image", wf)
        self.assertEqual(wf["hunyuan_latent_prefix"]["class_type"], "HunyuanLatentPrefixToVideo")
        self.assertEqual(wf["hunyuan_latent_prefix"]["inputs"]["latent"], ["hunyuan_i2v", 2])
        self.assertEqual(wf["sampler"]["inputs"]["positive"], ["hunyuan_latent_prefix", 0])
        self.assertEqual(wf["sampler"]["inputs"]["latent_image"], ["hunyuan_latent_prefix", 2])
        self.assertEqual(wf["hunyuan_prefix_lock"]["class_type"], "WanLatentPrefixLock")
        self.assertEqual(wf["hunyuan_prefix_lock"]["inputs"]["model"], ["model_sampling", 0])
        self.assertEqual(wf["sampler"]["inputs"]["model"], ["hunyuan_prefix_lock", 0])
        self.assertEqual(wf["hunyuan_prefix_restore"]["class_type"], "WanLatentPrefixRestore")
        self.assertEqual(wf["hunyuan_prefix_restore"]["inputs"]["prefix_latent"], ["load_prefix_latent", 0])
        self.assertEqual(wf["vae_decode"]["inputs"]["samples"], ["hunyuan_prefix_restore", 0])
        self.assertEqual(wf["cut_tail_latent"]["inputs"]["samples"], ["hunyuan_prefix_restore", 0])
        self.assertEqual(wf["slice_core"]["inputs"]["batch_index"], 21)

    def test_pipeline_flags_and_validator_latent_overlap_for_hunyuan(self):
        from core import video_pipeline as vp
        from core.generators.video_generators import WanFastVideoGenerator
        self.assertTrue(HunyuanVideoGenerator.supports_latent_prefix)
        self.assertTrue(WanFastVideoGenerator.supports_latent_prefix)
        scenes = [{"scene_name": "S", "blocks": [{"name": "a", "duration": 4.0, "overlap": 1.0}, {"name": "b", "duration": 4.0}]}]
        # hunyuan @24fps: block 2 = 21-frame latent prefix + 96 core = 117 <= 129
        self.assertEqual(vp.collect_scenario_timing_errors(scenes, "hunyuan", 24), [])
        scenes[0]["blocks"][1]["duration"] = 5.0  # 21 + 120 = 141 > 129
        self.assertTrue(vp.collect_scenario_timing_errors(scenes, "hunyuan", 24))

    def test_schema_validations(self):
        """Verifies schema validation for both new engines."""
        # Valid sdxl-comfy payload
        valid_img = {
            "engine": "sdxl-comfy",
            "model": "sd_xl_base_1.0.safetensors",
            "prompt": "test prompt",
            "negative_prompt": "blurry",
            "width": 1024,
            "height": 1024,
            "steps": 30,
            "cfg": 7.0
        }
        schema_validator.validate_mcp_args("image_generate", valid_img)

        # Valid hunyuan scenario payload
        valid_vid = {
            "video": {
                "engine": "hunyuan",
                "model": "hunyuanvideo1.5_720p_i2v_fp16.safetensors",
                "prompt": "drone pan"
            },
            "scenes": [
                {
                    "anchor_image": {
                        "image_path": "test.png"
                    },
                    "blocks": [
                        {
                            "prompt": "motion",
                            "duration": 4.0
                        }
                    ]
                }
            ]
        }
        schema_validator.validate_mcp_args("video_generate", valid_vid)

    def test_image_engine_sdxl_comfy(self):
        """Verifies that unified image_engine.generate_image accepts and routes sdxl-comfy."""
        from core import image_engine

        mock_gen_result = MagicMock()
        mock_gen_result.success = True
        mock_gen_result.image_path = "mock_output.png"
        mock_gen_result.metadata = {"engine": "sdxl-comfy", "seed": 42}

        import tempfile
        tmp_workflows = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_workflows.cleanup)
        # the spec file must land in the (temporary) workflows dir, never next to the mocked image in the cwd
        with patch("core.image_engine.create_image_generator") as mock_create, \
             patch("core.config.WORKFLOWS_DIR", tmp_workflows.name), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("PIL.Image.open") as mock_open:
            mock_gen_instance = MagicMock()
            mock_gen_instance.generate.return_value = mock_gen_result
            mock_create.return_value = mock_gen_instance

            mock_im = MagicMock()
            mock_im.size = (1024, 1024)
            mock_open.return_value.__enter__.return_value = mock_im

            success, path, _, meta = image_engine.generate_image({
                "engine": "sdxl-comfy",
                "model": "sd_xl_base_1.0.safetensors",
                "prompt": "test prompt",
                "width": 1024,
                "height": 1024
            })
            self.assertTrue(success)
            self.assertEqual(meta["engine"], "sdxl-comfy")
            mock_create.assert_called_with("sdxl-comfy", settings=mock_create.call_args[1]["settings"])


if __name__ == "__main__":
    unittest.main()
