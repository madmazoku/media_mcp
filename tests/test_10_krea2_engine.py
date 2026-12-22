#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Krea 2 (Turbo & Raw) image generator engine.
Validates factory registration, profile resolution, safetensors classification
isolation from FLUX.1 Krea Dev, workflow graph construction (ModelSamplingFlux,
ConditioningZeroOut vs CLIPTextEncode, LoraLoaderModelOnly, img2img/inpaint),
and JSON schema validation.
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
    ImageRequest,
    Krea2ImageGenerator,
    Flux1ImageGenerator,
    Flux2ImageGenerator,
    SdxlComfyImageGenerator,
    IMAGE_GENERATOR_REGISTRY,
)
from core import discovery, image_engine, lora_inspector, schema_validator


class TestKrea2Engine(unittest.TestCase):

    def test_factory_and_discovery_registration(self):
        """Verifies canonical registration and strategy attributes for krea2."""
        self.assertIn("krea2", IMAGE_GENERATOR_REGISTRY)
        self.assertIn("krea2", discovery.IMAGE_ENGINES)

        gen = create_image_generator("krea2")
        self.assertIsInstance(gen, Krea2ImageGenerator)
        self.assertEqual(gen.engine_id, "krea2")
        self.assertEqual(gen.family, "krea2")
        self.assertEqual(gen.service, "comfyui")
        self.assertEqual(gen.spatial_stride, 16)
        self.assertEqual(gen.default_cfg, 1.0)
        self.assertIsNone(gen.default_guidance)
        self.assertEqual(gen.default_steps, 8)
        self.assertEqual(gen.default_sampler, "euler")
        self.assertEqual(gen.default_scheduler, "simple")

        samplers = discovery.get_samplers_for_model("krea2", "krea2_turbo_fp8_scaled.safetensors")
        self.assertEqual(samplers, ["euler", "dpmpp_2m", "uni_pc"])

    def test_profile_resolution_turbo_vs_raw(self):
        """Verifies Turbo (8 steps, cfg 1.0) vs Raw (50 steps, cfg 3.5) profile selection."""
        turbo = Krea2ImageGenerator.resolve_components("krea2_turbo_fp8_scaled.safetensors")
        self.assertEqual(turbo["name"], "turbo")
        self.assertEqual(turbo["steps"], 8)
        self.assertEqual(turbo["cfg"], 1.0)
        self.assertEqual(turbo["clip_type"], "krea2")
        self.assertEqual(turbo["text_encoder"], "qwen3vl_4b_fp8_scaled.safetensors")
        self.assertEqual(turbo["vae"], "qwen_image_vae.safetensors")

        raw = Krea2ImageGenerator.resolve_components("krea2_raw_fp8_scaled.safetensors")
        self.assertEqual(raw["name"], "raw")
        self.assertEqual(raw["steps"], 50)
        self.assertEqual(raw["cfg"], 3.5)

    def test_model_and_lora_classification_isolation(self):
        """Verifies Krea 2 detection and strict isolation from flux1-krea-dev."""
        krea2_header = {
            "__metadata__": {},
            "txtfusion.projector.weight": {"dtype": "BF16", "shape": [1, 12]},
            "blocks.0.attn.wq.weight": {"dtype": "F8_E4M3", "shape": [6144, 6144]},
        }
        self.assertTrue(Krea2ImageGenerator.matches_model(krea2_header, "custom_model.safetensors"))
        self.assertFalse(Flux1ImageGenerator.matches_model(krea2_header, "custom_model.safetensors"))
        self.assertFalse(Flux2ImageGenerator.matches_model(krea2_header, "custom_model.safetensors"))
        self.assertFalse(SdxlComfyImageGenerator.matches_model(krea2_header, "custom_model.safetensors"))
        self.assertEqual(
            lora_inspector.detect_model_architecture_from_header(krea2_header, "custom_model.safetensors"),
            "krea2"
        )

        flux1_krea_header = {
            "__metadata__": {},
            "double_blocks.18.img_attn.qkv.weight": {"dtype": "F8_E4M3", "shape": [9216, 3072]},
            "txt_in.weight": {"dtype": "F8_E4M3", "shape": [3072, 4096]},
        }
        self.assertFalse(Krea2ImageGenerator.matches_model(flux1_krea_header, "flux1-krea-dev_fp8_scaled.safetensors"))
        self.assertTrue(Flux1ImageGenerator.matches_model(flux1_krea_header, "flux1-krea-dev_fp8_scaled.safetensors"))

        # Krea 2 LoRA with empty __metadata__
        krea2_lora_header = {
            "__metadata__": {},
            "transformer.img_in.lora_B.weight": {"dtype": "F32", "shape": [6144, 32]},
            "transformer.text_fusion.layerwise_blocks.0.attn.to_q.lora_A.weight": {"dtype": "F32", "shape": [32, 2560]},
        }
        self.assertTrue(Krea2ImageGenerator.matches_lora(header=krea2_lora_header, meta={}, filename="custom_style.safetensors"))
        self.assertFalse(Flux1ImageGenerator.matches_lora(header=krea2_lora_header, meta={}, filename="custom_style.safetensors"))
        self.assertFalse(Flux2ImageGenerator.matches_lora(header=krea2_lora_header, meta={}, filename="custom_style.safetensors"))
        self.assertFalse(SdxlComfyImageGenerator.matches_lora(header=krea2_lora_header, meta={}, filename="custom_style.safetensors"))

        # Krea 2 LoRA without text_fusion (only blocks.27 + 6144 img_in)
        krea2_blocks_only_lora = {
            "__metadata__": {},
            "transformer.img_in.lora_B.weight": {"dtype": "F32", "shape": [6144, 16]},
            "transformer.blocks.27.attn.to_q.lora_A.weight": {"dtype": "F32", "shape": [16, 6144]},
        }
        self.assertTrue(Krea2ImageGenerator.matches_lora(header=krea2_blocks_only_lora, meta={}, filename="blocks_only.safetensors"))

    def test_turbo_workflow_generation_and_lora_chaining(self):
        """Verifies Krea 2 Turbo workflow graph, ModelSamplingFlux, ConditioningZeroOut, and LoRA chaining."""
        gen = Krea2ImageGenerator(name="krea2")
        req = ImageRequest(
            prompt="cinematic portrait in soft golden light",
            model="krea2_turbo_fp8_scaled.safetensors",
            width=1024,
            height=1024,
            steps=8,
            cfg=1.0,
            sampler="euler",
            loras=[{"name": "krea2_darkbrush", "strength": 0.8}]
        )

        captured_wf = {}

        def mock_queue(wf):
            nonlocal captured_wf
            captured_wf = wf
            return True, "krea2_pid"

        def mock_wait(pid, timeout=600, progress_callback=None):
            return True, {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}

        with patch("core.comfy_client.queue_prompt", side_effect=mock_queue), \
             patch("core.comfy_client.wait_for_prompt", side_effect=mock_wait), \
             patch("core.comfy_client.download_output_file", return_value=b"fake_png"), \
             patch("core.discovery._locate_comfy_file", return_value=""):
            res = gen.generate(req)

        self.assertTrue(res.success)
        self.assertEqual(res.metadata["engine"], "krea2")
        self.assertEqual(res.metadata["profile"], "turbo")
        self.assertEqual(res.metadata["steps"], 8)
        self.assertEqual(res.metadata["cfg"], 1.0)

        self.assertEqual(captured_wf["1"]["class_type"], "UNETLoader")
        self.assertEqual(captured_wf["1"]["inputs"]["unet_name"], "krea2_turbo_fp8_scaled.safetensors")
        self.assertEqual(captured_wf["2"]["class_type"], "CLIPLoader")
        self.assertEqual(captured_wf["2"]["inputs"]["type"], "krea2")
        self.assertEqual(captured_wf["3"]["class_type"], "VAELoader")
        self.assertEqual(captured_wf["3"]["inputs"]["vae_name"], "qwen_image_vae.safetensors")
        self.assertEqual(captured_wf["5"]["class_type"], "ConditioningZeroOut")
        self.assertEqual(captured_wf["20"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(captured_wf["20"]["inputs"]["lora_name"], "krea2_darkbrush.safetensors")
        self.assertEqual(captured_wf["20"]["inputs"]["model"], ["1", 0])
        self.assertEqual(captured_wf["6"]["class_type"], "ModelSamplingFlux")
        self.assertEqual(captured_wf["6"]["inputs"]["model"], ["20", 0])
        self.assertEqual(captured_wf["6"]["inputs"]["base_shift"], 0.5)
        self.assertEqual(captured_wf["6"]["inputs"]["max_shift"], 1.15)
        self.assertEqual(captured_wf["7"]["class_type"], "KSampler")
        self.assertEqual(captured_wf["7"]["inputs"]["model"], ["6", 0])
        self.assertEqual(captured_wf["7"]["inputs"]["scheduler"], "simple")

    def test_raw_workflow_negative_prompt_and_inpaint(self):
        """Verifies Raw profile defaults, CLIPTextEncode for negative prompt, and inpaint graph."""
        gen = Krea2ImageGenerator(name="krea2")
        req = ImageRequest(
            prompt="oil painting of a stormy sea",
            negative_prompt="blurry, watermark",
            model="krea2_raw_fp8_scaled.safetensors",
            image_path="src.png",
            mask_path="mask.png",
            denoise=0.55,
            width=1280,
            height=720,
            steps=None,
            cfg=None,
        )

        captured_wf = {}

        def mock_queue(wf):
            nonlocal captured_wf
            captured_wf = wf
            return True, "krea2_raw_pid"

        def mock_wait(pid, timeout=600, progress_callback=None):
            return True, {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}

        with patch("pathlib.Path.is_file", return_value=True), \
             patch("core.comfy_client.upload_file_to_comfy", side_effect=["in.png", "mask.png"]), \
             patch("core.comfy_client.queue_prompt", side_effect=mock_queue), \
             patch("core.comfy_client.wait_for_prompt", side_effect=mock_wait), \
             patch("core.comfy_client.download_output_file", return_value=b"fake_png"), \
             patch("core.discovery._locate_comfy_file", return_value=""):
            res = gen.generate(req)

        self.assertTrue(res.success)
        self.assertEqual(res.metadata["profile"], "raw")
        self.assertEqual(res.metadata["mode"], "inpaint")
        self.assertEqual(res.metadata["steps"], 50)
        self.assertEqual(res.metadata["cfg"], 3.5)

        self.assertEqual(captured_wf["5"]["class_type"], "CLIPTextEncode")
        self.assertEqual(captured_wf["5"]["inputs"]["text"], "blurry, watermark")
        self.assertEqual(captured_wf["10"]["class_type"], "LoadImage")
        self.assertEqual(captured_wf["11"]["class_type"], "VAEEncode")
        self.assertEqual(captured_wf["12"]["class_type"], "LoadImageMask")
        self.assertEqual(captured_wf["14"]["class_type"], "SetLatentNoiseMask")
        self.assertEqual(captured_wf["7"]["inputs"]["latent_image"], ["14", 0])
        self.assertEqual(captured_wf["7"]["inputs"]["denoise"], 0.55)

    def test_schema_validations_and_image_engine_routing(self):
        """Verifies schema rules and unified image_engine routing for krea2."""
        valid_req = {
            "engine": "krea2",
            "model": "krea2_turbo_fp8_scaled.safetensors",
            "prompt": "test prompt",
            "negative_prompt": "blurry",
            "width": 1024,
            "height": 1024,
            "steps": 8,
            "cfg": 1.0,
        }
        schema_validator.validate_mcp_args("image_generate", valid_req)

        invalid_req = {
            "engine": "krea2",
            "model": "krea2_turbo_fp8_scaled.safetensors",
            "prompt": "test prompt",
            "guidance": 3.5,
        }
        with self.assertRaises(Exception):
            schema_validator.validate_mcp_args("image_generate", invalid_req)

        schema_validator.validate_mcp_args("media_get_models", {"type": "image", "engine": "krea2"})
        schema_validator.validate_mcp_args("media_get_samplers", {"engine": "krea2", "model": "krea2_turbo_fp8_scaled.safetensors"})
        schema_validator.validate_mcp_args("media_get_loras", {"engine": "krea2", "model": "krea2_turbo_fp8_scaled.safetensors"})

        mock_res = MagicMock()
        mock_res.success = True
        mock_res.image_path = "mock_krea2.png"
        mock_res.metadata = {"engine": "krea2", "seed": 123}

        with patch("core.image_engine.create_image_generator") as mock_create, \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("PIL.Image.open") as mock_open, \
             patch("builtins.open", unittest.mock.mock_open()):
            mock_inst = MagicMock()
            mock_inst.generate.return_value = mock_res
            mock_create.return_value = mock_inst
            mock_im = MagicMock()
            mock_im.size = (1024, 1024)
            mock_open.return_value.__enter__.return_value = mock_im

            success, _, _, meta = image_engine.generate_image({
                "engine": "krea2",
                "model": "krea2_turbo_fp8_scaled.safetensors",
                "prompt": "test prompt",
                "width": 1024,
                "height": 1024,
            })
            self.assertTrue(success)
            self.assertEqual(meta["engine"], "krea2")


if __name__ == "__main__":
    unittest.main()
