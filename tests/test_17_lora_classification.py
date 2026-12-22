#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regression tests for LoRA / model classification: structure-first FLUX.1 vs FLUX.2 vs Krea 2 detection
(key layouts mirror real files) and token-bounded file-name heuristics.
"""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.generators.image_generators import (
    Flux1ImageGenerator as F1,
    Flux2ImageGenerator as F2,
    Krea2ImageGenerator as K2,
    SdxlComfyImageGenerator as SXC,
    SdxlImageGenerator as SX,
)


def _t(*shape):
    return {"dtype": "F16", "shape": list(shape)}


def _flux_header(hidden, n_double, n_single, rank=16):
    h = {}
    for i in range(n_double + 1):
        h[f"lora_unet_double_blocks_{i}_img_attn_qkv.lora_down.weight"] = _t(rank, hidden)
        h[f"lora_unet_double_blocks_{i}_img_attn_qkv.lora_up.weight"] = _t(hidden * 3, rank)
    for i in range(n_single + 1):
        h[f"lora_unet_single_blocks_{i}_linear1.lora_down.weight"] = _t(rank, hidden)
    return h


def _matches(cls, header=None, meta=None, filename="x.safetensors"):
    return cls.matches_lora(header=header, meta=meta, filename=filename)


class FluxFamilySignatureTests(unittest.TestCase):
    def test_flux1_full_block_range(self):
        h = _flux_header(3072, 18, 37)
        self.assertTrue(_matches(F1, h))
        self.assertFalse(_matches(F2, h))

    def test_klein_4b_small_range_is_flux2(self):
        h = _flux_header(3072, 4, 19)
        self.assertTrue(_matches(F2, h))
        self.assertFalse(_matches(F1, h))

    def test_klein_9b_and_dev_by_hidden_dim(self):
        for hidden, d, s in ((4096, 7, 23), (6144, 7, 47)):
            h = _flux_header(hidden, d, s)
            self.assertTrue(_matches(F2, h), hidden)
            self.assertFalse(_matches(F1, h), hidden)

    def test_stream_modulation_is_flux2(self):
        h = {"diffusion_model.double_stream_modulation_img.lin.lora_A.weight": _t(16, 6144),
             "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": _t(16, 6144)}
        self.assertTrue(_matches(F2, h))
        self.assertFalse(_matches(F1, h))


class Krea2LoraTests(unittest.TestCase):
    def test_kohya_comfy_lokr_and_diffusers_layouts(self):
        layouts = {
            "kohya": {"lora_unet_blocks_3_attn_wq.lora_down.weight": _t(16, 6144)},
            "comfy": {"diffusion_model.blocks.3.attn.gate.lora_A.weight": _t(16, 6144)},
            "comfy_txtfusion": {"diffusion_model.txtfusion.layers.0.lora_A.weight": _t(16, 2560)},
            "lokr": {"diffusion_model.blocks.3.attn.wq.lokr_w1": _t(8, 8)},
            "diffusers": {"transformer.text_fusion.blocks.0.lora_A.weight": _t(16, 2560)},
        }
        for name, h in layouts.items():
            self.assertTrue(_matches(K2, h), name)
            self.assertFalse(_matches(F1, h), name)
            self.assertFalse(_matches(F2, h), name)

    def test_flux_headers_are_not_krea(self):
        self.assertFalse(_matches(K2, _flux_header(3072, 18, 37)))

    def test_name_with_flux_word_is_still_krea(self):
        self.assertTrue(_matches(K2, None, filename="krea2-fluxstyle.safetensors"))
        self.assertTrue(_matches(K2, None, filename="krea2_wang.safetensors"))
        self.assertTrue(_matches(K2, None, meta={"ss_base_model_version": "krea2"}))

    def test_plain_flux_name_is_not_krea(self):
        self.assertFalse(_matches(K2, None, filename="Disney_Flux.safetensors"))


class StructureBeatsNameTests(unittest.TestCase):
    """Tensor evidence decides; the file name is only a fallback when the header has no verdict."""

    @staticmethod
    def _sdxl_header():
        return {
            "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight": _t(16, 768),
            "lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight": _t(16, 1280),
            "lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.lora_down.weight": _t(16, 640),
        }

    def test_sdxl_structure_with_flux_name_stays_sdxl(self):
        h = self._sdxl_header()
        self.assertTrue(_matches(SX, h, filename="FluxLook_XL.safetensors"))
        self.assertTrue(_matches(SXC, h, filename="wan_look_xl.safetensors"))
        self.assertFalse(_matches(F1, h, filename="FluxLook_XL.safetensors"))

    def test_flux_structure_with_xl_name_is_not_sdxl(self):
        h = _flux_header(3072, 18, 37)
        self.assertFalse(_matches(SX, h, filename="style_xl.safetensors"))
        self.assertFalse(_matches(SXC, h, filename="pony_style.safetensors"))
        self.assertTrue(_matches(F1, h, filename="style_xl.safetensors"))

    def test_flux1_structure_with_klein_name_is_flux1(self):
        self.assertTrue(_matches(F1, _flux_header(3072, 18, 37), filename="klein_style.safetensors"))

    def test_name_is_used_only_without_structural_verdict(self):
        self.assertTrue(_matches(SX, {}, filename="detail_xl_v2.safetensors"))
        self.assertFalse(_matches(F1, {}, filename="klein_style.safetensors"))


class TokenBoundedNameTests(unittest.TestCase):
    def test_xl_substring_false_positives(self):
        self.assertFalse(_matches(SX, None, filename="xlabs_flux_lora.safetensors"))
        self.assertTrue(_matches(SX, None, filename="detail_xl_v2.safetensors"))
        self.assertTrue(_matches(SX, None, filename="style-SDXL.safetensors"))

    def test_f_tags(self):
        self.assertFalse(_matches(F1, None, filename="model_f16.safetensors"))
        self.assertTrue(_matches(F1, None, filename="model_f1.safetensors"))

    def test_profile_key_tokens(self):
        self.assertEqual(K2.resolve_profile_key("krea2_raw.safetensors"), "raw")
        self.assertEqual(K2.resolve_profile_key("krea2-base-v1.safetensors"), "raw")
        self.assertEqual(K2.resolve_profile_key("krea2_turbo.safetensors"), "turbo")
        self.assertEqual(K2.resolve_profile_key("krea2_database.safetensors"), "turbo")
        self.assertEqual(K2.resolve_profile_key("krea2_strawberry.safetensors"), "turbo")


if __name__ == "__main__":
    unittest.main()
