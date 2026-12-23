#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LoRA <-> model compatibility from safetensors layer shapes (lora_compat) and its use in get_loras_for_model."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import discovery
from core.lora_compat import lora_fits_model


def t(*shape):
    return {"dtype": "F16", "shape": list(shape)}


def model_header(hidden, layers=4):
    h = {"__metadata__": {}}
    for i in range(layers):
        h[f"double_blocks.{i}.img_attn.qkv.weight"] = t(hidden * 3, hidden)
        h[f"double_blocks.{i}.img_attn.proj.weight"] = t(hidden, hidden)
        h[f"double_blocks.{i}.img_mlp.0.weight"] = t(hidden * 4, hidden)
    return h


def peft_lora(hidden, layers=4, rank=16, prefix="diffusion_model."):
    h = {}
    for i in range(layers):
        for mod, (o, n) in {"img_attn.qkv": (hidden * 3, hidden), "img_attn.proj": (hidden, hidden), "img_mlp.0": (hidden * 4, hidden)}.items():
            h[f"{prefix}double_blocks.{i}.{mod}.lora_A.weight"] = t(rank, n)
            h[f"{prefix}double_blocks.{i}.{mod}.lora_B.weight"] = t(o, rank)
    return h


def kohya_lora(hidden, layers=4, rank=16):
    h = {}
    for i in range(layers):
        for mod, (o, n) in {"img_attn_qkv": (hidden * 3, hidden), "img_attn_proj": (hidden, hidden), "img_mlp_0": (hidden * 4, hidden)}.items():
            h[f"lora_unet_double_blocks_{i}_{mod}.lora_down.weight"] = t(rank, n)
            h[f"lora_unet_double_blocks_{i}_{mod}.lora_up.weight"] = t(o, rank)
            h[f"lora_unet_double_blocks_{i}_{mod}.alpha"] = t()
    return h


class LayerShapeTests(unittest.TestCase):
    def test_same_hidden_size_fits_in_peft_and_kohya_layouts(self):
        m = model_header(3072)
        self.assertTrue(lora_fits_model(peft_lora(3072), m))
        self.assertTrue(lora_fits_model(kohya_lora(3072), m))

    def test_other_hidden_size_is_rejected(self):
        self.assertFalse(lora_fits_model(peft_lora(4096), model_header(3072)))
        self.assertFalse(lora_fits_model(kohya_lora(2048), model_header(3072)))

    def test_different_architecture_with_unknown_layer_names_is_rejected_by_dimensions(self):
        lora = {}
        for i in range(10):
            lora[f"diffusion_model.blocks.{i}.adaln.1.lora_A.weight"] = t(32, 2048)
            lora[f"diffusion_model.blocks.{i}.adaln.1.lora_B.weight"] = t(6144, 32)
        self.assertFalse(lora_fits_model(lora, model_header(3072)))

    def test_unrecognised_layout_is_undecided_not_rejected(self):
        lora = {f"some.odd.key.{i}": t(8, 8) for i in range(20)}
        self.assertIsNone(lora_fits_model(lora, model_header(3072)))
        self.assertIsNone(lora_fits_model({}, model_header(3072)))
        self.assertIsNone(lora_fits_model(peft_lora(3072), {}))

    def test_text_encoder_layers_are_ignored(self):
        lora = kohya_lora(3072)
        for i in range(5):
            lora[f"lora_te1_text_model_encoder_layers_{i}_mlp_fc1.lora_down.weight"] = t(16, 999)
            lora[f"lora_te1_text_model_encoder_layers_{i}_mlp_fc1.lora_up.weight"] = t(777, 16)
        self.assertTrue(lora_fits_model(lora, model_header(3072)))


class DiscoveryUsesModelTests(unittest.TestCase):
    def test_comfy_loras_are_filtered_by_the_concrete_model(self):
        loras = {"fits.safetensors": peft_lora(3072), "other_arch.safetensors": peft_lora(4096)}
        with patch.object(discovery.comfy_client, "get_loras", return_value=list(loras)), \
             patch.object(discovery, "_locate_comfy_file", side_effect=lambda n, d: n), \
             patch.object(discovery, "read_safetensors_header", side_effect=lambda p: loras.get(p) or model_header(3072)), \
             patch("core.generators.image_generators.Flux1ImageGenerator.matches_lora", return_value=True):
            names = [x["name"] for x in discovery.get_loras_for_model("flux1", "base.safetensors")]
        self.assertEqual(names, ["fits"])

    def test_without_a_readable_model_the_family_check_decides(self):
        loras = {"a.safetensors": peft_lora(3072), "b.safetensors": peft_lora(4096)}

        def locate(name, subdirs):
            return name if name in loras else ""

        with patch.object(discovery.comfy_client, "get_loras", return_value=list(loras)), \
             patch.object(discovery, "_locate_comfy_file", side_effect=locate), \
             patch.object(discovery, "read_safetensors_header", side_effect=lambda p: loras.get(p, {})), \
             patch("core.generators.image_generators.Flux1ImageGenerator.matches_lora", return_value=True):
            names = sorted(x["name"] for x in discovery.get_loras_for_model("flux1", "missing-model.safetensors"))
        self.assertEqual(names, ["a", "b"])


class SdxlSubfamilyTests(unittest.TestCase):
    def test_lora_subfamily_signals(self):
        from core.lora_compat import lora_sdxl_subfamily as sub
        self.assertEqual(sub({}, "Hermione_Pony_v2.safetensors"), "pony")
        self.assertEqual(sub({}, "Style_(Illustrious)_(AD).safetensors"), "illustrious")
        self.assertEqual(sub({}, "sauna_ilxl_v1.safetensors"), "illustrious")
        self.assertEqual(sub({"__metadata__": {"ss_tag_frequency": '{"x": {"score_9": 4}}'}}, "a.safetensors"), "pony")
        self.assertEqual(sub({"__metadata__": {"ss_sd_model_name": "illustriousXL_v01.safetensors"}}, "a.safetensors"), "illustrious")

    def test_content_beats_file_name(self):
        from core.lora_compat import lora_sdxl_subfamily as lsub, model_sdxl_subfamily as msub
        tags = {"__metadata__": {"ss_tag_frequency": '{"x": {"score_9": 4}}'}}
        self.assertEqual(lsub(tags, "Style_Illustrious.safetensors"), "pony")
        self.assertEqual(lsub({"__metadata__": {"ss_sd_model_name": "illustriousXL_v01.safetensors"}}, "pony_name.safetensors"), "illustrious")
        self.assertEqual(msub("pony\\x.safetensors", {"__metadata__": {"modelspec.title": "Illustrious XL"}}), "illustrious")
        self.assertEqual(msub("pony\\x.safetensors", {"__metadata__": {}}), "pony")

    def test_ponytail_is_not_pony_and_mixed_signals_are_unknown(self):
        from core.lora_compat import lora_sdxl_subfamily as sub
        self.assertIsNone(sub({}, "Deepthroat_PonytailHandle.safetensors"))
        self.assertIsNone(sub({}, "Norasuko_Style_for_PonyXL__Illustrious.safetensors"))
        self.assertIsNone(sub({}, "plain_character.safetensors"))

    def test_model_subfamily_from_folder_and_name(self):
        from core.lora_compat import model_sdxl_subfamily as sub
        self.assertEqual(sub("pony\\autismmixSDXL_autismmixPony.safetensors [821aa5537f]"), "pony")
        self.assertEqual(sub("illustrious\\waiIllustriousSDXL_v170.safetensors [f116b0c78f]"), "illustrious")
        self.assertIsNone(sub("sdxl\\JuggernautXL_Ragnarok_ByRunDiffusion.safetensors"))

    def test_conflict_only_when_both_known_and_different(self):
        from core.lora_compat import sdxl_subfamilies_conflict as c
        self.assertTrue(c("pony", "illustrious"))
        self.assertFalse(c("pony", "pony"))
        self.assertFalse(c(None, "pony"))
        self.assertFalse(c("pony", None))


class DiscoveryDropsOtherSdxlSubfamilyTests(unittest.TestCase):
    def test_pony_lora_hidden_for_illustrious_checkpoint(self):
        loras = [
            {"name": "ponyonly_pony", "path": "ponyonly_pony.safetensors"},
            {"name": "illu_ilxl", "path": "illu_ilxl.safetensors"},
            {"name": "generic", "path": "generic.safetensors"},
        ]
        with patch.object(discovery.a1111_client, "get_loras", return_value=loras), \
             patch.object(discovery.a1111_client, "get_models", return_value=[]), \
             patch.object(discovery.Path, "is_file", return_value=False):
            ill = {x["name"] for x in discovery.get_loras_for_model("sdxl", "illustrious\\wai.safetensors [abcdef12]")}
            pony = {x["name"] for x in discovery.get_loras_for_model("sdxl", "pony\\base.safetensors [abcdef12]")}
            plain = {x["name"] for x in discovery.get_loras_for_model("sdxl", "sdxl\\base.safetensors [abcdef12]")}
        self.assertNotIn("ponyonly_pony", ill)
        self.assertIn("illu_ilxl", ill)
        self.assertNotIn("illu_ilxl", pony)
        self.assertEqual({"ponyonly_pony", "illu_ilxl", "generic"} & plain, {"ponyonly_pony", "illu_ilxl", "generic"})
        self.assertIn("generic", ill | pony)


if __name__ == "__main__":
    unittest.main()
