#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for LoRA naming (sub-folders / extensions), the safetensors header cache and bounds,
and Wan bundle resolution edge cases.
"""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import discovery, lora_inspector
from core.generators.base import normalize_lora_name, get_lora_strength


def _write_safetensors(path: Path, header: dict, claimed_len=None, pad: int = 0):
    raw = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw) if claimed_len is None else claimed_len))
        f.write(raw)
        f.write(b"\0" * pad)


class TestLoraNames(unittest.TestCase):

    def test_normalize_lora_name(self):
        self.assertEqual(normalize_lora_name("hermione"), "hermione.safetensors")
        self.assertEqual(normalize_lora_name("chars/hermione"), "chars/hermione.safetensors")
        self.assertEqual(normalize_lora_name("chars\\hermione"), "chars/hermione.safetensors")
        self.assertEqual(normalize_lora_name("hermione.safetensors"), "hermione.safetensors")
        self.assertEqual(normalize_lora_name("old_style.pt"), "old_style.pt")
        self.assertEqual(normalize_lora_name("x.CKPT"), "x.CKPT")

    def test_get_lora_strength_tolerates_null(self):
        self.assertEqual(get_lora_strength({"name": "a"}, 0.8), 0.8)
        self.assertEqual(get_lora_strength({"name": "a", "strength": None}, 0.8), 0.8)
        self.assertEqual(get_lora_strength({"name": "a", "strength": 0.3}, 0.8), 0.3)
        self.assertEqual(get_lora_strength({"name": "a", "strength": 0}, 0.8), 0.0)

    def test_discovery_keeps_subfolders_and_non_safetensors_extensions(self):
        listed = ["chars\\pony_a.safetensors", "other/pony_a.safetensors", "pony_b.pt"]
        with patch("core.comfy_client.get_loras", return_value=listed):
            res = discovery.get_loras_for_model("sdxl-comfy", "ponyDiffusion.safetensors")
        names = [r["name"] for r in res]
        self.assertEqual(names, ["chars/pony_a", "other/pony_a", "pony_b.pt"])
        # every public name round-trips to the exact ComfyUI file
        self.assertEqual([normalize_lora_name(n) for n in names],
                         ["chars/pony_a.safetensors", "other/pony_a.safetensors", "pony_b.pt"])

    def test_too_long_regex_pattern_is_rejected(self):
        with patch("core.comfy_client.get_loras", return_value=[]):
            with self.assertRaises(ValueError):
                discovery.get_loras_for_model("sdxl-comfy", "m.safetensors", pattern="a" * 500)


class TestHeaderCacheAndBounds(unittest.TestCase):

    def setUp(self):
        lora_inspector.clear_cache()

    def tearDown(self):
        lora_inspector.clear_cache()

    def test_header_is_cached_and_cache_is_clearable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.safetensors"
            _write_safetensors(p, {"__metadata__": {"k": "v"}})
            self.assertEqual(lora_inspector.read_safetensors_header(str(p))["__metadata__"], {"k": "v"})
            self.assertEqual(len(lora_inspector._HEADER_CACHE), 1)

            # a second read must not touch the file again
            with patch("builtins.open", side_effect=AssertionError("file re-read despite cache")):
                self.assertEqual(lora_inspector.read_safetensors_header(str(p))["__metadata__"], {"k": "v"})

            lora_inspector.clear_cache()
            self.assertEqual(len(lora_inspector._HEADER_CACHE), 0)

    def test_replaced_file_is_not_served_from_stale_cache(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.safetensors"
            _write_safetensors(p, {"__metadata__": {"v": "1"}})
            lora_inspector.read_safetensors_header(str(p))
            _write_safetensors(p, {"__metadata__": {"v": "2-longer"}})
            self.assertEqual(lora_inspector.read_safetensors_header(str(p))["__metadata__"], {"v": "2-longer"})

    def test_header_longer_than_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.safetensors"
            _write_safetensors(p, {"a": 1}, claimed_len=10_000_000)
            self.assertEqual(lora_inspector.read_safetensors_header(str(p)), {})

    def test_cached_header_is_a_copy(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.safetensors"
            _write_safetensors(p, {"x": {"dtype": "F16", "shape": [1]}})
            h1 = lora_inspector.read_safetensors_header(str(p))
            h1["injected"] = True
            self.assertNotIn("injected", lora_inspector.read_safetensors_header(str(p)))

    def test_additional_trigger_keys_and_json_string(self):
        meta = {"modelspec.trigger_phrase": "mystyle, bold lines", "activation_text": json.dumps("single trigger")}
        triggers = lora_inspector.extract_triggers_from_metadata(meta)
        self.assertIn("mystyle", triggers)
        self.assertIn("bold lines", triggers)
        self.assertIn("single trigger", triggers)


class TestWanBundleResolution(unittest.TestCase):

    def test_case_is_preserved_when_deriving_counterpart(self):
        high, low = discovery.resolve_wan_model_bundle("wan_i2v_HIGH_noise_14B.safetensors", available_unets=[])
        # empty list = ComfyUI not queried: the pure derivation is returned
        self.assertEqual(high, "wan_i2v_HIGH_noise_14B.safetensors")
        self.assertEqual(low, "wan_i2v_LOW_noise_14B.safetensors")

    def test_missing_model_raises_when_comfyui_answered(self):
        installed = ["wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"]
        with patch("core.discovery._classify_comfy_model", return_value="wan"):
            with self.assertRaises(ValueError) as ctx:
                discovery.resolve_wan_model_bundle("wan2.2_i2v_typo_14B.safetensors", available_unets=installed)
        self.assertIn("not found", str(ctx.exception))

    def test_installed_bundle_still_resolves(self):
        installed = ["wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"]
        with patch("core.discovery._classify_comfy_model", return_value="wan"):
            res = discovery.resolve_wan_model_bundle("wan2.2_i2v_14B_fp8_scaled.safetensors", available_unets=installed)
        self.assertEqual(res, tuple(installed))


if __name__ == "__main__":
    unittest.main()
