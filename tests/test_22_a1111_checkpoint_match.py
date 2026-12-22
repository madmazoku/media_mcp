#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1111 checkpoint switching compares names exactly (never by substring)."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import a1111_client


class CheckpointMatchTests(unittest.TestCase):
    def test_substring_is_not_a_match(self):
        self.assertFalse(a1111_client.is_same_checkpoint("pony", "ponyRealism_v2.safetensors [abc12345]"))
        self.assertFalse(a1111_client.is_same_checkpoint("waiIllustriousSDXL_v17", "waiIllustriousSDXL_v170.safetensors [1a2b3c4d]"))

    def test_exact_names_match_regardless_of_hash_extension_and_case(self):
        self.assertTrue(a1111_client.is_same_checkpoint("ponyRealism_v2.safetensors", "ponyRealism_v2.safetensors [abc12345]"))
        self.assertTrue(a1111_client.is_same_checkpoint("ponyrealism_v2", "ponyRealism_v2.safetensors [abc12345]"))
        self.assertTrue(a1111_client.is_same_checkpoint("illustrious\\wai.safetensors", "illustrious/wai.safetensors [deadbeef]"))

    def test_missing_values_never_match(self):
        self.assertFalse(a1111_client.is_same_checkpoint("", "x.safetensors"))
        self.assertFalse(a1111_client.is_same_checkpoint("x.safetensors", None))


if __name__ == "__main__":
    unittest.main()
