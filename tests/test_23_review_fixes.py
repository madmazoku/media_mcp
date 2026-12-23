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


if __name__ == "__main__":
    unittest.main()
