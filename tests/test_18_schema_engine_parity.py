#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Engine lists in JSON schemas must match the generator registries; the schema set must have no orphans."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.generators.factory import IMAGE_GENERATOR_REGISTRY, VIDEO_GENERATOR_REGISTRY

SCHEMAS = ROOT / "schemas"


def _load(rel):
    return json.loads((SCHEMAS / rel).read_text(encoding="utf-8"))


class EngineParityTests(unittest.TestCase):
    def test_image_engine_enums(self):
        expected = sorted(IMAGE_GENERATOR_REGISTRY)
        self.assertEqual(sorted(_load("requests/image_generate.json")["properties"]["engine"]["enum"]), expected)
        self.assertEqual(sorted(_load("scenario.json")["$defs"]["image_root_config"]["properties"]["engine"]["enum"]), expected)

    def test_video_engine_enum(self):
        expected = sorted(VIDEO_GENERATOR_REGISTRY)
        self.assertEqual(sorted(_load("scenario.json")["$defs"]["video_root_config"]["properties"]["engine"]["enum"]), expected)

    def test_discovery_tools_cover_all_engines(self):
        expected = sorted(set(IMAGE_GENERATOR_REGISTRY) | set(VIDEO_GENERATOR_REGISTRY))
        for name in ("media_get_loras", "media_get_models", "media_get_samplers"):
            enum = _load(f"requests/{name}.json")["properties"]["engine"]["enum"]
            self.assertEqual(sorted(enum), expected, name)

    def test_every_schema_has_a_consumer(self):
        """No orphan top-level schema: each file is a request/response contract, config or scenario."""
        top = sorted(p.name for p in SCHEMAS.glob("*.json"))
        self.assertEqual(top, ["config.json", "scenario.json"])


if __name__ == "__main__":
    unittest.main()
