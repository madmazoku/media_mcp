#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PUT /upload/<name>: remote clients send images into the server temp dir and use the returned path."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PIL import Image
from core import tools


def png_bytes(size=(64, 48), color=(10, 20, 30), fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


class UploadEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import ThreadingHTTPServer
        from mcp import media_mcp
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), media_mcp.MediaSseHandler)
        cls.server.daemon_threads = True
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def setUp(self):
        for p in (patch.object(tools.config, "get_temp_dir", return_value=Path(self.tmp.name)),
                  patch.object(tools.config, "MEDIA_MCP_TOKEN", "secret"),
                  patch.object(tools.config, "MEDIA_MCP_ALLOWED_ORIGINS", ()),
                  patch.object(tools.config, "MEDIA_MCP_MAX_UPLOAD_MB", 1)):
            p.start()
            self.addCleanup(p.stop)

    def put(self, name, body, token="secret", ctype="application/octet-stream"):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Content-Type": ctype, "Content-Length": str(len(body))}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        conn.request("PUT", f"/upload/{name}", body=body, headers=headers)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, data

    def test_image_is_stored_in_temp_and_path_returned(self):
        import json
        raw = png_bytes()
        status, data = self.put("my%20image.png", raw)
        self.assertEqual(status, 201, data)
        info = json.loads(data)
        self.assertEqual(Path(info["path"]).read_bytes(), raw)
        self.assertEqual(Path(info["path"]).parent, (Path(self.tmp.name) / "uploads").resolve())
        self.assertEqual(info["bytes"], len(raw))

    def test_uploaded_path_works_as_image_path_and_mask_path(self):
        import json
        from core import image_engine
        up = json.loads(self.put("src.png", png_bytes((400, 300)))[1])
        mask = json.loads(self.put("mask.png", png_bytes((400, 300), (255, 255, 255)))[1])
        out_dir = Path(self.tmp.name) / "out"
        out_dir.mkdir()
        with patch.object(image_engine, "_images_dir", return_value=out_dir), \
             patch.object(image_engine.config, "WORKFLOWS_DIR", self.tmp.name):
            ok, out_path, _, meta = image_engine.generate_image({
                "engine": "flux2", "model": "m.safetensors", "image_path": up["path"], "fit": "crop",
                "width": 320, "height": 320, "custom_filename": str(out_dir / "r-final.png")})
            self.assertTrue(ok, meta)
            self.assertTrue(meta.get("passive_crop"))
            self.assertTrue(Path(out_path).is_file())
            # the uploaded mask passes the same loader the engine uses for mask_path (aspect ratio check included)
            mask_path, mask_img = image_engine._load_user_mask(up["path"], mask["path"])
            self.assertEqual(Path(mask_path), Path(mask["path"]).resolve())
            self.assertEqual(mask_img.size, (400, 300))

    def test_not_an_image_is_rejected_and_removed(self):
        status, _ = self.put("fake.png", b"this is not a picture" * 10)
        self.assertEqual(status, 415)
        self.assertEqual(list((Path(self.tmp.name) / "uploads").glob("*fake*")), [])

    def test_wrong_extension_and_bad_names_are_rejected(self):
        raw = png_bytes()
        self.assertEqual(self.put("clip.mp4", raw)[0], 415)
        self.assertEqual(self.put("..%2Fescape.png", raw)[0], 400)
        self.assertEqual(self.put(".hidden.png", raw)[0], 400)

    def test_token_content_type_and_size_limit(self):
        raw = png_bytes()
        self.assertEqual(self.put("a.png", raw, token="wrong")[0], 401)
        self.assertEqual(self.put("a.png", raw, token=None)[0], 401)
        self.assertEqual(self.put("a.png", raw, ctype="text/plain")[0], 415)
        self.assertEqual(self.put("a.png", b"0" * (1024 * 1024 + 1))[0], 413)


if __name__ == "__main__":
    unittest.main()
