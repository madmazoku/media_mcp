#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the SSE/HTTP transport: RFC 9110 Range handling, HEAD, media path hardening,
control-plane guards (Origin, bearer token, Content-Type), and JSON-RPC robustness.
"""

import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import config
from mcp import media_mcp


_TMP = None
_SAVED_CFG = None


def setUpModule():
    """Loads a throw-away config (tools such as media_get_status require a configured server)."""
    global _TMP, _SAVED_CFG
    _SAVED_CFG = dict(config.cfg_json)
    _TMP = tempfile.TemporaryDirectory()
    root = Path(_TMP.name)
    (root / "ComfyUI" / "input").mkdir(parents=True)
    (root / "ComfyUI" / "output").mkdir(parents=True)
    config.load_config_dict({
        "output_dir": str(root / "media_mcp"),
        "comfy_dir": str(root / "ComfyUI"),
        "comfy_url": "http://127.0.0.1:8188",
        "sd_webui_url": "http://127.0.0.1:7860",
        "media_mcp_port": 7865,
    })


def tearDownModule():
    if _TMP is not None:
        _TMP.cleanup()
    config.cfg_json = {}
    if _SAVED_CFG:
        config.load_config_dict(_SAVED_CFG)


class TestParseRange(unittest.TestCase):
    P = staticmethod(media_mcp.parse_range_header)

    def test_basic_and_open_ended(self):
        self.assertEqual(self.P("bytes=0-99", 1000), (0, 99))
        self.assertEqual(self.P("bytes=500-", 1000), (500, 999))
        self.assertEqual(self.P("bytes=900-5000", 1000), (900, 999))

    def test_suffix_range_returns_tail(self):
        self.assertEqual(self.P("bytes=-500", 1000), (500, 999))
        self.assertEqual(self.P("bytes=-5000", 1000), (0, 999))

    def test_unsatisfiable_is_invalid(self):
        self.assertEqual(self.P("bytes=1000-", 1000), "invalid")
        self.assertEqual(self.P("bytes=5000-6000", 1000), "invalid")
        self.assertEqual(self.P("bytes=-0", 1000), "invalid")
        self.assertEqual(self.P("bytes=0-10", 0), "invalid")

    def test_malformed_multi_and_inverted_are_ignored(self):
        for h in (None, "", "bytes=abc", "bytes=0-1,5-6", "bytes=-", "items=0-1", "bytes=9-3"):
            self.assertIsNone(self.P(h, 1000), h)


class TestMediaPathResolution(unittest.TestCase):

    def test_only_plain_allowed_files_resolve(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a b.png").write_bytes(b"x")
            (Path(td) / "ok.png").write_bytes(b"x")
            (Path(td) / "notes.txt").write_bytes(b"x")
            R = media_mcp._resolve_media_file
            self.assertIsNotNone(R(td, "/images/ok.png", media_mcp._IMAGE_TYPES))
            self.assertIsNotNone(R(td, "/images/a%20b.png", media_mcp._IMAGE_TYPES))
            self.assertIsNone(R(td, "/images/notes.txt", media_mcp._IMAGE_TYPES))
            self.assertIsNone(R(td, "/images/ok.png:stream", media_mcp._IMAGE_TYPES))
            self.assertIsNone(R(td, "/images/..%2Fok.png", media_mcp._IMAGE_TYPES))
            self.assertIsNone(R(td, "/images/missing.png", media_mcp._IMAGE_TYPES))
            self.assertIsNone(R("", "/images/ok.png", media_mcp._IMAGE_TYPES))


class TestJsonRpcRobustness(unittest.TestCase):

    def test_non_dict_request_is_invalid_request(self):
        res = media_mcp.handle_jsonrpc([1, 2, 3])
        self.assertEqual(res["error"]["code"], -32600)

    def test_null_meta_and_params_do_not_crash(self):
        res = media_mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "media_get_status", "arguments": None, "_meta": None}})
        self.assertIn("result", res)
        res2 = media_mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": None})
        self.assertIn("result", res2)

    def test_ping_returns_empty_result_and_initialize_reports_package_version(self):
        from core import __version__
        self.assertEqual(media_mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 7, "method": "ping"}),
                         {"jsonrpc": "2.0", "id": 7, "result": {}})
        init = media_mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 8, "method": "initialize", "params": {}})
        self.assertEqual(init["result"]["serverInfo"]["version"], __version__)

    def test_bad_tool_name_type_is_tool_error_not_exception(self):
        res = media_mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                        "params": {"name": ["x"], "arguments": {}}})
        self.assertTrue(res["result"]["isError"])


class TestHttpServer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vid_dir = Path(cls.tmp.name) / "videos"
        cls.vid_dir.mkdir()
        cls.payload = bytes(range(256)) * 4  # 1024 bytes
        (cls.vid_dir / "clip.mp4").write_bytes(cls.payload)
        (cls.vid_dir / "empty.mp4").write_bytes(b"")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), media_mcp.MediaSseHandler)
        cls.server.daemon_threads = True
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def setUp(self):
        self._patches = [
            patch.object(config, "OUTPUT_VID_DIR", self.vid_dir.as_posix()),
            patch.object(config, "OUTPUT_IMG_DIR", self.vid_dir.as_posix()),
            patch.object(config, "MEDIA_MCP_TOKEN", ""),
            patch.object(config, "MEDIA_MCP_ALLOWED_ORIGINS", ()),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()

    def _req(self, method, path, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp, data

    # -- media -----------------------------------------------------------------

    def test_full_range_suffix_and_416(self):
        resp, data = self._req("GET", "/videos/clip.mp4")
        self.assertEqual((resp.status, data), (200, self.payload))

        resp, data = self._req("GET", "/videos/clip.mp4", {"Range": "bytes=-100"})
        self.assertEqual(resp.status, 206)
        self.assertEqual(data, self.payload[-100:])
        self.assertEqual(resp.getheader("Content-Range"), "bytes 924-1023/1024")

        resp, data = self._req("GET", "/videos/clip.mp4", {"Range": "bytes=10-19"})
        self.assertEqual((resp.status, data), (206, self.payload[10:20]))

        resp, _ = self._req("GET", "/videos/clip.mp4", {"Range": "bytes=5000-"})
        self.assertEqual(resp.status, 416)
        self.assertEqual(resp.getheader("Content-Range"), "bytes */1024")

        resp, data = self._req("GET", "/videos/clip.mp4", {"Range": "bytes=0-1,5-6"})
        self.assertEqual((resp.status, data), (200, self.payload))  # multi-range ignored, not a dropped connection

    def test_head_and_empty_file(self):
        resp, data = self._req("HEAD", "/videos/clip.mp4")
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Length"), "1024")
        self.assertEqual(data, b"")

        resp, data = self._req("GET", "/videos/empty.mp4")
        self.assertEqual((resp.status, data), (200, b""))

    def test_non_media_extension_and_traversal_are_404(self):
        (self.vid_dir / "secret.txt").write_text("nope")
        self.assertEqual(self._req("GET", "/videos/secret.txt")[0].status, 404)
        self.assertEqual(self._req("GET", "/videos/..%2Fclip.mp4")[0].status, 404)

    # -- control plane ---------------------------------------------------------------------

    def test_post_requires_json_content_type(self):
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        resp, _ = self._req("POST", "/messages", {"Content-Type": "text/plain"}, body)
        self.assertEqual(resp.status, 415)
        resp, data = self._req("POST", "/messages", {"Content-Type": "application/json"}, body)
        self.assertEqual(resp.status, 200)
        self.assertIn("tools", json.loads(data)["result"])

    def test_post_to_unknown_session_is_404(self):
        body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"})
        resp, data = self._req("POST", "/messages?session_id=deadbeef", {"Content-Type": "application/json"}, body)
        self.assertEqual(resp.status, 404)
        self.assertEqual(json.loads(data)["error"]["message"], "Session not found")

    def test_foreign_origin_is_rejected_and_allowed_origin_is_echoed(self):
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        hdr = {"Content-Type": "application/json", "Origin": "http://evil.example"}
        resp, _ = self._req("POST", "/messages", hdr, body)
        self.assertEqual(resp.status, 403)

        with patch.object(config, "MEDIA_MCP_ALLOWED_ORIGINS", ("http://ui.local",)):
            hdr["Origin"] = "http://ui.local"
            resp, _ = self._req("POST", "/messages", hdr, body)
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), "http://ui.local")

    def test_bearer_token_enforced_on_control_plane_only(self):
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        with patch.object(config, "MEDIA_MCP_TOKEN", "s3cret-token"):
            hdr = {"Content-Type": "application/json"}
            self.assertEqual(self._req("POST", "/messages", hdr, body)[0].status, 401)
            hdr["Authorization"] = "Bearer wrong"
            self.assertEqual(self._req("POST", "/messages", hdr, body)[0].status, 401)
            hdr["Authorization"] = "Bearer s3cret-token"
            self.assertEqual(self._req("POST", "/messages", hdr, body)[0].status, 200)
            # media files stay reachable by plain <video>/<img> tags
            self.assertEqual(self._req("GET", "/videos/clip.mp4")[0].status, 200)

    def test_oversized_and_invalid_bodies(self):
        hdr = {"Content-Type": "application/json"}
        resp, data = self._req("POST", "/messages", hdr, "{not json")
        self.assertEqual(resp.status, 400)
        self.assertEqual(json.loads(data)["error"]["code"], -32700)

        with patch.object(media_mcp, "MAX_REQUEST_BODY_BYTES", 10):
            resp, _ = self._req("POST", "/messages", hdr, json.dumps({"a": "x" * 100}))
            self.assertEqual(resp.status, 413)


if __name__ == "__main__":
    unittest.main()
