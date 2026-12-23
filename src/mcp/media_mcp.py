#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Media MCP Server for media_mcp.
Single production-grade server combining Image and Video generation into a canonical 10-tool suite.
Supports Stdio (Antigravity / Claude / Cursor) and SSE HTTP (Open-WebUI).
"""

from __future__ import annotations
import re
import sys
import json
import uuid
import hmac
import queue
import threading
import urllib.parse
import contextvars
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from typing import Dict, Any, Optional

# Ensure package import from src/
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core import config, __version__
from core.tools import (
    execute_tool,
    get_tools_list,
    reload_core_modules,
)


def log(msg: str):
    sys.stderr.write(f"[media-mcp] {msg}\n")
    sys.stderr.flush()


if hasattr(sys.stdin, "reconfigure"):
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        # newline="\n": never emit CRLF on Windows, it corrupts line-delimited JSON-RPC framing
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_REAL_STDOUT = sys.stdout
_STDOUT_LOCK = threading.Lock()
_SSE_CLIENTS: Dict[str, queue.Queue] = {}
_IS_SSE_MODE: bool = False
_CURRENT_PROGRESS_TOKEN: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "_CURRENT_PROGRESS_TOKEN", default=None
)
# SSE session that issued the request being executed in the current thread (None for stdio / direct HTTP calls)
_CURRENT_SESSION_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "_CURRENT_SESSION_ID", default=None
)
MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024


def send_response(resp: dict):
    line = json.dumps(resp, ensure_ascii=False)
    with _STDOUT_LOCK:
        _REAL_STDOUT.write(line + "\n")
        _REAL_STDOUT.flush()


def broadcast_mcp_progress(message: str, progress: Optional[float] = None, total: Optional[float] = None):
    log_notif = {
        "jsonrpc": "2.0",
        "method": "notifications/message",
        "params": {
            "level": "info",
            "logger": "media-mcp",
            "data": message
        }
    }
    if not _IS_SSE_MODE:
        send_response(log_notif)

    progress_notif = None
    token = _CURRENT_PROGRESS_TOKEN.get()
    if token is not None:
        p_params: Dict[str, Any] = {
            "progressToken": token,
            "progress": float(progress) if progress is not None else 0.0,
            "message": message
        }
        if total is not None:
            p_params["total"] = float(total)
        progress_notif = {
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": p_params
        }
        if not _IS_SSE_MODE:
            send_response(progress_notif)

    # SSE: deliver notifications ONLY to the session that issued the request (never leak across sessions)
    session_id = _CURRENT_SESSION_ID.get()
    q = _SSE_CLIENTS.get(session_id) if session_id else None
    if q is not None:
        try:
            q.put_nowait(log_notif)
            if progress_notif is not None:
                q.put_nowait(progress_notif)
        except Exception:
            pass


def _jsonrpc_error(msg_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle_jsonrpc(req: dict) -> Optional[dict]:
    if not isinstance(req, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: expected a JSON object")
    msg_id = req.get("id")
    method = req.get("method")
    params = req.get("params")
    if not isinstance(params, dict):
        params = {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {"listChanged": False},
                    "logging": {}
                },
                "serverInfo": {
                    "name": "media-mcp",
                    "version": __version__
                }
            }
        }
    elif method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}} if msg_id is not None else None
    elif method == "notifications/initialized":
        return None
    elif method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": get_tools_list()}
        }
    elif method == "tools/call":
        tool_name = params.get("name")
        tool_args = params.get("arguments")
        if tool_args is None:
            tool_args = {}
        meta = params.get("_meta")
        progress_token = meta.get("progressToken") if isinstance(meta, dict) else None
        ctx_token = _CURRENT_PROGRESS_TOKEN.set(progress_token)

        try:
            if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                raise ValueError("tools/call requires a string 'name' and an object 'arguments'")
            res = execute_tool(tool_name, tool_args, progress_callback=broadcast_mcp_progress)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": res
            }
        except Exception as ex:
            log(f"Tool execution exception: {ex}")
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Execution error: {str(ex)}"}],
                    "isError": True
                }
            }
        finally:
            _CURRENT_PROGRESS_TOKEN.reset(ctx_token)
    else:
        if msg_id is not None:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method '{method}' not implemented"}}
        return None


# ---------------------------------------------------------------------------
# HTTP File Streaming & Range Requests Helper
# ---------------------------------------------------------------------------

_RANGE_RGX = re.compile(r"^bytes=(\d*)-(\d*)$")
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_VIDEO_TYPES = {".mp4": "video/mp4"}
_UPLOAD_EXTENSIONS = frozenset(_IMAGE_TYPES)  # only images are accepted, and only if they open as images
_UPLOAD_CHUNK = 1024 * 1024
_UPLOAD_DRAIN_CAP = 64 * 1024 * 1024  # a rejected upload is read off the socket up to this size so the client sees the reply, not a reset
_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def parse_range_header(header: Optional[str], size: int):
    """
    Parses a single-range HTTP Range header (RFC 9110 §14).
    Returns None when the header must be ignored (absent, malformed, multi-range, inverted) and the whole
    representation served; the string "invalid" for an unsatisfiable range (-> 416); or an inclusive
    (start, end) tuple.
    """
    if not header:
        return None
    m = _RANGE_RGX.match(header.strip())
    if not m:
        return None
    first, last = m.groups()
    if not first and not last:
        return None
    if not first:  # suffix range: the last N bytes
        n = int(last)
        if n == 0 or size == 0:
            return "invalid"
        n = min(n, size)
        return (size - n, size - 1)
    start = int(first)
    if start >= size:
        return "invalid"
    end = size - 1 if not last else min(int(last), size - 1)
    if end < start:
        return None
    return (start, end)


def _serve_file_with_range(
    handler: BaseHTTPRequestHandler,
    filepath: str,
    content_type: str,
    head_only: bool = False,
):
    file_size = Path(filepath).stat().st_size
    rng = parse_range_header(handler.headers.get("Range"), file_size)

    if rng == "invalid":
        handler.send_response(416)
        handler.send_header("Content-Range", f"bytes */{file_size}")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return

    if rng is None:
        status, start, length = 200, 0, file_size
    else:
        start, end = rng
        status, length = 206, end - start + 1

    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    if status == 206:
        handler.send_header("Content-Range", f"bytes {start}-{start + length - 1}/{file_size}")
    handler.send_header("Content-Length", str(length))
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler._send_cors_headers()
    handler.end_headers()

    if head_only or length == 0:
        return

    try:
        with open(filepath, "rb") as f:
            f.seek(start)
            remaining = length
            chunk_size = 64 * 1024
            while remaining > 0:
                buf = f.read(min(remaining, chunk_size))
                if not buf:
                    break
                handler.wfile.write(buf)
                remaining -= len(buf)
    except _CLIENT_GONE:
        # Players routinely abort range streams (seek / close); this is not an error.
        pass


def _resolve_media_file(base_dir: str, url_path: str, allowed: Dict[str, str]):
    """
    Maps '/images/<name>' to a file strictly inside base_dir. Returns (Path, content_type) or None.
    Rejects anything that is not a plain file name with an allowed extension (separators, drive/stream
    specifiers like 'x.png:stream', hidden files).
    """
    if not base_dir:
        return None
    name = urllib.parse.unquote(url_path.rsplit("/", 1)[-1])
    if not name or name != Path(name).name or ":" in name or "\\" in name or name.startswith("."):
        return None
    ctype = allowed.get(Path(name).suffix.lower())
    if not ctype:
        return None
    fp = Path(base_dir) / name
    return (fp, ctype) if fp.is_file() else None


# ---------------------------------------------------------------------------
# SSE HTTP Server (Open-WebUI / Network clients)
# ---------------------------------------------------------------------------

class MediaSseHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        log(f"[sse-http] {format % args}")

    # -- security helpers ---------------------------------------------------

    def _origin_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True  # non-browser clients send no Origin
        return origin.rstrip("/") in config.MEDIA_MCP_ALLOWED_ORIGINS

    def _authorized(self) -> bool:
        token = config.MEDIA_MCP_TOKEN
        if not token:
            return True
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied.encode("utf-8"), f"Bearer {token}".encode("utf-8"))

    def _send_cors_headers(self):
        origin = self.headers.get("Origin")
        if origin and self._origin_allowed():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")

    def _drain_request_body(self, cap: int) -> None:
        """Consumes the announced request body (up to `cap` bytes) before an early error reply.

        Replying and closing with unread request data makes the TCP stack reset the connection (seen on Windows), and the
        client then never learns the status code. Bodies larger than `cap` are not read; the connection is closed instead.
        """
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return
        if length > cap:
            self.close_connection = True
            return
        try:
            while length > 0:
                chunk = self.rfile.read(min(_UPLOAD_CHUNK, length))
                if not chunk:
                    break
                length -= len(chunk)
        except _CLIENT_GONE:
            self.close_connection = True

    def _guard_control_plane(self) -> bool:
        """Origin + bearer-token gate for the SSE and /messages endpoints. Sends the error and returns False."""
        if not self._origin_allowed():
            self._drain_request_body(MAX_REQUEST_BODY_BYTES)
            self.send_error(403, "Origin not allowed")
            return False
        if not self._authorized():
            self._drain_request_body(MAX_REQUEST_BODY_BYTES)
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Bearer realm="media-mcp"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        return True

    def _reply_json(self, status: int, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # -- verbs ---------------------------------------------------------------

    def do_OPTIONS(self):
        if not self._origin_allowed():
            self.send_error(403, "Origin not allowed")
            return
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, PUT, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Range")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self._handle_get(head_only=True)

    def do_GET(self):
        self._handle_get(head_only=False)

    def _handle_get(self, head_only: bool):
        parsed = urllib.parse.urlparse(self.path)

        # Serve generated images
        if parsed.path.startswith(("/images/", "/image/")):
            found = _resolve_media_file(config.OUTPUT_IMG_DIR, parsed.path, _IMAGE_TYPES)
            if found:
                _serve_file_with_range(self, found[0].as_posix(), found[1], head_only=head_only)
                return
            self.send_error(404, "Image Not Found")
            return

        # Serve generated videos with Range requests
        if parsed.path.startswith(("/video/", "/videos/")):
            found = _resolve_media_file(config.OUTPUT_VID_DIR, parsed.path, _VIDEO_TYPES)
            if found:
                _serve_file_with_range(self, found[0].as_posix(), found[1], head_only=head_only)
                return
            self.send_error(404, "Video Not Found")
            return

        # SSE Endpoint
        if parsed.path in ("/sse", "/", "") and not head_only:
            if not self._guard_control_plane():
                return
            session_id = uuid.uuid4().hex
            q: queue.Queue = queue.Queue()
            _SSE_CLIENTS[session_id] = q
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._send_cors_headers()
            self.end_headers()

            try:
                self.wfile.write(f"event: endpoint\r\ndata: /messages?session_id={session_id}\r\n\r\n".encode("utf-8"))
                self.wfile.flush()
                log(f"SSE client connected: {session_id}")
                while True:
                    try:
                        msg = q.get(timeout=15.0)
                        if msg is None:
                            break
                        self.wfile.write(f"event: message\r\ndata: {json.dumps(msg, ensure_ascii=False)}\r\n\r\n".encode("utf-8"))
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": ping\r\n\r\n")
                        self.wfile.flush()
            except _CLIENT_GONE:
                pass
            finally:
                log(f"SSE client disconnected: {session_id}")
                _SSE_CLIENTS.pop(session_id, None)
        else:
            self.send_error(404, "Not Found")

    def _reject_upload(self, status: int, message: str) -> None:
        """Answers an upload error after consuming the announced body (bounded), so the client reads the status."""
        self._drain_request_body(_UPLOAD_DRAIN_CAP)
        self.close_connection = True
        self.send_error(status, message)

    def do_PUT(self):
        """PUT /upload/<file name>: raw bytes (Content-Type: application/octet-stream) -> {'path': <server path>}.

        The returned path can be used in any *_path argument of the tools; files older than a day are purged.
        """
        parsed = urllib.parse.urlparse(self.path)
        if not parsed.path.startswith("/upload/"):
            self.send_error(404, "Not Found")
            return
        if not self._guard_control_plane():
            return
        # Not a CORS "simple" content type, so a web page cannot fire this without a preflight.
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(411, "Valid Content-Length required")
            return
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/octet-stream":
            self._reject_upload(415, "Content-Type must be application/octet-stream")
            return
        name = urllib.parse.unquote(parsed.path[len("/upload/"):])
        if not name or name != Path(name).name or ":" in name or "\\" in name or name.startswith("."):
            self._reject_upload(400, "Invalid file name")
            return
        suffix = Path(name).suffix.lower()
        if suffix not in _UPLOAD_EXTENSIONS:
            self._reject_upload(415, f"Unsupported file type '{suffix}'")
            return
        max_bytes = int(config.MEDIA_MCP_MAX_UPLOAD_MB) * 1024 * 1024
        if length <= 0:
            self._reject_upload(400, "Empty upload")
            return
        if length > max_bytes:
            self._reject_upload(413, f"Upload larger than {config.MEDIA_MCP_MAX_UPLOAD_MB} MiB")
            return

        config.cleanup_temp_dir()
        target_dir = config.get_temp_dir() / "uploads"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{uuid.uuid4().hex[:8]}-{re.sub(r'[^A-Za-z0-9._-]', '_', name)}"
        received = 0
        try:
            with open(target, "wb") as f:
                while received < length:
                    chunk = self.rfile.read(min(_UPLOAD_CHUNK, length - received))
                    if not chunk:
                        break
                    f.write(chunk)
                    received += len(chunk)
            if received != length:
                target.unlink(missing_ok=True)
                self.send_error(400, "Upload ended before Content-Length bytes arrived")
                return
            try:
                from PIL import Image
                with Image.open(target) as im:
                    detected = im.format
                    im.verify()
                if detected not in ("PNG", "JPEG", "WEBP"):
                    raise ValueError(detected)
            except Exception:
                target.unlink(missing_ok=True)
                self.send_error(415, "File is not a readable PNG, JPEG or WEBP image")
                return
        except _CLIENT_GONE:
            target.unlink(missing_ok=True)
            return
        self._reply_json(201, {"path": target.resolve().as_posix(), "bytes": received, "name": target.name})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path not in ("/messages", "/sse", "/", ""):
            self.send_error(404, "Not Found")
            return
        if not self._guard_control_plane():
            return

        # Reject CORS "simple" requests (text/plain, form posts) that a web page could fire without preflight.
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self.send_error(415, "Content-Type must be application/json")
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(411, "Valid Content-Length required")
            return
        if content_length < 0:
            self.send_error(400, "Invalid Content-Length")
            return
        if content_length > MAX_REQUEST_BODY_BYTES:
            self.send_error(413, "Request body too large")
            return
        raw_body = self.rfile.read(content_length)

        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception as e:
            self._reply_json(400, _jsonrpc_error(None, -32700, f"Parse error: {e}"))
            return

        query_params = urllib.parse.parse_qs(parsed.query)
        session_id = query_params.get("session_id", [None])[0]
        session_q = _SSE_CLIENTS.get(session_id) if session_id else None
        if session_id and session_q is None:
            # A client posting to a session that does not exist (or already closed) must learn that, not get a stateless reply
            self._reply_json(404, _jsonrpc_error(req.get("id") if isinstance(req, dict) else None, -32001, "Session not found"))
            return

        if session_q is not None:
            # MCP SSE transport: acknowledge immediately, deliver the result over the event stream.
            self.send_response(202)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "8")
            self.end_headers()
            self.wfile.write(b"Accepted")
            threading.Thread(
                target=_run_session_request,
                args=(session_id, req),
                name=f"sse-req-{session_id[:6]}",
                daemon=True,
            ).start()
        else:
            try:
                resp = handle_jsonrpc(req)
            except Exception as e:
                resp = _jsonrpc_error(req.get("id") if isinstance(req, dict) else None, -32603, str(e))
            self._reply_json(200, resp or {})


def _run_session_request(session_id: str, req: Any):
    """Executes one JSON-RPC request for an SSE session and pushes the response onto that session's stream."""
    ctx = _CURRENT_SESSION_ID.set(session_id)
    try:
        try:
            resp = handle_jsonrpc(req)
        except Exception as e:
            resp = _jsonrpc_error(req.get("id") if isinstance(req, dict) else None, -32603, str(e))
        q = _SSE_CLIENTS.get(session_id)
        if resp is not None and q is not None:
            q.put(resp)
    finally:
        _CURRENT_SESSION_ID.reset(ctx)


class MediaSseServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that stays quiet when a client simply drops the connection (closed tab, player seek)."""

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], _CLIENT_GONE):
            return
        super().handle_error(request, client_address)


def run_sse_server(host: Optional[str] = None, port: Optional[int] = None):
    global _IS_SSE_MODE
    _IS_SSE_MODE = True
    sys.stdout = sys.stderr
    host = host or config.MEDIA_MCP_HOST
    port = port or config.MEDIA_MCP_PORT
    if host not in ("127.0.0.1", "localhost", "::1") and not config.MEDIA_MCP_TOKEN:
        log(
            f"WARNING: SSE server binds to non-loopback address '{host}' without 'media_mcp_token'. "
            "Anyone who can reach this port can run generations and read local images. Set 'media_mcp_token' in config.json."
        )
    server = MediaSseServer((host, port), MediaSseHandler)
    server.daemon_threads = True
    try:
        config.cleanup_temp_dir(force=True)
    except Exception as ex:
        log(f"Temp cleanup skipped: {ex}")
    log(f"Media MCP Unified SSE Server listening on http://{host}:{port}/sse")
    log(f"For Open-WebUI URL: http://host.docker.internal:{port}/sse")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def _async_tool_worker(req: dict):
    try:
        resp = handle_jsonrpc(req)
    except Exception as e:
        resp = _jsonrpc_error(req.get("id") if isinstance(req, dict) else None, -32603, str(e))
    if resp is not None:
        send_response(resp)


def run_stdio_server():
    global _IS_SSE_MODE
    _IS_SSE_MODE = False
    sys.stdout = sys.stderr
    log("Starting Unified Media MCP Server over stdio...")
    while True:
        try:
            line = sys.stdin.readline()
        except Exception:
            break
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            send_response(_jsonrpc_error(None, -32700, f"Parse error: {str(e)}"))
            continue

        if not isinstance(req, dict):
            send_response(_jsonrpc_error(None, -32600, "Invalid Request: expected a JSON object"))
            continue

        method = req.get("method")
        if method == "tools/call":
            t = threading.Thread(target=_async_tool_worker, args=(req,), daemon=True)
            t.start()
        else:
            resp = handle_jsonrpc(req)
            if resp is not None:
                send_response(resp)


if __name__ == "__main__":
    if not config.is_configured():
        sys.stderr.write(
            "[media-mcp] Error: Server requires a valid configuration file.\n"
            "[media-mcp] Please specify --config <path_to_config.json> or set MEDIA_CONFIG=<path>.\n"
        )
        sys.exit(1)

    if "--sse" in sys.argv:
        port = config.MEDIA_MCP_PORT
        host = config.MEDIA_MCP_HOST
        for arg in sys.argv:
            if arg.startswith("--port="):
                port = int(arg.split("=", 1)[1])
            elif arg.startswith("--host="):
                host = arg.split("=", 1)[1]
        run_sse_server(host=host, port=port)
    else:
        run_stdio_server()
