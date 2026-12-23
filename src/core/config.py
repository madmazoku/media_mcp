#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Central configuration for media_mcp.
Strictly requires explicit configuration via:
1. CLI argument: --config <path_to_config.json> (or -c)
2. Environment variable: MEDIA_CONFIG=<path_to_config.json>

Zero heuristic auto-discovery in CWD. Zero hardcoded local paths.
"""

import os
import sys
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from core.schema_validator import validate_config

# 1. Resolve configuration JSON file path
config_file_path: Optional[Path] = None

# Check CLI arguments: --config <path> or -c <path>
for idx, arg in enumerate(sys.argv):
    if arg in ("--config", "-c") and idx + 1 < len(sys.argv):
        config_file_path = Path(sys.argv[idx + 1])
        break

# Check environment variable
if not config_file_path and os.environ.get("MEDIA_CONFIG"):
    config_file_path = Path(os.environ["MEDIA_CONFIG"])

cfg_json: Dict[str, Any] = {}
COMFY_URL: str = ""
SD_WEBUI_URL: str = ""
OUTPUT_DIR: str = ""
OUTPUT_IMG_DIR: str = ""
OUTPUT_VID_DIR: str = ""
TEMP_DIR: str = ""
WORKFLOWS_DIR: str = ""
COMFY_DIR: str = ""
COMFY_INPUT_DIR: str = ""
COMFY_OUTPUT_DIR: str = ""
MEDIA_MCP_PORT: int = 7865
MEDIA_MCP_HOST: str = "127.0.0.1"
MEDIA_MCP_TOKEN: str = ""
MEDIA_MCP_ALLOWED_ORIGINS: tuple = ()
MEDIA_MCP_MAX_UPLOAD_MB: int = 512
TEMP_RETENTION_HOURS: int = 24
OUTPAINT_BLEND_PERCENT: int = 6
_last_temp_cleanup: float = 0.0
_TEMP_CLEANUP_INTERVAL_SEC = 1800
FFMPEG_BIN: str = ""
FFPROBE_BIN: str = ""


def _apply_config(data: Dict[str, Any]) -> None:
    global cfg_json, COMFY_URL, SD_WEBUI_URL, OUTPUT_DIR
    global OUTPUT_IMG_DIR, OUTPUT_VID_DIR, TEMP_DIR, WORKFLOWS_DIR
    global COMFY_DIR, COMFY_INPUT_DIR, COMFY_OUTPUT_DIR
    global MEDIA_MCP_PORT, FFMPEG_BIN, FFPROBE_BIN
    global MEDIA_MCP_HOST, MEDIA_MCP_TOKEN, MEDIA_MCP_ALLOWED_ORIGINS, MEDIA_MCP_MAX_UPLOAD_MB, TEMP_RETENTION_HOURS, OUTPAINT_BLEND_PERCENT

    # Validate BEFORE assigning: an invalid file must never leave half-applied (configured-looking) state.
    candidate = dict(data)
    validate_config(candidate)
    cfg_json = candidate

    # Network endpoints
    COMFY_URL = str(cfg_json.get("comfy_url", "")).rstrip("/")
    SD_WEBUI_URL = str(cfg_json.get("sd_webui_url", "")).rstrip("/")

    # Storage Directories (derived from root output_dir)
    OUTPUT_DIR = Path(str(cfg_json.get("output_dir", ""))).resolve().as_posix() if cfg_json.get("output_dir") else ""
    OUTPUT_IMG_DIR = (Path(OUTPUT_DIR) / "images").as_posix() if OUTPUT_DIR else ""
    OUTPUT_VID_DIR = (Path(OUTPUT_DIR) / "videos").as_posix() if OUTPUT_DIR else ""
    TEMP_DIR = (Path(OUTPUT_DIR) / "temp").as_posix() if OUTPUT_DIR else ""
    WORKFLOWS_DIR = (Path(OUTPUT_DIR) / "workflows").as_posix() if OUTPUT_DIR else ""

    # ComfyUI directory integration (derived from comfy_dir)
    COMFY_DIR = Path(str(cfg_json.get("comfy_dir", ""))).resolve().as_posix() if cfg_json.get("comfy_dir") else ""
    COMFY_INPUT_DIR = (Path(COMFY_DIR) / "input").as_posix() if COMFY_DIR else ""
    COMFY_OUTPUT_DIR = (Path(COMFY_DIR) / "output").as_posix() if COMFY_DIR else ""

    # MCP SSE server port (single unified port)
    MEDIA_MCP_PORT = int(cfg_json.get("media_mcp_port", 7865))
    MEDIA_MCP_HOST = str(cfg_json.get("media_mcp_host", "127.0.0.1"))
    MEDIA_MCP_TOKEN = str(cfg_json.get("media_mcp_token", ""))
    MEDIA_MCP_MAX_UPLOAD_MB = max(1, int(cfg_json.get("media_mcp_max_upload_mb", 512)))
    TEMP_RETENTION_HOURS = max(0, int(cfg_json.get("temp_retention_hours", 24)))
    OUTPAINT_BLEND_PERCENT = min(25, max(0, int(cfg_json.get("outpaint_blend_percent", 6))))
    MEDIA_MCP_ALLOWED_ORIGINS = tuple(str(o).rstrip("/") for o in cfg_json.get("media_mcp_allowed_origins", []))

    # Binaries: explicit config takes precedence, fallback to system PATH via shutil.which
    cfg_ffmpeg = cfg_json.get("ffmpeg_bin")
    if cfg_ffmpeg:
        FFMPEG_BIN = str(cfg_ffmpeg)
    else:
        FFMPEG_BIN = shutil.which("ffmpeg") or ""

    cfg_ffprobe = cfg_json.get("ffprobe_bin")
    if cfg_ffprobe:
        FFPROBE_BIN = str(cfg_ffprobe)
    else:
        FFPROBE_BIN = shutil.which("ffprobe") or ""

    ensure_directories()


def is_configured() -> bool:
    """Returns True if a valid configuration file was loaded."""
    return bool(cfg_json)


def get_temp_dir() -> Path:
    """Returns configured TEMP_DIR Path if valid, or a standard safe system temporary directory."""
    if TEMP_DIR and Path(TEMP_DIR).is_dir():
        return Path(TEMP_DIR)
    import tempfile
    t = Path(tempfile.gettempdir()) / "media_mcp"
    t.mkdir(parents=True, exist_ok=True)
    return t


def cleanup_temp_dir(max_age_hours: Optional[float] = None, force: bool = False) -> int:
    """Deletes files older than the retention period from the whole temp folder, then its empty sub-folders.

    Returns the number of removed files. The folder itself is kept; symlinks are never followed. `temp_retention_hours`
    = 0 disables the cleanup. Without `force` it runs at most every 30 minutes (it is called from several entry points).
    """
    import os
    import time
    global _last_temp_cleanup
    hours = TEMP_RETENTION_HOURS if max_age_hours is None else max_age_hours
    now = time.time()
    if hours <= 0 or (not force and now - _last_temp_cleanup < _TEMP_CLEANUP_INTERVAL_SEC):
        return 0
    _last_temp_cleanup = now
    root = get_temp_dir()
    cutoff = now - hours * 3600
    removed = 0
    # Folder ages are taken before anything is deleted: removing a file or a sub-folder refreshes its parent's mtime.
    dir_mtime: Dict[str, float] = {}
    for dirpath, _dirs, _files in os.walk(root, followlinks=False):
        try:
            dir_mtime[dirpath] = os.lstat(dirpath).st_mtime
        except OSError:
            pass
    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        for name in filenames:
            fp = os.path.join(dirpath, name)
            try:
                if os.lstat(fp).st_mtime < cutoff:
                    os.unlink(fp)
                    removed += 1
            except OSError:
                pass
        if Path(dirpath) != root:
            try:
                # A folder that is empty but young may be one a running job has just created: leave it for now.
                if dir_mtime.get(dirpath, now) < cutoff:
                    os.rmdir(dirpath)  # only succeeds when the folder is empty
            except OSError:
                pass
    if removed:
        sys.stderr.write(f"[config] Temp cleanup: removed {removed} file(s) older than {hours:g} h from {root}\n")
    return removed


def require_configured(context: str = "This operation") -> None:
    """Raises RuntimeError if no valid configuration file was loaded."""
    if not is_configured():
        raise RuntimeError(
            f"{context} requires a configuration file.\n"
            f"Please specify --config <path_to_config.json> or set the MEDIA_CONFIG environment variable."
        )


def require_ffmpeg(context: str = "Video processing") -> None:
    """Raises RuntimeError if FFmpeg or FFprobe executable is not available."""
    if not FFMPEG_BIN or (Path(FFMPEG_BIN).is_absolute() and not Path(FFMPEG_BIN).is_file()):
        raise RuntimeError(
            f"{context} requires FFmpeg.\n"
            f"Please install FFmpeg into your system PATH or specify 'ffmpeg_bin' in config.json."
        )
    if not FFPROBE_BIN or (Path(FFPROBE_BIN).is_absolute() and not Path(FFPROBE_BIN).is_file()):
        raise RuntimeError(
            f"{context} requires FFprobe.\n"
            f"Please install FFprobe into your system PATH or specify 'ffprobe_bin' in config.json."
        )


def ensure_directories():
    """Ensures configured output and workflow storage directories exist."""
    for d in [OUTPUT_DIR, OUTPUT_IMG_DIR, OUTPUT_VID_DIR, TEMP_DIR, WORKFLOWS_DIR]:
        if d:
            try:
                Path(d).mkdir(parents=True, exist_ok=True)
            except Exception:
                pass


def load_config_from_file(path: Path) -> None:
    """Load, validate, and apply configuration from a JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    _apply_config(data)
    sys.stderr.write(f"[config] Loaded and validated configuration from {path.resolve()}\n")


def load_config_dict(data: Dict[str, Any]) -> None:
    """Apply an in-memory configuration dictionary (used in tests and embeddings)."""
    _apply_config(data)


# Auto-load on module import if config path was explicitly provided
if config_file_path:
    if config_file_path.is_file():
        load_config_from_file(config_file_path)
    else:
        # Explicitly requested but missing: say so instead of silently behaving as "not configured".
        sys.stderr.write(f"[config] Error: configuration file not found: {config_file_path}\n")
