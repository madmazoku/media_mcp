#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FFmpeg processing engine for duration probing, lossless Stream Copy concat, and poster extraction.
"""

import sys
import uuid
import shutil
import datetime
import subprocess
from pathlib import Path
from typing import List

from . import config

# Hard upper bounds so a hung ffmpeg/ffprobe can never block the server (and the GPU lock) forever.
PROBE_TIMEOUT_SEC = 60
FFMPEG_TIMEOUT_SEC = 1800


def log(msg: str):
    sys.stderr.write(f"[ffmpeg-engine] {msg}\n")
    sys.stderr.flush()


def _run(cmd: List[str], timeout: int) -> subprocess.CompletedProcess:
    """
    Runs an ffmpeg/ffprobe command without inheriting stdin (protects the stdio MCP protocol pipe),
    with a timeout, and raises RuntimeError carrying the tail of stderr on any failure.
    """
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as ex:
        raise RuntimeError(f"{Path(cmd[0]).name} timed out after {timeout}s") from ex
    except OSError as ex:
        raise RuntimeError(f"failed to start {cmd[0]}: {ex}") from ex

    if res.returncode != 0:
        err_tail = (res.stderr or b"").decode("utf-8", errors="replace").strip()[-600:]
        raise RuntimeError(f"{Path(cmd[0]).name} exited with code {res.returncode}: {err_tail}")
    return res


def get_duration(path: str) -> float:
    """Returns the media duration in seconds. Raises RuntimeError if the file cannot be probed."""
    cmd = [
        config.FFPROBE_BIN,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path
    ]
    res = _run(cmd, PROBE_TIMEOUT_SEC)
    raw = (res.stdout or b"").decode("utf-8", errors="replace").strip()
    try:
        return float(raw)
    except ValueError as ex:
        raise RuntimeError(f"ffprobe returned an unparsable duration for '{path}': {raw!r}") from ex


def _concat_quote(path: str) -> str:
    """Escapes a path for the ffmpeg concat demuxer list (single-quoted string)."""
    return Path(path).resolve().as_posix().replace("'", "'\\''")


def concat_videos(video_list: List[str], out_path: str) -> str:
    """Concatenate videos using lossless FFmpeg Stream Copy (-c copy)."""
    if not video_list:
        return out_path
    if len(video_list) == 1:
        shutil.copy2(video_list[0], out_path)
        return out_path

    temp_dir = config.get_temp_dir()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    concat_path = Path(temp_dir) / f"{stamp}-{uuid.uuid4().hex[:6]}-concat.txt"
    concat_txt = concat_path.as_posix()
    try:
        with open(concat_txt, "w", encoding="utf-8") as f:
            for v in video_list:
                f.write(f"file '{_concat_quote(v)}'\n")

        cmd = [
            config.FFMPEG_BIN,
            "-y",
            "-nostdin",
            "-f", "concat",
            "-safe", "0",
            "-i", concat_txt,
            "-c", "copy",
            out_path
        ]
        _run(cmd, FFMPEG_TIMEOUT_SEC)
    finally:
        concat_path.unlink(missing_ok=True)
    return out_path


def extract_poster(video_path: str, out_image_path: str) -> str:
    """
    Extracts the first frame of video_path as a poster image and returns out_image_path.
    Raises RuntimeError if extraction fails or produced no file (never returns a path to a missing file).
    """
    cmd = [
        config.FFMPEG_BIN,
        "-y",
        "-nostdin",
        "-ss", "0.0",
        "-i", video_path,
        "-vframes", "1",
        "-q:v", "2",
        out_image_path
    ]
    _run(cmd, FFMPEG_TIMEOUT_SEC)
    if not Path(out_image_path).is_file():
        raise RuntimeError(f"ffmpeg finished but poster file was not created: {out_image_path}")
    return out_image_path
