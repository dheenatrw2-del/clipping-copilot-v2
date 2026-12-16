"""Shared FFmpeg / FFprobe subprocess helpers and Windows path utilities."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class FFmpegExecutionError(RuntimeError):
    """Raised when ffmpeg or ffprobe returns a non-zero exit code."""


def run_subprocess(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command synchronously with UTF-8 output capture and no shell expansion."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a Windows or POSIX file path for FFmpeg filter arguments (e.g., subtitles=)."""
    posix = Path(path).resolve().as_posix()
    # FFmpeg filter syntax treats ':' and '\'' specially inside filter options.
    return posix.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def probe_media(video_path: Path, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """Run ffprobe JSON inspection on a media file."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = run_subprocess(cmd)
    if proc.returncode != 0:
        raise FFmpegExecutionError(f"ffprobe failed: {proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegExecutionError(f"Invalid ffprobe JSON output: {exc}") from exc


def parse_fps(rate_str: str | None) -> float:
    """Convert FFmpeg fraction string like '30000/1001' into float FPS."""
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s)
        return round(float(num_s) / den, 3) if den > 0 else 30.0
    return round(float(rate_str), 3)
