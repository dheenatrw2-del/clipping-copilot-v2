"""Agent 2: Input Agent — validates source video, campaign rules, and creates job_manifest.json."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from core.config import Settings
from core.contracts import save_contract
from core.ffmpeg_utils import FFmpegExecutionError, parse_fps, probe_media
from core.models import AgentResult, CampaignRequirements, JobManifest, VideoMetadata


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into RAM."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class InputAgent:
    """Validates user-supplied video and campaign requirements before processing."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        *,
        job_id: str,
        job_dir: Path,
        video_path: Path,
        campaign_data: dict[str, Any],
        subtitle_override_path: Path | None = None,
    ) -> AgentResult:
        """Validate inputs and write job_manifest.json into job_dir."""
        job_dir.mkdir(parents=True, exist_ok=True)

        if not video_path.exists() or not video_path.is_file():
            return AgentResult(
                success=False,
                error_code="VIDEO_NOT_FOUND",
                message=f"Input video file does not exist: {video_path}",
            )

        file_size = video_path.stat().st_size
        if file_size <= 0:
            return AgentResult(
                success=False,
                error_code="VIDEO_EMPTY",
                message=f"Input video file is empty (0 bytes): {video_path}",
            )

        try:
            campaign = CampaignRequirements.model_validate(campaign_data)
        except Exception as exc:
            return AgentResult(
                success=False,
                error_code="INVALID_CAMPAIGN_RULES",
                message=f"Campaign requirements validation failed: {exc}",
            )

        if campaign.logo_path:
            logo = Path(campaign.logo_path)
            if not logo.exists() or not logo.is_file():
                return AgentResult(
                    success=False,
                    error_code="LOGO_NOT_FOUND",
                    message=f"Campaign logo file not found: {logo}",
                )

        if subtitle_override_path is not None:
            if not subtitle_override_path.exists() or not subtitle_override_path.is_file():
                return AgentResult(
                    success=False,
                    error_code="SUBTITLE_FILE_NOT_FOUND",
                    message=f"Subtitle override file not found: {subtitle_override_path}",
                )

        try:
            probe = probe_media(video_path, self.settings.ffmpeg.ffprobe_bin)
        except FFmpegExecutionError as exc:
            return AgentResult(
                success=False,
                error_code="VIDEO_UNREADABLE",
                message=str(exc),
            )

        streams = probe.get("streams", [])
        fmt = probe.get("format", {})
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        if video_stream is None:
            return AgentResult(
                success=False,
                error_code="NO_VIDEO_STREAM",
                message="Input file contains no video stream.",
            )

        duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
        if duration <= 0.5:
            return AgentResult(
                success=False,
                error_code="VIDEO_TOO_SHORT",
                message=f"Video duration ({duration:.2f}s) is too short to clip.",
            )

        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        if width <= 0 or height <= 0:
            return AgentResult(
                success=False,
                error_code="INVALID_DIMENSIONS",
                message="Could not determine valid video dimensions.",
            )

        video_meta = VideoMetadata(
            path=str(video_path.resolve()),
            file_hash=compute_file_sha256(video_path),
            duration_seconds=round(duration, 3),
            width=width,
            height=height,
            fps=parse_fps(video_stream.get("r_frame_rate")),
            has_audio=audio_stream is not None,
            audio_codec=audio_stream.get("codec_name") if audio_stream else None,
            video_codec=str(video_stream.get("codec_name") or "unknown"),
            file_size_bytes=file_size,
        )

        manifest = JobManifest(
            job_id=job_id,
            video=video_meta,
            campaign=campaign,
            subtitle_override_path=(
                str(subtitle_override_path.resolve()) if subtitle_override_path else None
            ),
        )
        manifest_path = save_contract(manifest, job_dir / "job_manifest.json")
        return AgentResult(
            success=True,
            message="Input video and campaign rules validated.",
            artifacts={"job_manifest": str(manifest_path)},
        )
