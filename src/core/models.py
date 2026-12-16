"""Strict Pydantic data contracts shared across all Clipping Copilot V2 agents."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class JobStatus(str, Enum):
    """Lifecycle states of a clipping job."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    CANCELLED = "CANCELLED"


class LayoutMode(str, Enum):
    """Supported 9:16 vertical framing modes."""

    BLUR_BG = "blur_bg"
    CENTER_CROP = "center_crop"


class CampaignRequirements(BaseModel):
    """User-supplied campaign rules and branding metadata."""

    coin_name: str = Field(..., min_length=1, max_length=80)
    ticker: str = Field(..., min_length=1, max_length=20)
    cta_text: str = Field(default="DYOR | Not Financial Advice", max_length=120)
    required_disclaimer: str = Field(default="", max_length=160)
    hashtags: list[str] = Field(default_factory=lambda: ["#memecoin", "#crypto"])
    banned_words: list[str] = Field(default_factory=list)
    min_clip_seconds: float = Field(default=10.0, ge=3.0, le=180.0)
    max_clip_seconds: float = Field(default=45.0, ge=5.0, le=300.0)
    max_clips: int = Field(default=3, ge=1, le=5)
    style_preset: str = Field(default="meme_bold", min_length=1, max_length=40)
    layout: LayoutMode = Field(default=LayoutMode.BLUR_BG)
    logo_path: str | None = None

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        """Ensure ticker starts with '$' and is uppercase."""
        cleaned = value.strip().lstrip("$").upper()
        if not cleaned:
            raise ValueError("Ticker cannot be empty.")
        return f"${cleaned}"

    @field_validator("max_clip_seconds")
    @classmethod
    def validate_clip_bounds(cls, max_val: float, info: Any) -> float:
        """Ensure max_clip_seconds is greater than min_clip_seconds."""
        min_val = info.data.get("min_clip_seconds", 10.0)
        if max_val <= min_val:
            raise ValueError("max_clip_seconds must be greater than min_clip_seconds.")
        return max_val


class VideoMetadata(BaseModel):
    """Technical metadata probed from the user's input video."""

    path: str
    file_hash: str
    duration_seconds: float = Field(..., gt=0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0)
    has_audio: bool
    audio_codec: str | None = None
    video_codec: str
    file_size_bytes: int = Field(..., gt=0)


class JobManifest(BaseModel):
    """Contract produced by Input Agent and consumed downstream."""

    job_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    video: VideoMetadata
    campaign: CampaignRequirements
    subtitle_override_path: str | None = None


class TranscriptSegment(BaseModel):
    """Single timestamped speech segment."""

    start: float = Field(..., ge=0)
    end: float = Field(..., gt=0)
    text: str


class EnergyPeak(BaseModel):
    """High-energy window discovered from audio loudness or scene changes."""

    start: float = Field(..., ge=0)
    end: float = Field(..., gt=0)
    peak_score: float = Field(..., ge=0)
    reason: str


class SilenceInterval(BaseModel):
    """Detected silence span in the source audio."""

    start: float = Field(..., ge=0)
    end: float = Field(..., gt=0)
    duration: float = Field(..., gt=0)


class VideoAnalysis(BaseModel):
    """Contract produced by Video Analyst Agent."""

    job_id: str
    video_hash: str
    transcript_source: str = Field(..., pattern="^(faster_whisper|user_srt|none)$")
    no_speech_mode: bool = False
    segments: list[TranscriptSegment] = Field(default_factory=list)
    energy_peaks: list[EnergyPeak] = Field(default_factory=list)
    silences: list[SilenceInterval] = Field(default_factory=list)
    scene_cuts: list[float] = Field(default_factory=list)


class ClipCandidate(BaseModel):
    """Single proposed clip selected by Creative Director Agent."""

    clip_id: str
    start: float = Field(..., ge=0)
    end: float = Field(..., gt=0)
    hook_title: str = Field(..., min_length=1, max_length=100)
    angle: str = Field(default="hype", max_length=80)
    social_caption: str = Field(default="", max_length=500)
    style_preset: str = Field(default="meme_bold")
    layout: LayoutMode = Field(default=LayoutMode.BLUR_BG)


class CreativeBrief(BaseModel):
    """Contract produced by Creative Director Agent."""

    job_id: str
    generation_mode: str = Field(
        ...,
        pattern="^(openrouter_free|manual_json|deterministic_template)$",
    )
    model_used: str | None = None
    clips: list[ClipCandidate] = Field(default_factory=list)


class OverlayItem(BaseModel):
    """Positioned PNG overlay inside the rendered 9:16 frame."""

    kind: str
    image_path: str
    x: int
    y: int
    start: float = Field(..., ge=0)
    end: float = Field(..., gt=0)


class VisualBundle(BaseModel):
    """Contract produced by Visual Designer Agent for one clip."""

    clip_id: str
    banner_path: str
    ticker_path: str
    cta_path: str | None = None
    ass_subtitle_path: str
    overlays: list[OverlayItem] = Field(default_factory=list)


class EditPlan(BaseModel):
    """Exact deterministic render recipe produced by Editing Planner Agent."""

    clip_id: str
    revision: int = Field(default=0, ge=0)
    source_video: str
    trim_start: float = Field(..., ge=0)
    trim_end: float = Field(..., gt=0)
    layout: LayoutMode = Field(default=LayoutMode.BLUR_BG)
    target_width: int = 1080
    target_height: int = 1920
    target_fps: int = 30
    target_lufs: float = -14.0
    audio_gain_db: float = 0.0
    has_audio: bool = True
    ass_subtitle_path: str
    overlays: list[OverlayItem] = Field(default_factory=list)
    output_path: str


class QAIssue(BaseModel):
    """Single machine-readable failure reported by Quality Inspector Agent."""

    code: str
    severity: str = Field(default="error", pattern="^(error|warning)$")
    message: str
    metric: dict[str, Any] = Field(default_factory=dict)


class QAReport(BaseModel):
    """Contract produced by Quality Inspector Agent for one rendered clip."""

    clip_id: str
    revision: int = 0
    passed: bool
    measured_duration: float = 0.0
    measured_width: int = 0
    measured_height: int = 0
    mean_volume_db: float | None = None
    max_volume_db: float | None = None
    black_intervals: list[tuple[float, float]] = Field(default_factory=list)
    freeze_intervals: list[tuple[float, float]] = Field(default_factory=list)
    issues: list[QAIssue] = Field(default_factory=list)


class DeliveryItem(BaseModel):
    """Packaged deliverable metadata for a single approved clip."""

    clip_id: str
    final_video_path: str
    caption_file_path: str
    hook_title: str
    duration_seconds: float
    qa_passed: bool


class DeliveryManifest(BaseModel):
    """Final contract produced by Delivery Agent."""

    job_id: str
    delivered_at: str = Field(default_factory=utc_now_iso)
    items: list[DeliveryItem] = Field(default_factory=list)
    summary_notes: str = ""


class AgentResult(BaseModel):
    """Standardized return object from every worker agent to Supervisor."""

    success: bool
    message: str
    error_code: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
