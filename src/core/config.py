"""Configuration loading and strict zero-paid-AI guardrails."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ConfigError(RuntimeError):
    """Raised when configuration violates safety or zero-budget rules."""


class AppSettings(BaseModel):
    """Local server and workspace settings."""

    host: str = "127.0.0.1"
    port: int = 8787
    workspace_dir: str = "workspace"


class FFmpegSettings(BaseModel):
    """Deterministic FFmpeg encoding defaults."""

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    preset: str = "veryfast"
    crf: int = Field(default=22, ge=14, le=32)
    threads: int = Field(default=4, ge=1, le=16)
    target_width: int = 1080
    target_height: int = 1920
    target_fps: int = 30
    target_lufs: float = -14.0


class WhisperSettings(BaseModel):
    """Local offline speech-to-text settings."""

    enabled: bool = True
    model_size: str = "tiny"
    compute_type: str = "int8"
    language: str = "en"
    cpu_threads: int = Field(default=4, ge=1, le=16)


class PipelineSettings(BaseModel):
    """Pipeline execution limits."""

    max_clips_per_job: int = Field(default=3, ge=1, le=5)
    max_revisions_per_clip: int = Field(default=2, ge=0, le=5)
    default_layout: str = "blur_bg"
    cleanup_temp_wav: bool = True


class OpenRouterSettings(BaseModel):
    """Strictly gated free-only OpenRouter settings."""

    explicitly_approved: bool = False
    api_key_env: str = "OPENROUTER_API_KEY"
    selected_free_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    allow_fallbacks: bool = False
    require_zero_cost: bool = True
    max_transcript_chars: int = Field(default=12000, ge=1000, le=40000)
    timeout_seconds: int = Field(default=45, ge=5, le=120)

    @model_validator(mode="after")
    def enforce_zero_paid_guardrails(self) -> "OpenRouterSettings":
        """Reject any configuration that permits paid fallback or non-free models."""
        if self.allow_fallbacks:
            raise ConfigError("allow_fallbacks must remain false to guarantee zero cost.")
        if not self.require_zero_cost:
            raise ConfigError("require_zero_cost must remain true.")
        if self.explicitly_approved and not self.selected_free_model.endswith(":free"):
            raise ConfigError(
                f"Model '{self.selected_free_model}' is not a ':free' OpenRouter model."
            )
        return self


class Settings(BaseModel):
    """Top-level application configuration."""

    app: AppSettings = Field(default_factory=AppSettings)
    ffmpeg: FFmpegSettings = Field(default_factory=FFmpegSettings)
    whisper: WhisperSettings = Field(default_factory=WhisperSettings)
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)


def get_project_root() -> Path:
    """Resolve the repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_json_file(path: Path) -> dict[str, Any]:
    """Read and parse a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_free_model_allowlist(root: Path | None = None) -> list[str]:
    """Load the explicit allowlist of approved OpenRouter ':free' models."""
    base = root or get_project_root()
    allowlist_path = base / "configs" / "openrouter_free_models.json"
    if not allowlist_path.exists():
        return []
    data = load_json_file(allowlist_path)
    models = data.get("allowed_free_models", [])
    return [str(m) for m in models if str(m).endswith(":free")]


def load_settings(root: Path | None = None) -> Settings:
    """Load local settings override if present, else fall back to example settings."""
    base = root or get_project_root()
    local_cfg = base / "configs" / "settings.local.json"
    example_cfg = base / "configs" / "settings.example.json"
    cfg_path = local_cfg if local_cfg.exists() else example_cfg

    raw: dict[str, Any] = load_json_file(cfg_path) if cfg_path.exists() else {}
    try:
        settings = Settings.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"Invalid configuration in {cfg_path}: {exc}") from exc

    if settings.openrouter.explicitly_approved:
        allowlist = load_free_model_allowlist(base)
        if allowlist and settings.openrouter.selected_free_model not in allowlist:
            raise ConfigError(
                f"Selected model '{settings.openrouter.selected_free_model}' "
                "is not in configs/openrouter_free_models.json allowlist."
            )
    return settings


def load_style_preset(name: str, root: Path | None = None) -> dict[str, Any]:
    """Load a visual style preset JSON by name, falling back to meme_bold."""
    base = root or get_project_root()
    preset_dir = base / "configs" / "style_presets"
    candidate = preset_dir / f"{name}.json"
    if not candidate.exists():
        candidate = preset_dir / "meme_bold.json"
    return load_json_file(candidate)


def resolve_workspace_dir(settings: Settings, root: Path | None = None) -> Path:
    """Resolve and create workspace directory paths."""
    base = root or get_project_root()
    ws = Path(settings.app.workspace_dir)
    if not ws.is_absolute():
        ws = base / ws
    for sub in ("cache", "jobs", "outputs", "uploads"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    return ws


def get_openrouter_api_key(settings: Settings) -> str | None:
    """Return OpenRouter API key from environment only if explicitly approved."""
    if not settings.openrouter.explicitly_approved:
        return None
    key = os.environ.get(settings.openrouter.api_key_env, "").strip()
    return key or None
