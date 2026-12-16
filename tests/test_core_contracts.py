"""Milestone 0 tests: configuration guardrails, Pydantic contracts, and SQLite DB."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import ConfigError, OpenRouterSettings, load_settings
from core.database import Database
from core.models import CampaignRequirements


def test_openrouter_paid_fallback_is_rejected() -> None:
    """Configuration must reject paid fallbacks or non-free models."""
    with pytest.raises(ConfigError):
        OpenRouterSettings(explicitly_approved=True, allow_fallbacks=True)

    with pytest.raises(ConfigError):
        OpenRouterSettings(
            explicitly_approved=True,
            selected_free_model="openai/gpt-4o",
        )


def test_default_settings_load_cleanly() -> None:
    """Default example settings load with OpenRouter disabled by default."""
    settings = load_settings()
    assert settings.openrouter.explicitly_approved is False
    assert settings.openrouter.allow_fallbacks is False
    assert settings.ffmpeg.target_width == 1080
    assert settings.ffmpeg.target_height == 1920


def test_campaign_ticker_normalization() -> None:
    """Ticker is normalized to uppercase with leading '$'."""
    req = CampaignRequirements(coin_name="Pepe", ticker="pepe")
    assert req.ticker == "$PEPE"


def test_database_job_lifecycle(tmp_path: Path) -> None:
    """Database creates, updates, and fetches jobs and clip states."""
    db = Database(tmp_path / "test.db")
    db.create_job(
        job_id="job_001",
        coin_name="Pepe",
        ticker="$PEPE",
        source_video_path="sample.mp4",
        job_dir=str(tmp_path / "job_001"),
        campaign_dict={"coin_name": "Pepe", "ticker": "$PEPE"},
    )
    job = db.get_job("job_001")
    assert job is not None
    assert job["status"] == "QUEUED"

    db.upsert_clip_state(
        "job_001",
        "clip_01",
        status="RENDERED",
        revision=0,
        hook_title="PEPE TO THE MOON",
        qa_passed=True,
    )
    clips = db.list_clips("job_001")
    assert len(clips) == 1
    assert clips[0]["qa_passed"] == 1
