"""Milestone 4 tests: Free OpenRouter gate, Creative Director, and full Supervisor run."""

from __future__ import annotations

from pathlib import Path

from agents.creative_director import CreativeDirectorAgent
from agents.supervisor import SupervisorAgent
from core.config import Settings, load_settings
from core.contracts import load_contract
from core.database import Database
from core.ffmpeg_utils import run_subprocess
from core.models import CreativeBrief, JobStatus


def _make_sample_video(target: Path, duration: int = 6) -> None:
    proc = run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=1280x720:rate=30:duration={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(target),
        ]
    )
    assert proc.returncode == 0, proc.stderr


def test_full_supervisor_pipeline_without_paid_api(tmp_path: Path) -> None:
    """Supervisor runs all 10 agents end-to-end using zero-API template fallback."""
    settings = load_settings()
    ws = tmp_path / "workspace"
    ws.mkdir()
    db = Database(ws / "app.db")

    src_video = tmp_path / "stream.mp4"
    _make_sample_video(src_video, duration=6)

    job_dir = ws / "jobs" / "job_e2e"
    campaign = {
        "coin_name": "Dogecoin",
        "ticker": "DOGE",
        "cta_text": "Check the chart",
        "min_clip_seconds": 3.0,
        "max_clip_seconds": 15.0,
        "max_clips": 1,
    }
    db.create_job(
        job_id="job_e2e",
        coin_name="Dogecoin",
        ticker="$DOGE",
        source_video_path=str(src_video),
        job_dir=str(job_dir),
        campaign_dict=campaign,
    )

    sup = SupervisorAgent(settings, db, ws)
    final_status = sup.run_job("job_e2e")
    assert final_status == JobStatus.COMPLETED

    brief = load_contract(CreativeBrief, job_dir / "creative_brief.json")
    assert brief.generation_mode == "deterministic_template"
    assert (job_dir / "creative_prompt.txt").exists()
    assert (ws / "outputs" / "job_e2e" / "doge_clip_01.mp4").exists()
    assert (ws / "outputs" / "job_e2e" / "delivery_manifest.json").exists()


def test_openrouter_mocked_free_model_used_when_approved(tmp_path: Path, monkeypatch) -> None:
    """When explicitly approved with a free model, CreativeDirector uses the free client."""
    settings = Settings()
    settings.openrouter.explicitly_approved = True
    settings.openrouter.selected_free_model = "meta-llama/llama-3.3-70b-instruct:free"

    class FakeClient:
        def chat_json(self, sys_p: str, usr_p: str):
            return (
                {
                    "clips": [
                        {
                            "start": 0.5,
                            "end": 5.0,
                            "hook_title": "DOGE BREAKOUT LIVE",
                            "angle": "breakout",
                            "social_caption": "$DOGE momentum just flipped bullish.",
                        }
                    ]
                },
                "meta-llama/llama-3.3-70b-instruct:free",
            )

    ws = tmp_path / "workspace"
    ws.mkdir()
    db = Database(ws / "app.db")
    src_video = tmp_path / "stream2.mp4"
    _make_sample_video(src_video, duration=6)
    job_dir = ws / "jobs" / "job_or"
    campaign = {
        "coin_name": "Dogecoin",
        "ticker": "DOGE",
        "min_clip_seconds": 3.0,
        "max_clip_seconds": 10.0,
        "max_clips": 1,
    }
    db.create_job(
        job_id="job_or",
        coin_name="Dogecoin",
        ticker="$DOGE",
        source_video_path=str(src_video),
        job_dir=str(job_dir),
        campaign_dict=campaign,
    )

    sup = SupervisorAgent(settings, db, ws)
    sup.creative_director = CreativeDirectorAgent(settings, client=FakeClient())  # type: ignore[arg-type]
    final_status = sup.run_job("job_or")
    assert final_status == JobStatus.COMPLETED

    brief = load_contract(CreativeBrief, job_dir / "creative_brief.json")
    assert brief.generation_mode == "openrouter_free"
    assert brief.model_used == "meta-llama/llama-3.3-70b-instruct:free"
    assert brief.clips[0].hook_title == "DOGE BREAKOUT LIVE"
