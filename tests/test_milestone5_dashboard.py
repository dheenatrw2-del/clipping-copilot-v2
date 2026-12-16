"""Milestone 5 tests: Flask dashboard routes, job creation, media streaming, and settings guardrails."""

from __future__ import annotations

from pathlib import Path

from core.config import Settings
from core.database import Database
from core.ffmpeg_utils import run_subprocess
from dashboard.app import create_app


def _make_sample_video(target: Path, duration: int = 4) -> None:
    proc = run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=640x360:rate=24:duration={duration}",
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


def test_dashboard_routes_and_guardrails(tmp_path: Path) -> None:
    """Dashboard creates jobs, streams MP4 previews, and rejects non-free models in settings."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "openrouter_free_models.json").write_text(
        '{"allowed_free_models": ["meta-llama/llama-3.3-70b-instruct:free"]}',
        encoding="utf-8",
    )

    ws = tmp_path / "workspace"
    db = Database(ws / "app.db")
    settings = Settings()

    app = create_app(settings=settings, db=db, workspace_dir=ws, project_root=root)
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"Create New Clipping Job" in r_home.data

    sample_mp4 = tmp_path / "input.mp4"
    _make_sample_video(sample_mp4)

    r_post = client.post(
        "/jobs",
        data={
            "local_video_path": str(sample_mp4),
            "coin_name": "Mog Coin",
            "ticker": "MOG",
            "min_clip_seconds": "3",
            "max_clip_seconds": "15",
            "max_clips": "1",
        },
        follow_redirects=False,
    )
    assert r_post.status_code == 302
    job_url = r_post.headers["Location"]
    job_id = job_url.rstrip("/").split("/")[-1]

    r_detail = client.get(job_url)
    assert r_detail.status_code == 200
    assert b"Mog Coin" in r_detail.data

    # Register a rendered clip and verify media streaming works.
    db.upsert_clip_state(
        job_id,
        "clip_01",
        status="APPROVED",
        revision=0,
        hook_title="MOG TEST",
        render_path=str(sample_mp4),
        qa_passed=True,
    )
    r_media = client.get(f"/media/{job_id}/clip_01")
    assert r_media.status_code == 200

    # Attempt to save an unapproved paid model -> must redirect with error and NOT write config.
    r_bad_cfg = client.post(
        "/settings",
        data={
            "openrouter_approved": "on",
            "selected_free_model": "openai/gpt-4o",
            "default_layout": "blur_bg",
            "max_revisions_per_clip": "2",
        },
        follow_redirects=True,
    )
    assert r_bad_cfg.status_code == 200
    assert not (root / "configs" / "settings.local.json").exists()
