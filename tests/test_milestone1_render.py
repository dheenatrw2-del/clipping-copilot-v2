"""Milestone 1 integration test: Input -> Visual Designer -> Planner -> FFmpeg Render."""

from __future__ import annotations

from pathlib import Path

from agents.editing_agent import EditingAgent
from agents.editing_planner import EditingPlannerAgent
from agents.input_agent import InputAgent
from agents.visual_designer import VisualDesignerAgent
from core.config import load_settings
from core.contracts import load_contract
from core.ffmpeg_utils import probe_media, run_subprocess
from core.models import ClipCandidate, JobManifest, LayoutMode, TranscriptSegment


def _make_sample_video(target: Path, duration: int = 6) -> None:
    """Create a tiny 16:9 test video with audio using FFmpeg lavfi."""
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


def test_deterministic_render_pipeline(tmp_path: Path) -> None:
    """Render a vertical 1080x1920 memecoin clip from a synthesized 16:9 input."""
    settings = load_settings()
    src_video = tmp_path / "source.mp4"
    _make_sample_video(src_video, duration=6)

    job_dir = tmp_path / "job_m1"
    input_agent = InputAgent(settings)
    res = input_agent.run(
        job_id="job_m1",
        job_dir=job_dir,
        video_path=src_video,
        campaign_data={
            "coin_name": "DogWifHat",
            "ticker": "wif",
            "cta_text": "Join the pack",
            "min_clip_seconds": 3.0,
            "max_clip_seconds": 20.0,
        },
    )
    assert res.success, res.message
    manifest = load_contract(JobManifest, job_dir / "job_manifest.json")

    clip = ClipCandidate(
        clip_id="clip_01",
        start=0.5,
        end=5.5,
        hook_title="THIS MEMECOIN CALL WENT INSANE",
        layout=LayoutMode.BLUR_BG,
    )
    segments = [
        TranscriptSegment(start=0.5, end=2.8, text="Watch what happens to WIF right now"),
        TranscriptSegment(start=2.9, end=5.4, text="Community energy is unstoppable"),
    ]

    clip_dir = job_dir / "clips" / "clip_01"
    designer = VisualDesignerAgent(settings)
    bundle = designer.build_bundle(
        manifest=manifest,
        clip=clip,
        segments=segments,
        clip_dir=clip_dir,
    )
    assert Path(bundle.banner_path).exists()
    assert Path(bundle.ticker_path).exists()
    assert Path(bundle.ass_subtitle_path).exists()

    planner = EditingPlannerAgent(settings)
    plan = planner.create_plan(
        manifest=manifest,
        clip=clip,
        bundle=bundle,
        clip_dir=clip_dir,
    )

    editor = EditingAgent(settings)
    render_res = editor.render(plan, job_dir / "logs")
    assert render_res.success, render_res.message

    probed = probe_media(Path(plan.output_path))
    v_stream = next(s for s in probed["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in probed["streams"] if s["codec_type"] == "audio")
    assert int(v_stream["width"]) == 1080
    assert int(v_stream["height"]) == 1920
    assert a_stream["codec_name"] == "aac"
    dur = float(probed["format"]["duration"])
    assert 4.5 <= dur <= 5.5
