"""Milestone 2 tests: VideoAnalystAgent energy detection, SRT parsing, and hash caching."""

from __future__ import annotations

from pathlib import Path

from agents.input_agent import InputAgent
from agents.video_analyst import VideoAnalystAgent
from core.config import load_settings
from core.contracts import load_contract
from core.ffmpeg_utils import run_subprocess
from core.models import JobManifest, VideoAnalysis


def _make_sample_video(target: Path, duration: int = 5) -> None:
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
            f"sine=frequency=520:duration={duration}",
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


def test_video_analyst_with_srt_and_cache(tmp_path: Path) -> None:
    """VideoAnalyst parses user SRT, detects audio energy, cleans WAV, and caches by hash."""
    settings = load_settings()
    src_video = tmp_path / "clip_src.mp4"
    _make_sample_video(src_video, duration=5)

    srt_file = tmp_path / "subs.srt"
    srt_file.write_text(
        "1\n00:00:00,200 --> 00:00:02,400\nThis coin is breaking out now\n\n"
        "2\n00:00:02,500 --> 00:00:04,800\nCheck the volume spike\n",
        encoding="utf-8",
    )

    job1_dir = tmp_path / "job1"
    cache_dir = tmp_path / "cache"
    inp = InputAgent(settings)
    res_in = inp.run(
        job_id="job1",
        job_dir=job1_dir,
        video_path=src_video,
        campaign_data={"coin_name": "Bonk", "ticker": "BONK", "min_clip_seconds": 3.0, "max_clip_seconds": 15.0},
        subtitle_override_path=srt_file,
    )
    assert res_in.success, res_in.message
    manifest1 = load_contract(JobManifest, job1_dir / "job_manifest.json")

    analyst = VideoAnalystAgent(settings)
    res_a1 = analyst.run(manifest=manifest1, job_dir=job1_dir, cache_dir=cache_dir)
    assert res_a1.success, res_a1.message
    assert not (job1_dir / "temp_audio.wav").exists()

    analysis1 = load_contract(VideoAnalysis, job1_dir / "analysis.json")
    assert analysis1.transcript_source == "user_srt"
    assert len(analysis1.segments) == 2
    assert len(analysis1.energy_peaks) >= 1

    # Second job without SRT override should hit hash cache on identical video.
    job2_dir = tmp_path / "job2"
    res_in2 = inp.run(
        job_id="job2",
        job_dir=job2_dir,
        video_path=src_video,
        campaign_data={"coin_name": "Bonk", "ticker": "BONK", "min_clip_seconds": 3.0, "max_clip_seconds": 15.0},
    )
    assert res_in2.success
    manifest2 = load_contract(JobManifest, job2_dir / "job_manifest.json")
    res_a2 = analyst.run(manifest=manifest2, job_dir=job2_dir, cache_dir=cache_dir)
    assert res_a2.success
    assert res_a2.artifacts["cache_hit"] == "false"  # SRT job did not populate non-SRT cache yet

    # Third job with identical video hits cache.
    job3_dir = tmp_path / "job3"
    inp.run(
        job_id="job3",
        job_dir=job3_dir,
        video_path=src_video,
        campaign_data={"coin_name": "Bonk", "ticker": "BONK", "min_clip_seconds": 3.0, "max_clip_seconds": 15.0},
    )
    manifest3 = load_contract(JobManifest, job3_dir / "job_manifest.json")
    res_a3 = analyst.run(manifest=manifest3, job_dir=job3_dir, cache_dir=cache_dir)
    assert res_a3.success
    assert res_a3.artifacts["cache_hit"] == "true"
