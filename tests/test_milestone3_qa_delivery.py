"""Milestone 3 tests: QualityInspector, RevisionAgent retry cap, and DeliveryAgent."""

from __future__ import annotations

from pathlib import Path

from agents.delivery_agent import DeliveryAgent
from agents.editing_agent import EditingAgent
from agents.editing_planner import EditingPlannerAgent
from agents.input_agent import InputAgent
from agents.quality_inspector import QualityInspectorAgent
from agents.revision_agent import RevisionAgent
from agents.visual_designer import VisualDesignerAgent
from core.config import load_settings
from core.contracts import load_contract
from core.ffmpeg_utils import run_subprocess
from core.models import ClipCandidate, JobManifest, LayoutMode, TranscriptSegment


def _make_sample_video(target: Path, duration: int = 8) -> None:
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


def test_qa_revision_and_delivery_loop(tmp_path: Path) -> None:
    """Intentionally over-long clip triggers QA fail -> Revision trim -> QA pass -> Delivery."""
    settings = load_settings()
    src_video = tmp_path / "source.mp4"
    _make_sample_video(src_video, duration=8)

    job_dir = tmp_path / "job_m3"
    inp = InputAgent(settings)
    res = inp.run(
        job_id="job_m3",
        job_dir=job_dir,
        video_path=src_video,
        campaign_data={
            "coin_name": "Popcat",
            "ticker": "POPCAT",
            "min_clip_seconds": 3.0,
            "max_clip_seconds": 5.0,
            "banned_words": ["scam"],
        },
    )
    assert res.success, res.message
    manifest = load_contract(JobManifest, job_dir / "job_manifest.json")

    # Intentionally start with 7.0s duration (> max 5.0s) so QA fails on rev0.
    clip = ClipCandidate(
        clip_id="clip_01",
        start=0.0,
        end=7.0,
        hook_title="POPCAT MOMENTUM CHECK",
        social_caption="Big move on $POPCAT",
        layout=LayoutMode.CENTER_CROP,
    )
    clip_dir = job_dir / "clips" / "clip_01"

    designer = VisualDesignerAgent(settings)
    planner = EditingPlannerAgent(settings)
    editor = EditingAgent(settings)
    qa = QualityInspectorAgent(settings)
    reviser = RevisionAgent(settings)

    bundle = designer.build_bundle(
        manifest=manifest,
        clip=clip,
        segments=[TranscriptSegment(start=0.5, end=4.0, text="Popcat chart moving fast")],
        clip_dir=clip_dir,
    )
    plan0 = planner.create_plan(manifest=manifest, clip=clip, bundle=bundle, clip_dir=clip_dir, revision=0)
    assert editor.render(plan0, job_dir / "logs").success

    report0 = qa.inspect(manifest=manifest, clip=clip, plan=plan0, clip_dir=clip_dir)
    assert report0.passed is False
    assert any(i.code == "DURATION_TOO_LONG" for i in report0.issues)

    decision = reviser.propose_fix(manifest=manifest, clip=clip, plan=plan0, report=report0)
    assert decision.action == "REPLAN_RENDER"
    assert decision.updated_clip.end <= 5.0

    plan1 = planner.create_plan(
        manifest=manifest,
        clip=decision.updated_clip,
        bundle=bundle,
        clip_dir=clip_dir,
        revision=1,
        audio_gain_db=decision.audio_gain_db,
    )
    assert editor.render(plan1, job_dir / "logs").success

    report1 = qa.inspect(manifest=manifest, clip=decision.updated_clip, plan=plan1, clip_dir=clip_dir)
    assert report1.passed is True, [i.model_dump() for i in report1.issues]

    deliverer = DeliveryAgent(settings)
    del_res = deliverer.deliver(
        manifest=manifest,
        approved_items=[(decision.updated_clip, Path(plan1.output_path), report1)],
        job_dir=job_dir,
        outputs_root=tmp_path / "outputs",
    )
    assert del_res.success, del_res.message
    assert (tmp_path / "outputs" / "job_m3" / "popcat_clip_01.mp4").exists()
    assert (tmp_path / "outputs" / "job_m3" / "popcat_clip_01_post.txt").exists()
