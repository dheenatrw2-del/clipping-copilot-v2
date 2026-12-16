"""Agent 6: Editing Planner Agent — deterministic EditPlan blueprint builder."""

from __future__ import annotations

from pathlib import Path

from core.config import Settings
from core.contracts import save_contract
from core.models import ClipCandidate, EditPlan, JobManifest, OverlayItem, VisualBundle


class EditingPlannerAgent:
    """Computes exact render timings, dimensions, and overlay windows without AI."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def create_plan(
        self,
        *,
        manifest: JobManifest,
        clip: ClipCandidate,
        bundle: VisualBundle,
        clip_dir: Path,
        revision: int = 0,
        audio_gain_db: float = 0.0,
    ) -> EditPlan:
        """Build and persist an unambiguous EditPlan for Editing Agent."""
        video_dur = manifest.video.duration_seconds
        trim_start = max(0.0, round(clip.start, 3))
        trim_end = min(video_dur, round(clip.end, 3))

        if trim_end <= trim_start:
            trim_start = 0.0
            trim_end = min(video_dur, manifest.campaign.max_clip_seconds)

        clip_dur = round(trim_end - trim_start, 3)

        clamped_overlays: list[OverlayItem] = []
        for ov in bundle.overlays:
            ov_start = max(0.0, min(ov.start, max(0.0, clip_dur - 0.1)))
            ov_end = max(ov_start + 0.1, min(ov.end, clip_dur))
            clamped_overlays.append(
                OverlayItem(
                    kind=ov.kind,
                    image_path=ov.image_path,
                    x=ov.x,
                    y=ov.y,
                    start=round(ov_start, 3),
                    end=round(ov_end, 3),
                )
            )

        render_dir = clip_dir / "renders"
        render_dir.mkdir(parents=True, exist_ok=True)
        output_path = render_dir / f"{clip.clip_id}_rev{revision}.mp4"

        plan = EditPlan(
            clip_id=clip.clip_id,
            revision=revision,
            source_video=manifest.video.path,
            trim_start=trim_start,
            trim_end=trim_end,
            layout=clip.layout or manifest.campaign.layout,
            target_width=self.settings.ffmpeg.target_width,
            target_height=self.settings.ffmpeg.target_height,
            target_fps=self.settings.ffmpeg.target_fps,
            target_lufs=self.settings.ffmpeg.target_lufs,
            audio_gain_db=audio_gain_db,
            has_audio=manifest.video.has_audio,
            ass_subtitle_path=bundle.ass_subtitle_path,
            overlays=clamped_overlays,
            output_path=str(output_path.resolve()),
        )
        save_contract(plan, clip_dir / "edit_plan.json")
        return plan
