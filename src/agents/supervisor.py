"""Agent 1: Supervisor Agent — deterministic pipeline state machine and job runner."""

from __future__ import annotations

import json
from pathlib import Path

from agents.creative_director import CreativeDirectorAgent
from agents.delivery_agent import DeliveryAgent
from agents.editing_agent import EditingAgent
from agents.editing_planner import EditingPlannerAgent
from agents.input_agent import InputAgent
from agents.quality_inspector import QualityInspectorAgent
from agents.revision_agent import RevisionAgent
from agents.video_analyst import VideoAnalystAgent
from agents.visual_designer import VisualDesignerAgent
from core.config import Settings
from core.contracts import load_contract, save_contract
from core.database import Database
from core.models import (
    ClipCandidate,
    CreativeBrief,
    JobManifest,
    JobStatus,
    QAReport,
    VideoAnalysis,
)


class SupervisorAgent:
    """Orchestrates all worker agents for a job and updates SQLite state."""

    def __init__(self, settings: Settings, db: Database, workspace_dir: Path) -> None:
        self.settings = settings
        self.db = db
        self.workspace_dir = workspace_dir

        self.input_agent = InputAgent(settings)
        self.video_analyst = VideoAnalystAgent(settings)
        self.creative_director = CreativeDirectorAgent(settings)
        self.visual_designer = VisualDesignerAgent(settings)
        self.editing_planner = EditingPlannerAgent(settings)
        self.editing_agent = EditingAgent(settings)
        self.quality_inspector = QualityInspectorAgent(settings)
        self.revision_agent = RevisionAgent(settings)
        self.delivery_agent = DeliveryAgent(settings)

    def _emit(
        self,
        job_id: str,
        step: str,
        progress: int,
        message: str,
        *,
        level: str = "info",
        status: JobStatus | None = None,
    ) -> None:
        """Update job row and append live progress event."""
        self.db.update_job(
            job_id,
            status=status,
            current_step=step,
            progress=progress,
        )
        self.db.add_event(job_id, step, level, progress, message)

    def _process_single_clip(
        self,
        *,
        manifest: JobManifest,
        analysis: VideoAnalysis,
        clip: ClipCandidate,
        job_dir: Path,
        start_revision: int = 0,
    ) -> tuple[bool, ClipCandidate, Path | None, QAReport | None]:
        """Run Visual -> Plan -> Render -> QA -> Revision loop for one clip."""
        clip_dir = job_dir / "clips" / clip.clip_id
        current_clip = clip.model_copy(deep=True)
        revision = start_revision
        audio_gain_db = 0.0

        bundle = self.visual_designer.build_bundle(
            manifest=manifest,
            clip=current_clip,
            segments=analysis.segments,
            clip_dir=clip_dir,
        )

        while True:
            self.db.upsert_clip_state(
                manifest.job_id,
                current_clip.clip_id,
                status=f"RENDERING_REV_{revision}",
                revision=revision,
                hook_title=current_clip.hook_title,
            )

            plan = self.editing_planner.create_plan(
                manifest=manifest,
                clip=current_clip,
                bundle=bundle,
                clip_dir=clip_dir,
                revision=revision,
                audio_gain_db=audio_gain_db,
            )

            render_res = self.editing_agent.render(plan, job_dir / "logs")
            if not render_res.success:
                self.db.upsert_clip_state(
                    manifest.job_id,
                    current_clip.clip_id,
                    status="RENDER_FAILED",
                    revision=revision,
                    hook_title=current_clip.hook_title,
                    qa_passed=False,
                    qa_summary=render_res.message,
                )
                return False, current_clip, None, None

            report = self.quality_inspector.inspect(
                manifest=manifest,
                clip=current_clip,
                plan=plan,
                clip_dir=clip_dir,
            )
            summary = "Passed all QA checks." if report.passed else "; ".join(
                f"{i.code}: {i.message}" for i in report.issues
            )

            if report.passed:
                self.db.upsert_clip_state(
                    manifest.job_id,
                    current_clip.clip_id,
                    status="APPROVED",
                    revision=revision,
                    hook_title=current_clip.hook_title,
                    render_path=plan.output_path,
                    qa_passed=True,
                    qa_summary=summary,
                )
                return True, current_clip, Path(plan.output_path), report

            decision = self.revision_agent.propose_fix(
                manifest=manifest,
                clip=current_clip,
                plan=plan,
                report=report,
            )
            self.db.add_event(
                manifest.job_id,
                "revision_agent",
                "warning",
                70,
                f"[{current_clip.clip_id} rev{revision}] {decision.notes}",
            )

            if decision.action == "ESCALATE":
                self.db.upsert_clip_state(
                    manifest.job_id,
                    current_clip.clip_id,
                    status="NEEDS_HUMAN_REVIEW",
                    revision=revision,
                    hook_title=current_clip.hook_title,
                    render_path=plan.output_path,
                    qa_passed=False,
                    qa_summary=summary,
                )
                return False, current_clip, Path(plan.output_path), report

            current_clip = decision.updated_clip
            audio_gain_db = decision.audio_gain_db
            revision += 1

            if decision.action == "REBUILD_VISUALS":
                bundle = self.visual_designer.build_bundle(
                    manifest=manifest,
                    clip=current_clip,
                    segments=analysis.segments,
                    clip_dir=clip_dir,
                )

    def run_job(self, job_id: str) -> JobStatus:
        """Execute the full V2 clipping pipeline for a queued job."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Unknown job_id: {job_id}")

        job_dir = Path(job["job_dir"])
        campaign_dict = json.loads(job["campaign_json"])
        video_path = Path(job["source_video_path"])
        sub_override = (
            Path(job["subtitle_override_path"]) if job.get("subtitle_override_path") else None
        )

        try:
            self._emit(
                job_id,
                "input_agent",
                10,
                "Validating source video and campaign rules...",
                status=JobStatus.RUNNING,
            )
            in_res = self.input_agent.run(
                job_id=job_id,
                job_dir=job_dir,
                video_path=video_path,
                campaign_data=campaign_dict,
                subtitle_override_path=sub_override,
            )
            if not in_res.success:
                self.db.update_job(
                    job_id,
                    status=JobStatus.FAILED,
                    current_step="input_agent",
                    progress=10,
                    error_message=in_res.message,
                )
                self.db.add_event(job_id, "input_agent", "error", 10, in_res.message)
                return JobStatus.FAILED

            manifest = load_contract(JobManifest, job_dir / "job_manifest.json")

            self._emit(
                job_id,
                "video_analyst",
                25,
                "Analyzing audio energy, silences, scenes, and speech...",
            )
            ana_res = self.video_analyst.run(
                manifest=manifest,
                job_dir=job_dir,
                cache_dir=self.workspace_dir / "cache",
            )
            if not ana_res.success:
                self.db.update_job(
                    job_id,
                    status=JobStatus.FAILED,
                    current_step="video_analyst",
                    progress=25,
                    error_message=ana_res.message,
                )
                self.db.add_event(job_id, "video_analyst", "error", 25, ana_res.message)
                return JobStatus.FAILED

            analysis = load_contract(VideoAnalysis, job_dir / "analysis.json")
            self._emit(job_id, "video_analyst", 40, ana_res.message)

            self._emit(job_id, "creative_director", 50, "Selecting top clips and writing hooks...")
            brief, cd_note = self.creative_director.run(
                manifest=manifest,
                analysis=analysis,
                job_dir=job_dir,
            )
            self._emit(job_id, "creative_director", 55, cd_note)

            approved_items = []
            escalated_count = 0
            total_clips = max(1, len(brief.clips))

            for idx, clip in enumerate(brief.clips, start=1):
                pct = 55 + int((idx / total_clips) * 35)
                self._emit(
                    job_id,
                    "editing_pipeline",
                    pct - 10,
                    f"Rendering & inspecting {clip.clip_id} ({idx}/{total_clips})...",
                )
                passed, final_clip, mp4_path, report = self._process_single_clip(
                    manifest=manifest,
                    analysis=analysis,
                    clip=clip,
                    job_dir=job_dir,
                )
                if passed and mp4_path is not None and report is not None:
                    approved_items.append((final_clip, mp4_path, report))
                else:
                    escalated_count += 1

            if not approved_items:
                msg = "No clips passed automated QA after revision cap; human review required."
                self.db.update_job(
                    job_id,
                    status=JobStatus.NEEDS_HUMAN_REVIEW,
                    current_step="needs_human_review",
                    progress=90,
                    error_message=msg,
                )
                self.db.add_event(job_id, "qa_escalation", "warning", 90, msg)
                return JobStatus.NEEDS_HUMAN_REVIEW

            self._emit(job_id, "delivery_agent", 95, "Packaging approved clips for delivery...")
            del_res = self.delivery_agent.deliver(
                manifest=manifest,
                approved_items=approved_items,
                job_dir=job_dir,
                outputs_root=self.workspace_dir / "outputs",
            )
            if not del_res.success:
                self.db.update_job(
                    job_id,
                    status=JobStatus.FAILED,
                    current_step="delivery_agent",
                    progress=95,
                    error_message=del_res.message,
                )
                return JobStatus.FAILED

            final_status = (
                JobStatus.NEEDS_HUMAN_REVIEW if escalated_count > 0 else JobStatus.COMPLETED
            )
            final_msg = (
                f"{del_res.message} ({escalated_count} clip(s) need review)."
                if escalated_count > 0
                else del_res.message
            )
            self._emit(job_id, "completed", 100, final_msg, status=final_status)
            return final_status

        except Exception as exc:
            self.db.update_job(
                job_id,
                status=JobStatus.FAILED,
                current_step="supervisor_error",
                error_message=str(exc),
            )
            self.db.add_event(job_id, "supervisor", "error", 0, f"Unexpected error: {exc}")
            return JobStatus.FAILED

    def rerender_clip(
        self,
        job_id: str,
        clip_id: str,
        *,
        hook_title: str | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> bool:
        """Re-render a single clip with user-tweaked hook/timestamps using cached analysis."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Unknown job_id: {job_id}")
        job_dir = Path(job["job_dir"])
        manifest = load_contract(JobManifest, job_dir / "job_manifest.json")
        analysis = load_contract(VideoAnalysis, job_dir / "analysis.json")
        brief = load_contract(CreativeBrief, job_dir / "creative_brief.json")

        target_clip = next((c for c in brief.clips if c.clip_id == clip_id), None)
        if target_clip is None:
            raise ValueError(f"Clip '{clip_id}' not found in creative_brief.json")

        if hook_title is not None and hook_title.strip():
            target_clip.hook_title = hook_title.strip()[:95]
        if start is not None:
            target_clip.start = max(0.0, float(start))
        if end is not None:
            target_clip.end = min(manifest.video.duration_seconds, float(end))

        save_contract(brief, job_dir / "creative_brief.json")

        existing_clips = {c["clip_id"]: c for c in self.db.list_clips(job_id)}
        next_rev = int(existing_clips.get(clip_id, {}).get("revision", 0)) + 1

        passed, updated_clip, mp4_path, report = self._process_single_clip(
            manifest=manifest,
            analysis=analysis,
            clip=target_clip,
            job_dir=job_dir,
            start_revision=next_rev,
        )
        if passed and mp4_path is not None and report is not None:
            self.delivery_agent.deliver(
                manifest=manifest,
                approved_items=[(updated_clip, mp4_path, report)],
                job_dir=job_dir,
                outputs_root=self.workspace_dir / "outputs",
            )
            self._emit(
                job_id,
                "completed",
                100,
                f"Re-rendered {clip_id} passed QA and was delivered.",
                status=JobStatus.COMPLETED,
            )
        return passed
