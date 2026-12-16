"""Localhost Flask dashboard connecting UI controls to SQLite and Supervisor."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from flask import (
    Flask,
    Response,
    abort,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from agents.supervisor import SupervisorAgent
from core.config import (
    ConfigError,
    Settings,
    get_project_root,
    load_free_model_allowlist,
    load_settings,
)
from core.database import Database
from core.models import CampaignRequirements, JobStatus


def _save_upload(file_storage: Any, dest_dir: Path, fallback_name: str) -> Path | None:
    """Persist an uploaded Werkzeug FileStorage safely to disk."""
    if not file_storage or not getattr(file_storage, "filename", ""):
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file_storage.filename).name or fallback_name
    target = dest_dir / safe_name
    file_storage.save(target)
    return target


def create_app(
    *,
    settings: Settings | None = None,
    db: Database | None = None,
    workspace_dir: Path | None = None,
    project_root: Path | None = None,
) -> Flask:
    """Create and configure the local Clipping Copilot V2 Flask application."""
    root = project_root or get_project_root()
    active_settings = settings or load_settings(root)
    ws = workspace_dir or (
        Path(active_settings.app.workspace_dir)
        if Path(active_settings.app.workspace_dir).is_absolute()
        else root / active_settings.app.workspace_dir
    )
    for sub in ("cache", "jobs", "outputs", "uploads"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    active_db = db or Database(ws / "app.db")

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["CLIPPING_SETTINGS"] = active_settings
    app.config["CLIPPING_DB"] = active_db
    app.config["CLIPPING_WS"] = ws
    app.config["CLIPPING_ROOT"] = root

    @app.get("/")
    def index() -> str:
        jobs = active_db.list_jobs(limit=30)
        return render_template(
            "index.html",
            jobs=jobs,
            settings=active_settings,
            error=request.args.get("error"),
        )

    @app.post("/jobs")
    def create_job() -> Any:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        upload_dir = ws / "uploads" / job_id

        local_video_path = (request.form.get("local_video_path") or "").strip().strip('"')
        uploaded_video = _save_upload(request.files.get("video_file"), upload_dir, "input.mp4")

        if uploaded_video is not None:
            video_path = uploaded_video
        elif local_video_path:
            video_path = Path(local_video_path)
        else:
            return redirect(url_for("index", error="Please upload a video or enter a local file path."))

        sub_file = _save_upload(request.files.get("subtitle_file"), upload_dir, "subs.srt")
        logo_file = _save_upload(request.files.get("logo_file"), upload_dir, "logo.png")

        hashtags = [
            h.strip()
            for h in (request.form.get("hashtags") or "#memecoin,#crypto").split(",")
            if h.strip()
        ]
        banned_words = [
            w.strip()
            for w in (request.form.get("banned_words") or "").split(",")
            if w.strip()
        ]

        try:
            campaign = CampaignRequirements(
                coin_name=(request.form.get("coin_name") or "").strip(),
                ticker=(request.form.get("ticker") or "").strip(),
                cta_text=(request.form.get("cta_text") or "").strip(),
                required_disclaimer=(request.form.get("required_disclaimer") or "").strip(),
                hashtags=hashtags,
                banned_words=banned_words,
                min_clip_seconds=float(request.form.get("min_clip_seconds") or 10.0),
                max_clip_seconds=float(request.form.get("max_clip_seconds") or 45.0),
                max_clips=int(request.form.get("max_clips") or 3),
                style_preset=request.form.get("style_preset") or "meme_bold",
                layout=request.form.get("layout") or active_settings.pipeline.default_layout,
                logo_path=str(logo_file.resolve()) if logo_file else None,
            )
        except Exception as exc:
            return redirect(url_for("index", error=f"Invalid campaign settings: {exc}"))

        job_dir = ws / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        active_db.create_job(
            job_id=job_id,
            coin_name=campaign.coin_name,
            ticker=campaign.ticker,
            source_video_path=str(video_path),
            job_dir=str(job_dir),
            campaign_dict=campaign.model_dump(),
            subtitle_override_path=str(sub_file.resolve()) if sub_file else None,
        )
        return redirect(url_for("job_detail", job_id=job_id))

    @app.get("/jobs/<job_id>")
    def job_detail(job_id: str) -> str:
        job = active_db.get_job(job_id)
        if not job:
            abort(404)
        clips = active_db.list_clips(job_id)
        events = active_db.list_events(job_id)
        job_dir = Path(job["job_dir"])
        prompt_file = job_dir / "creative_prompt.txt"
        prompt_text = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else ""
        brief_file = job_dir / "creative_brief.json"
        brief_data = json.loads(brief_file.read_text(encoding="utf-8")) if brief_file.exists() else None
        out_dir = ws / "outputs" / job_id
        has_outputs = out_dir.exists() and any(out_dir.glob("*.mp4"))
        return render_template(
            "job_detail.html",
            job=job,
            clips=clips,
            events=events,
            prompt_text=prompt_text,
            brief_data=brief_data,
            has_outputs=has_outputs,
            output_dir=str(out_dir),
            notice=request.args.get("notice"),
        )

    @app.get("/api/jobs/<job_id>/events")
    def stream_job_events(job_id: str) -> Response:
        """Stream live SQLite job progress events via Server-Sent Events (SSE)."""
        if not active_db.get_job(job_id):
            abort(404)

        def generate() -> Iterator[str]:
            last_id = int(request.args.get("after_id") or 0)
            for _ in range(120):
                job = active_db.get_job(job_id)
                if not job:
                    break
                new_events = active_db.list_events(job_id, after_id=last_id)
                for ev in new_events:
                    last_id = int(ev["id"])
                    yield f"data: {json.dumps(ev)}\n\n"
                if job["status"] in (
                    JobStatus.COMPLETED.value,
                    JobStatus.FAILED.value,
                    JobStatus.NEEDS_HUMAN_REVIEW.value,
                    JobStatus.CANCELLED.value,
                ):
                    yield f"event: done\ndata: {json.dumps({'status': job['status'], 'progress': job['progress']})}\n\n"
                    break
                time.sleep(1.0)

        return Response(generate(), mimetype="text/event-stream")

    @app.get("/media/<job_id>/<clip_id>")
    def stream_clip_video(job_id: str, clip_id: str) -> Any:
        """Serve rendered clip MP4 with HTTP Range support for browser preview."""
        clips = active_db.list_clips(job_id)
        clip = next((c for c in clips if c["clip_id"] == clip_id), None)
        if not clip or not clip.get("render_path"):
            abort(404)
        mp4_path = Path(clip["render_path"])
        if not mp4_path.exists():
            abort(404)
        return send_file(mp4_path, mimetype="video/mp4", conditional=True)

    @app.get("/download/<job_id>/<clip_id>")
    def download_clip(job_id: str, clip_id: str) -> Any:
        """Download rendered or delivered clip MP4."""
        clips = active_db.list_clips(job_id)
        clip = next((c for c in clips if c["clip_id"] == clip_id), None)
        if not clip or not clip.get("render_path"):
            abort(404)
        mp4_path = Path(clip["render_path"])
        if not mp4_path.exists():
            abort(404)
        return send_file(mp4_path, as_attachment=True, download_name=f"{job_id}_{clip_id}.mp4")

    @app.post("/jobs/<job_id>/clips/<clip_id>/rerender")
    def rerender_clip(job_id: str, clip_id: str) -> Any:
        """Allow manual hook/timestamp edit and re-render using cached analysis."""
        hook = request.form.get("hook_title")
        start_s = request.form.get("start")
        end_s = request.form.get("end")
        supervisor = SupervisorAgent(active_settings, active_db, ws)
        try:
            passed = supervisor.rerender_clip(
                job_id,
                clip_id,
                hook_title=hook,
                start=float(start_s) if start_s else None,
                end=float(end_s) if end_s else None,
            )
            msg = f"{clip_id} re-rendered ({'QA Passed' if passed else 'Needs Review'})."
        except Exception as exc:
            msg = f"Re-render failed: {exc}"
        return redirect(url_for("job_detail", job_id=job_id, notice=msg))

    @app.post("/jobs/<job_id>/manual-brief")
    def save_manual_brief(job_id: str) -> Any:
        """Save user-pasted JSON brief and re-queue job to re-run Creative Director."""
        job = active_db.get_job(job_id)
        if not job:
            abort(404)
        raw_json = (request.form.get("manual_json") or "").strip()
        try:
            parsed = json.loads(raw_json)
            if not isinstance(parsed.get("clips"), list):
                raise ValueError("JSON must contain a 'clips' array.")
        except Exception as exc:
            return redirect(url_for("job_detail", job_id=job_id, notice=f"Invalid JSON: {exc}"))

        job_dir = Path(job["job_dir"])
        (job_dir / "manual_creative_brief.json").write_text(
            json.dumps(parsed, indent=2), encoding="utf-8"
        )
        active_db.update_job(
            job_id,
            status=JobStatus.QUEUED,
            current_step="queued",
            progress=0,
            error_message="",
        )
        active_db.add_event(
            job_id,
            "manual_brief",
            "info",
            0,
            "Saved manual creative JSON and re-queued job.",
        )
        return redirect(url_for("job_detail", job_id=job_id, notice="Manual JSON saved & job re-queued."))

    @app.get("/settings")
    def settings_view() -> str:
        allowlist = load_free_model_allowlist(root)
        return render_template(
            "settings.html",
            settings=active_settings,
            allowlist=allowlist,
            notice=request.args.get("notice"),
            error=request.args.get("error"),
        )

    @app.post("/settings")
    def update_settings() -> Any:
        """Persist local settings while strictly enforcing zero-paid-AI guardrails."""
        data = active_settings.model_dump()
        data["pipeline"]["default_layout"] = request.form.get("default_layout") or "blur_bg"
        data["pipeline"]["max_revisions_per_clip"] = int(
            request.form.get("max_revisions_per_clip") or 2
        )
        data["whisper"]["enabled"] = request.form.get("whisper_enabled") == "on"
        data["whisper"]["model_size"] = request.form.get("whisper_model_size") or "tiny"

        approved = request.form.get("openrouter_approved") == "on"
        selected_model = (request.form.get("selected_free_model") or "").strip()
        data["openrouter"]["explicitly_approved"] = approved
        if selected_model:
            data["openrouter"]["selected_free_model"] = selected_model
        data["openrouter"]["allow_fallbacks"] = False
        data["openrouter"]["require_zero_cost"] = True

        try:
            validated = Settings.model_validate(data)
            allowlist = load_free_model_allowlist(root)
            if validated.openrouter.explicitly_approved and allowlist:
                if validated.openrouter.selected_free_model not in allowlist:
                    raise ConfigError("Selected model must be on the free allowlist.")
        except Exception as exc:
            return redirect(url_for("settings_view", error=str(exc)))

        local_cfg = root / "configs" / "settings.local.json"
        local_cfg.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
        app.config["CLIPPING_SETTINGS"] = validated
        active_settings.openrouter = validated.openrouter
        active_settings.pipeline = validated.pipeline
        active_settings.whisper = validated.whisper
        return redirect(url_for("settings_view", notice="Settings saved locally."))

    return app
