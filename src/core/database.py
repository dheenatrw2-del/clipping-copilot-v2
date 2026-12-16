"""SQLite job state and live progress event store."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from core.models import JobStatus, utc_now_iso


class Database:
    """Lightweight SQLite persistence for jobs, step logs, and clip states."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with row dict access and WAL mode."""
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create required tables if they do not exist."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    current_step TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    coin_name TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    source_video_path TEXT NOT NULL,
                    job_dir TEXT NOT NULL,
                    campaign_json TEXT NOT NULL,
                    subtitle_override_path TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    step TEXT NOT NULL,
                    level TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS clip_states (
                    job_id TEXT NOT NULL,
                    clip_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 0,
                    hook_title TEXT NOT NULL,
                    render_path TEXT,
                    qa_passed INTEGER NOT NULL DEFAULT 0,
                    qa_summary TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, clip_id)
                );
                """
            )

    def create_job(
        self,
        job_id: str,
        coin_name: str,
        ticker: str,
        source_video_path: str,
        job_dir: str,
        campaign_dict: dict[str, Any],
        subtitle_override_path: str | None = None,
    ) -> None:
        """Insert a newly queued job."""
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, current_step, progress, coin_name, ticker,
                    source_video_path, job_dir, campaign_json, subtitle_override_path,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    JobStatus.QUEUED.value,
                    "queued",
                    0,
                    coin_name,
                    ticker,
                    source_video_path,
                    job_dir,
                    json.dumps(campaign_dict),
                    subtitle_override_path,
                    now,
                    now,
                ),
            )
        self.add_event(job_id, "queued", "info", 0, "Job created and queued.")

    def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        current_step: str | None = None,
        progress: int | None = None,
        error_message: str | None = None,
    ) -> None:
        """Update job state fields atomically."""
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [utc_now_iso()]
        if status is not None:
            fields.append("status = ?")
            values.append(status.value)
        if current_step is not None:
            fields.append("current_step = ?")
            values.append(current_step)
        if progress is not None:
            fields.append("progress = ?")
            values.append(max(0, min(100, progress)))
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        values.append(job_id)

        with self.connect() as conn:
            conn.execute(
                f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?",
                values,
            )

    def add_event(
        self,
        job_id: str,
        step: str,
        level: str,
        progress: int,
        message: str,
    ) -> None:
        """Append a progress or diagnostic event for a job."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO job_events (job_id, step, level, progress, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, step, level, progress, message, utc_now_iso()),
            )

    def upsert_clip_state(
        self,
        job_id: str,
        clip_id: str,
        *,
        status: str,
        revision: int,
        hook_title: str,
        render_path: str | None = None,
        qa_passed: bool = False,
        qa_summary: str = "",
    ) -> None:
        """Insert or update a clip's render/QA status."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO clip_states (
                    job_id, clip_id, status, revision, hook_title,
                    render_path, qa_passed, qa_summary, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, clip_id) DO UPDATE SET
                    status = excluded.status,
                    revision = excluded.revision,
                    hook_title = excluded.hook_title,
                    render_path = COALESCE(excluded.render_path, clip_states.render_path),
                    qa_passed = excluded.qa_passed,
                    qa_summary = excluded.qa_summary,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    clip_id,
                    status,
                    revision,
                    hook_title,
                    render_path,
                    1 if qa_passed else 0,
                    qa_summary,
                    utc_now_iso(),
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch a single job row as a dict."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent jobs ordered newest first."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_next_queued_job(self) -> dict[str, Any] | None:
        """Return oldest queued job for the background worker."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY created_at ASC LIMIT 1",
                (JobStatus.QUEUED.value,),
            ).fetchone()
            return dict(row) if row else None

    def list_events(self, job_id: str, after_id: int = 0) -> list[dict[str, Any]]:
        """Fetch job events newer than after_id."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM job_events WHERE job_id = ? AND id > ? ORDER BY id ASC",
                (job_id, after_id),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_clips(self, job_id: str) -> list[dict[str, Any]]:
        """Fetch all clip states belonging to a job."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM clip_states WHERE job_id = ? ORDER BY clip_id ASC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]
