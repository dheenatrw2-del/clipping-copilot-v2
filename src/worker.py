"""Background sequential job worker polling SQLite for queued jobs."""

from __future__ import annotations

import threading
from pathlib import Path

from agents.supervisor import SupervisorAgent
from core.config import Settings
from core.database import Database


class JobWorker:
    """Runs one clipping job at a time in a background thread."""

    def __init__(self, settings: Settings, db: Database, workspace_dir: Path) -> None:
        self.settings = settings
        self.db = db
        self.workspace_dir = workspace_dir
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background worker thread if not already running."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="clipping-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the worker thread to exit cleanly."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        """Poll SQLite for queued jobs and execute SupervisorAgent."""
        supervisor = SupervisorAgent(self.settings, self.db, self.workspace_dir)
        while not self._stop_event.is_set():
            job = self.db.get_next_queued_job()
            if job:
                supervisor.run_job(job["job_id"])
            else:
                self._stop_event.wait(timeout=1.0)
