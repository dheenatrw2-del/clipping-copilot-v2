"""Application entrypoint for Clipping Copilot V2 (local dashboard + background worker)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

# Ensure src/ is importable when running `python src/main.py` directly on Windows.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agents.supervisor import SupervisorAgent  # noqa: E402
from core.config import get_project_root, load_settings, resolve_workspace_dir  # noqa: E402
from core.database import Database  # noqa: E402
from dashboard.app import create_app  # noqa: E402
from worker import JobWorker  # noqa: E402


def main() -> None:
    """Launch the local dashboard and background worker, or run a single job via CLI."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Clipping Copilot V2")
    parser.add_argument("--run-job", help="Run a specific queued job_id once and exit.")
    parser.add_argument("--host", help="Override bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, help="Override port (default: 8787)")
    args = parser.parse_args()

    root = get_project_root()
    settings = load_settings(root)
    ws = resolve_workspace_dir(settings, root)
    db = Database(ws / "app.db")

    if args.run_job:
        supervisor = SupervisorAgent(settings, db, ws)
        status = supervisor.run_job(args.run_job)
        print(f"Job {args.run_job} finished with status: {status.value}")
        return

    worker = JobWorker(settings, db, ws)
    worker.start()

    app = create_app(settings=settings, db=db, workspace_dir=ws, project_root=root)
    host = args.host or settings.app.host
    port = args.port or settings.app.port
    print(f"Clipping Copilot V2 running at http://{host}:{port}")
    try:
        app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
