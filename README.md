# Clipping Copilot V2

A zero-paid-service, Windows-local memecoin clipping application built from scratch with **Python**, **FFmpeg**, **SQLite**, and strictly gated **free-only OpenRouter** support.

## Core Rules
- **Zero Paid Services:** No paid APIs, subscriptions, or cloud processing.
- **No Paid AI Fallbacks:** OpenRouter is disabled by default (`explicitly_approved: false`) and locked to `:free` allowlisted models with `allow_fallbacks: false`.
- **Deterministic Video Ops:** Python + FFmpeg handle video probing, silence/energy scanning, 9:16 framing, ASS subtitle burning, PNG overlays, loudness normalization, QA checks, and output packaging.
- **Manual Inputs:** You supply the source video (upload or local file path) and campaign rules through the dashboard.

## Prerequisites (Windows)
1. **Python 3.11+**
2. **FFmpeg & FFprobe** on `PATH`
3. Optional: `faster-whisper` (`pip install faster-whisper`) for offline CPU speech-to-text, or supply a `.srt` file directly per job.

## Quick Start
Run the local dashboard and background worker:

```powershell
$env:PYTHONPATH = "src"
python src\main.py
```

Or double-click `start.bat`, then open `http://127.0.0.1:8787`.

## Running Tests

```powershell
$env:PYTHONPATH = "src"
pytest -v
```
