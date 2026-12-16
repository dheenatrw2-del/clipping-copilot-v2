"""Agent 4: Creative Director Agent — picks clip windows and memecoin hooks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from core.config import Settings
from core.contracts import save_contract
from core.models import (
    ClipCandidate,
    CreativeBrief,
    JobManifest,
    VideoAnalysis,
)
from core.openrouter_client import FreeOpenRouterClient, OpenRouterUnavailable


def _fmt_mmss(seconds: float) -> str:
    """Format seconds into MM:SS for compact LLM prompt tokens."""
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def compress_transcript_for_llm(analysis: VideoAnalysis, max_chars: int) -> str:
    """Compress transcript segments into a token-efficient timestamped text block."""
    if not analysis.segments:
        peaks_desc = [
            f"[{_fmt_mmss(p.start)}-{_fmt_mmss(p.end)}] energy_score={p.peak_score}"
            for p in analysis.energy_peaks
        ]
        return "NO_SPEECH_TRANSCRIPT. High-energy windows:\n" + "\n".join(peaks_desc)

    lines: list[str] = []
    total_len = 0
    for seg in analysis.segments:
        line = f"[{_fmt_mmss(seg.start)}-{_fmt_mmss(seg.end)}] {seg.text.strip()}"
        if total_len + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total_len += len(line) + 1
    return "\n".join(lines)


def _strip_banned(text: str, banned_words: list[str]) -> str:
    """Remove any banned campaign terms cleanly."""
    result = text
    for word in banned_words:
        w = word.strip()
        if w:
            result = re.sub(re.escape(w), "", result, flags=re.IGNORECASE)
    return " ".join(result.split()).strip()


class CreativeDirectorAgent:
    """Selects top clip windows and writes memecoin-native hooks and captions."""

    def __init__(self, settings: Settings, client: FreeOpenRouterClient | None = None) -> None:
        self.settings = settings
        self.client = client or FreeOpenRouterClient(settings)

    def build_prompt(self, manifest: JobManifest, analysis: VideoAnalysis) -> tuple[str, str]:
        """Build token-efficient system + user prompt and saveable manual prompt."""
        c = manifest.campaign
        compressed = compress_transcript_for_llm(
            analysis, self.settings.openrouter.max_transcript_chars
        )
        system_prompt = (
            "You are a viral short-form memecoin video director. "
            "Return ONLY valid JSON matching the exact schema requested. No markdown prose."
        )
        user_prompt = (
            f"Campaign Coin: {c.coin_name} ({c.ticker})\n"
            f"CTA: {c.cta_text}\n"
            f"Banned Words: {', '.join(c.banned_words) or 'None'}\n"
            f"Clip Duration Bounds: {c.min_clip_seconds}s to {c.max_clip_seconds}s\n"
            f"Video Total Duration: {manifest.video.duration_seconds}s\n"
            f"Max Clips: {c.max_clips}\n\n"
            "Transcript / Energy Windows:\n"
            f"{compressed}\n\n"
            "Return JSON strictly in this format:\n"
            '{"clips": [{"start": 0.0, "end": 20.0, "hook_title": "SHORT PUNCHY HOOK", '
            '"angle": "hype", "social_caption": "2-sentence caption with ticker"}]}'
        )
        return system_prompt, user_prompt

    def _clamp_window(
        self, start: float, end: float, manifest: JobManifest
    ) -> tuple[float, float]:
        """Clamp candidate window to video bounds and campaign min/max duration."""
        dur = manifest.video.duration_seconds
        min_s = min(manifest.campaign.min_clip_seconds, dur)
        max_s = min(manifest.campaign.max_clip_seconds, dur)

        s = max(0.0, min(float(start), max(0.0, dur - min_s)))
        e = min(dur, float(end))
        if e - s < min_s:
            e = min(dur, s + min_s)
        if e - s > max_s:
            e = s + max_s
        return round(s, 3), round(e, 3)

    def _normalize_candidates(
        self, raw_clips: list[dict[str, Any]], manifest: JobManifest
    ) -> list[ClipCandidate]:
        """Validate, sanitize, and clamp LLM or manual clip proposals."""
        candidates: list[ClipCandidate] = []
        limit = min(manifest.campaign.max_clips, self.settings.pipeline.max_clips_per_job)
        for idx, item in enumerate(raw_clips[:limit], start=1):
            s, e = self._clamp_window(
                float(item.get("start", 0.0)),
                float(item.get("end", manifest.campaign.max_clip_seconds)),
                manifest,
            )
            raw_hook = str(item.get("hook_title") or f"{manifest.campaign.ticker} ALPHA CLIP")
            hook = _strip_banned(raw_hook, manifest.campaign.banned_words)[:95]
            if not hook:
                hook = f"{manifest.campaign.ticker} HIGHLIGHT"

            raw_cap = str(
                item.get("social_caption")
                or f"{manifest.campaign.coin_name} ({manifest.campaign.ticker}) moment worth watching."
            )
            caption = _strip_banned(raw_cap, manifest.campaign.banned_words)[:480]
            if manifest.campaign.ticker.lower() not in caption.lower():
                caption = f"{manifest.campaign.ticker} {caption}".strip()

            candidates.append(
                ClipCandidate(
                    clip_id=f"clip_{idx:02d}",
                    start=s,
                    end=e,
                    hook_title=hook,
                    angle=str(item.get("angle") or "hype")[:75],
                    social_caption=caption,
                    style_preset=manifest.campaign.style_preset,
                    layout=manifest.campaign.layout,
                )
            )
        return candidates

    def _deterministic_fallback(
        self, manifest: JobManifest, analysis: VideoAnalysis
    ) -> list[ClipCandidate]:
        """Select clip windows purely from local audio energy peaks + template hooks."""
        limit = min(manifest.campaign.max_clips, self.settings.pipeline.max_clips_per_job)
        templates = [
            f"WAIT FOR THE {manifest.campaign.ticker} MOVE",
            f"WHY {manifest.campaign.coin_name.upper()} IS TRENDING",
            f"{manifest.campaign.ticker} COMMUNITY ENERGY CHECK",
        ]
        raw_list: list[dict[str, Any]] = []
        for idx, peak in enumerate(analysis.energy_peaks[:limit]):
            raw_list.append(
                {
                    "start": peak.start,
                    "end": peak.end,
                    "hook_title": templates[idx % len(templates)],
                    "angle": "energy_peak",
                    "social_caption": (
                        f"Catching the top {manifest.campaign.coin_name} "
                        f"({manifest.campaign.ticker}) moment from this clip."
                    ),
                }
            )
        if not raw_list:
            raw_list.append(
                {
                    "start": 0.0,
                    "end": min(manifest.video.duration_seconds, manifest.campaign.max_clip_seconds),
                    "hook_title": templates[0],
                    "angle": "default",
                    "social_caption": f"Highlight for {manifest.campaign.coin_name} ({manifest.campaign.ticker}).",
                }
            )
        return self._normalize_candidates(raw_list, manifest)

    def run(
        self,
        *,
        manifest: JobManifest,
        analysis: VideoAnalysis,
        job_dir: Path,
    ) -> tuple[CreativeBrief, str]:
        """Generate creative_brief.json via manual JSON, free OpenRouter, or deterministic fallback."""
        sys_prompt, usr_prompt = self.build_prompt(manifest, analysis)
        (job_dir / "creative_prompt.txt").write_text(
            f"=== SYSTEM ===\n{sys_prompt}\n\n=== USER ===\n{usr_prompt}\n",
            encoding="utf-8",
        )

        # Priority 1: Manual copy/paste JSON placed in job_dir.
        manual_file = job_dir / "manual_creative_brief.json"
        if manual_file.exists():
            raw = json.loads(manual_file.read_text(encoding="utf-8"))
            clips = self._normalize_candidates(raw.get("clips", []), manifest)
            if clips:
                brief = CreativeBrief(
                    job_id=manifest.job_id,
                    generation_mode="manual_json",
                    model_used="manual_paste",
                    clips=clips,
                )
                save_contract(brief, job_dir / "creative_brief.json")
                return brief, "Used user-supplied manual creative JSON."

        # Priority 2: Approved Free OpenRouter call (never falls back to paid models).
        if self.settings.openrouter.explicitly_approved:
            try:
                raw_json, model_used = self.client.chat_json(sys_prompt, usr_prompt)
                clips = self._normalize_candidates(raw_json.get("clips", []), manifest)
                if clips:
                    brief = CreativeBrief(
                        job_id=manifest.job_id,
                        generation_mode="openrouter_free",
                        model_used=model_used,
                        clips=clips,
                    )
                    save_contract(brief, job_dir / "creative_brief.json")
                    return brief, f"Generated creative brief via free model {model_used}."
            except OpenRouterUnavailable as exc:
                note = f"OpenRouter unavailable ({exc}); used deterministic template fallback."
            except Exception as exc:
                note = f"OpenRouter parse error ({exc}); used deterministic template fallback."
        else:
            note = "OpenRouter not approved; used deterministic template fallback."

        # Priority 3: Zero-API deterministic energy-peak template fallback.
        clips = self._deterministic_fallback(manifest, analysis)
        brief = CreativeBrief(
            job_id=manifest.job_id,
            generation_mode="deterministic_template",
            model_used=None,
            clips=clips,
        )
        save_contract(brief, job_dir / "creative_brief.json")
        return brief, note
