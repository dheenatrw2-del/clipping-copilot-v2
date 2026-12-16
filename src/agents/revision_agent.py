"""Agent 9: Revision Agent — deterministic repair recipes with strict max retry cap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.config import Settings
from core.models import ClipCandidate, EditPlan, JobManifest, QAReport


@dataclass
class RevisionDecision:
    """Outcome of Revision Agent analysis for a failed QA report."""

    action: str  # "REPLAN_RENDER" | "REBUILD_VISUALS" | "ESCALATE"
    updated_clip: ClipCandidate
    audio_gain_db: float
    notes: str


class RevisionAgent:
    """Applies targeted repairs for QA failures while enforcing retry limits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def propose_fix(
        self,
        *,
        manifest: JobManifest,
        clip: ClipCandidate,
        plan: EditPlan,
        report: QAReport,
    ) -> RevisionDecision:
        """Map QAReport issues into deterministic patches or escalate if cap reached."""
        max_revs = self.settings.pipeline.max_revisions_per_clip
        if plan.revision >= max_revs:
            return RevisionDecision(
                action="ESCALATE",
                updated_clip=clip,
                audio_gain_db=plan.audio_gain_db,
                notes=f"Reached max revision cap ({max_revs}); escalating to human review.",
            )

        updated = clip.model_copy(deep=True)
        gain_db = plan.audio_gain_db
        needs_visual_rebuild = False
        notes: list[str] = []

        video_dur = manifest.video.duration_seconds
        min_sec = manifest.campaign.min_clip_seconds
        max_sec = manifest.campaign.max_clip_seconds

        for issue in report.issues:
            code = issue.code
            if code == "DURATION_TOO_LONG":
                updated.end = round(min(video_dur, updated.start + max_sec - 0.3), 3)
                notes.append(f"Trimmed clip end to {updated.end}s to satisfy max_clip_seconds.")
            elif code == "DURATION_TOO_SHORT":
                target_end = min(video_dur, updated.start + min_sec + 0.5)
                if target_end - updated.start < min_sec:
                    updated.start = round(max(0.0, target_end - min_sec - 0.5), 3)
                updated.end = round(target_end, 3)
                notes.append(f"Expanded clip window to [{updated.start}, {updated.end}].")
            elif code == "AUDIO_TOO_QUIET":
                gain_db = min(18.0, gain_db + 6.0)
                notes.append(f"Boosted audio gain to {gain_db:+.1f} dB.")
            elif code == "AUDIO_CLIPPING":
                gain_db = max(-12.0, gain_db - 4.0)
                notes.append(f"Reduced audio gain to {gain_db:+.1f} dB.")
            elif code == "BLACK_FRAMES_DETECTED":
                intervals = issue.metric.get("intervals", [])
                if intervals:
                    b_start, b_end = intervals[0]
                    if b_start < 1.0 and updated.start + b_end + 0.3 < updated.end - min_sec:
                        updated.start = round(updated.start + b_end + 0.3, 3)
                        notes.append(f"Shifted start past black intro to {updated.start}s.")
                    elif updated.end - 0.8 > updated.start + min_sec:
                        updated.end = round(updated.end - 0.8, 3)
                        notes.append(f"Trimmed tail off black frames to {updated.end}s.")
            elif code == "BANNED_WORD_FOUND":
                bad = str(issue.metric.get("word", "")).strip()
                if bad:
                    pattern = re.compile(re.escape(bad), re.IGNORECASE)
                    updated.hook_title = pattern.sub("", updated.hook_title).strip() or f"{manifest.campaign.ticker} Highlight"
                    updated.social_caption = pattern.sub("", updated.social_caption).strip()
                    needs_visual_rebuild = True
                    notes.append(f"Removed banned term '{bad}' from clip copy.")
            elif code == "MISSING_CAMPAIGN_TEXT":
                if manifest.campaign.ticker.lower() not in updated.social_caption.lower():
                    updated.social_caption = f"{manifest.campaign.ticker} {updated.social_caption}".strip()
                needs_visual_rebuild = True
                notes.append("Rebuilt visual bundle to include required campaign overlays.")

        if not notes:
            return RevisionDecision(
                action="ESCALATE",
                updated_clip=clip,
                audio_gain_db=plan.audio_gain_db,
                notes="No deterministic fix available for remaining QA issues.",
            )

        return RevisionDecision(
            action="REBUILD_VISUALS" if needs_visual_rebuild else "REPLAN_RENDER",
            updated_clip=updated,
            audio_gain_db=gain_db,
            notes=" ".join(notes),
        )
