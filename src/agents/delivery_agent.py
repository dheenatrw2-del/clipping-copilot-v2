"""Agent 10: Delivery Agent — packages approved clips, social captions, and final manifest."""

from __future__ import annotations

import shutil
from pathlib import Path

from core.config import Settings
from core.contracts import save_contract
from core.models import (
    AgentResult,
    ClipCandidate,
    DeliveryItem,
    DeliveryManifest,
    JobManifest,
    QAReport,
)


def _safe_slug(text: str) -> str:
    """Convert ticker or title into a Windows-safe filename fragment."""
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in text.strip())
    return cleaned.strip("_").lower() or "clip"


class DeliveryAgent:
    """Packages passing clips and social post text into workspace/outputs/<job_id>/."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def deliver(
        self,
        *,
        manifest: JobManifest,
        approved_items: list[tuple[ClipCandidate, Path, QAReport]],
        job_dir: Path,
        outputs_root: Path,
    ) -> AgentResult:
        """Copy approved renders and generate post-ready text files."""
        out_dir = outputs_root / manifest.job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        ticker_slug = _safe_slug(manifest.campaign.ticker)
        delivered: list[DeliveryItem] = []

        for clip, rendered_mp4, report in approved_items:
            if not rendered_mp4.exists():
                continue
            final_mp4 = out_dir / f"{ticker_slug}_{clip.clip_id}.mp4"
            shutil.copy2(rendered_mp4, final_mp4)

            hashtags = " ".join(manifest.campaign.hashtags)
            caption_lines = [
                f"{clip.hook_title}",
                "",
                clip.social_caption or f"Watch this {manifest.campaign.coin_name} ({manifest.campaign.ticker}) moment!",
                "",
                f"CTA: {manifest.campaign.cta_text}" if manifest.campaign.cta_text else "",
                manifest.campaign.required_disclaimer,
                hashtags,
            ]
            caption_text = "\n".join(line for line in caption_lines if line is not None).strip() + "\n"
            caption_file = out_dir / f"{ticker_slug}_{clip.clip_id}_post.txt"
            caption_file.write_text(caption_text, encoding="utf-8")

            delivered.append(
                DeliveryItem(
                    clip_id=clip.clip_id,
                    final_video_path=str(final_mp4.resolve()),
                    caption_file_path=str(caption_file.resolve()),
                    hook_title=clip.hook_title,
                    duration_seconds=report.measured_duration,
                    qa_passed=report.passed,
                )
            )

        if not delivered:
            return AgentResult(
                success=False,
                error_code="NOTHING_DELIVERABLE",
                message="No approved clips were available for delivery.",
            )

        delivery_manifest = DeliveryManifest(
            job_id=manifest.job_id,
            items=delivered,
            summary_notes=f"Delivered {len(delivered)} clip(s) for {manifest.campaign.coin_name} ({manifest.campaign.ticker}).",
        )
        manifest_out = save_contract(delivery_manifest, out_dir / "delivery_manifest.json")
        save_contract(delivery_manifest, job_dir / "delivery_manifest.json")

        return AgentResult(
            success=True,
            message=delivery_manifest.summary_notes,
            artifacts={
                "output_dir": str(out_dir.resolve()),
                "delivery_manifest": str(manifest_out.resolve()),
            },
        )
