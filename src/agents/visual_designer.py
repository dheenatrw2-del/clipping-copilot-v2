"""Agent 5: Visual Designer Agent — builds deterministic PNG overlays and .ass subtitles."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from core.config import Settings, load_style_preset
from core.contracts import save_contract
from core.models import (
    ClipCandidate,
    JobManifest,
    OverlayItem,
    TranscriptSegment,
    VisualBundle,
)


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bold TrueType font on Windows with graceful fallback."""
    candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\impact.ttf"),
        Path(r"C:\Windows\Fonts\calibrib.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def _format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc."""
    clamped = max(0.0, seconds)
    hours = int(clamped // 3600)
    minutes = int((clamped % 3600) // 60)
    secs = int(clamped % 60)
    centis = int(round((clamped - int(clamped)) * 100))
    if centis >= 100:
        centis = 99
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _wrap_subtitle_line(text: str, max_chars: int = 34) -> str:
    """Wrap subtitle text cleanly using ASS newline markers."""
    lines = textwrap.wrap(text.strip(), width=max_chars)
    return r"\N".join(lines[:2]) if lines else ""


class VisualDesignerAgent:
    """Generates brand PNG overlays and styled ASS subtitles without LLM calls."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _render_banner_png(
        self,
        hook_title: str,
        preset: dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Render top hook banner PNG (960x190)."""
        width, height = 960, 190
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        bg = tuple(preset["banner_bg_rgba"])
        border = tuple(preset["banner_border_rgba"])
        text_color = tuple(preset["banner_text_rgba"])

        draw.rounded_rectangle(
            [(4, 4), (width - 5, height - 5)],
            radius=28,
            fill=bg,
            outline=border,
            width=5,
        )

        # Auto-fit font size so hook text never overflows the box.
        clean_text = " ".join(hook_title.strip().split()).upper()
        for font_size in (48, 42, 36, 30):
            font = _load_bold_font(font_size)
            wrapped = "\n".join(textwrap.wrap(clean_text, width=28)[:2])
            bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, align="center")
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            if tw <= width - 70 and th <= height - 36:
                break

        tx = (width - tw) // 2
        ty = (height - th) // 2 - bbox[1]
        draw.multiline_text(
            (tx, ty),
            wrapped,
            font=font,
            fill=text_color,
            align="center",
            spacing=6,
        )
        img.save(output_path, "PNG")
        return output_path

    def _render_ticker_png(
        self,
        ticker: str,
        logo_path: str | None,
        preset: dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Render coin ticker badge PNG with optional circular/square logo."""
        font = _load_bold_font(38)
        padding_x = 28
        logo_size = 52
        gap = 14 if logo_path else 0

        dummy = Image.new("RGBA", (10, 10))
        d_draw = ImageDraw.Draw(dummy)
        tb = d_draw.textbbox((0, 0), ticker, font=font)
        text_w = tb[2] - tb[0]
        text_h = tb[3] - tb[1]

        width = max(210, padding_x * 2 + (logo_size + gap if logo_path else 0) + text_w)
        height = 84
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle(
            [(0, 0), (width - 1, height - 1)],
            radius=42,
            fill=tuple(preset["ticker_bg_rgba"]),
        )

        cursor_x = padding_x
        if logo_path and Path(logo_path).exists():
            logo = Image.open(logo_path).convert("RGBA").resize((logo_size, logo_size))
            img.paste(logo, (cursor_x, (height - logo_size) // 2), logo)
            cursor_x += logo_size + gap

        text_y = (height - text_h) // 2 - tb[1]
        draw.text((cursor_x, text_y), ticker, font=font, fill=tuple(preset["ticker_text_rgba"]))
        img.save(output_path, "PNG")
        return output_path

    def _render_cta_png(
        self,
        cta_text: str,
        preset: dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Render bottom CTA / disclaimer pill PNG."""
        width, height = 900, 74
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle(
            [(2, 2), (width - 3, height - 3)],
            radius=22,
            fill=tuple(preset["banner_bg_rgba"]),
            outline=tuple(preset["accent_rgba"]),
            width=3,
        )
        font = _load_bold_font(28)
        snippet = cta_text.strip()[:72]
        bbox = draw.textbbox((0, 0), snippet, font=font)
        tx = (width - (bbox[2] - bbox[0])) // 2
        ty = (height - (bbox[3] - bbox[1])) // 2 - bbox[1]
        draw.text((tx, ty), snippet, font=font, fill=tuple(preset["banner_text_rgba"]))
        img.save(output_path, "PNG")
        return output_path

    def _build_ass_subtitles(
        self,
        *,
        clip: ClipCandidate,
        segments: list[TranscriptSegment],
        ticker: str,
        preset: dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Build styled ASS subtitle file clipped to [clip.start, clip.end]."""
        clip_dur = max(0.5, clip.end - clip.start)
        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            "PlayResX: 1080\n"
            "PlayResY: 1920\n"
            "WrapStyle: 1\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,{preset['subtitle_font']},{preset['subtitle_font_size']},"
            f"{preset['subtitle_primary_ass']},&H000000FF,"
            f"{preset['subtitle_outline_ass']},&H80000000,-1,0,0,0,100,100,0,0,1,"
            f"{preset['subtitle_outline_width']},2,2,60,60,{preset['subtitle_margin_v']},1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )

        events: list[str] = []
        for seg in segments:
            if seg.end <= clip.start or seg.start >= clip.end:
                continue
            rel_start = max(0.0, seg.start - clip.start)
            rel_end = min(clip_dur, seg.end - clip.start)
            if rel_end - rel_start < 0.15:
                continue
            wrapped = _wrap_subtitle_line(seg.text)
            if wrapped:
                events.append(
                    f"Dialogue: 0,{_format_ass_time(rel_start)},{_format_ass_time(rel_end)},"
                    f"Default,,0,0,0,,{wrapped}"
                )

        # If source has no speech transcript, place a clean hook callout subtitle early.
        if not events:
            end_t = min(clip_dur, 3.5)
            fallback_line = _wrap_subtitle_line(f"{ticker}: {clip.hook_title}")
            events.append(
                f"Dialogue: 0,{_format_ass_time(0.2)},{_format_ass_time(end_t)},"
                f"Default,,0,0,0,,{fallback_line}"
            )

        output_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
        return output_path

    def build_bundle(
        self,
        *,
        manifest: JobManifest,
        clip: ClipCandidate,
        segments: list[TranscriptSegment],
        clip_dir: Path,
    ) -> VisualBundle:
        """Create all PNG overlays and ASS subtitles for one clip."""
        clip_dir.mkdir(parents=True, exist_ok=True)
        preset = load_style_preset(clip.style_preset or manifest.campaign.style_preset)
        clip_dur = round(max(1.0, clip.end - clip.start), 3)

        banner_path = self._render_banner_png(
            clip.hook_title, preset, clip_dir / "banner.png"
        )
        ticker_path = self._render_ticker_png(
            manifest.campaign.ticker,
            manifest.campaign.logo_path,
            preset,
            clip_dir / "ticker.png",
        )

        cta_parts = [
            p.strip()
            for p in (manifest.campaign.cta_text, manifest.campaign.required_disclaimer)
            if p and p.strip()
        ]
        cta_combined = " • ".join(cta_parts)
        cta_path: Path | None = None
        if cta_combined:
            cta_path = self._render_cta_png(cta_combined, preset, clip_dir / "cta.png")

        ass_path = self._build_ass_subtitles(
            clip=clip,
            segments=segments,
            ticker=manifest.campaign.ticker,
            preset=preset,
            output_path=clip_dir / "subtitles.ass",
        )

        overlays: list[OverlayItem] = [
            OverlayItem(
                kind="banner",
                image_path=str(banner_path.resolve()),
                x=60,
                y=120,
                start=0.0,
                end=clip_dur,
            ),
            OverlayItem(
                kind="ticker",
                image_path=str(ticker_path.resolve()),
                x=60,
                y=330,
                start=0.0,
                end=clip_dur,
            ),
        ]
        if cta_path is not None:
            overlays.append(
                OverlayItem(
                    kind="cta",
                    image_path=str(cta_path.resolve()),
                    x=90,
                    y=1760,
                    start=0.0,
                    end=clip_dur,
                )
            )

        bundle = VisualBundle(
            clip_id=clip.clip_id,
            banner_path=str(banner_path.resolve()),
            ticker_path=str(ticker_path.resolve()),
            cta_path=str(cta_path.resolve()) if cta_path else None,
            ass_subtitle_path=str(ass_path.resolve()),
            overlays=overlays,
        )
        save_contract(bundle, clip_dir / "visual_bundle.json")
        return bundle
