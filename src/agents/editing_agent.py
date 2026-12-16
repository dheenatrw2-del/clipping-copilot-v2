"""Agent 7: Editing Agent — deterministic FFmpeg renderer executing EditPlan."""

from __future__ import annotations

from pathlib import Path

from core.config import Settings
from core.ffmpeg_utils import escape_ffmpeg_filter_path, run_subprocess
from core.models import AgentResult, EditPlan, LayoutMode


class EditingAgent:
    """Executes FFmpeg filtergraph commands to produce vertical MP4 renders."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_ffmpeg_command(self, plan: EditPlan) -> list[str]:
        """Construct the deterministic FFmpeg command for an EditPlan."""
        w = plan.target_width
        h = plan.target_height
        duration = round(max(0.5, plan.trim_end - plan.trim_start), 3)

        cmd: list[str] = [
            self.settings.ffmpeg.ffmpeg_bin,
            "-y",
            "-ss",
            f"{plan.trim_start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            plan.source_video,
        ]

        for ov in plan.overlays:
            cmd.extend(["-i", ov.image_path])

        if not plan.has_audio:
            cmd.extend(["-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=r=44100:cl=stereo"])

        filters: list[str] = []
        if plan.layout == LayoutMode.CENTER_CROP:
            filters.append(
                f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},fps={plan.target_fps},format=yuv420p[vbase]"
            )
        else:
            # Blur background layout keeps full horizontal frame visible without cutting faces.
            filters.append(
                f"[0:v]split=2[bg_src][fg_src];"
                f"[bg_src]scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},boxblur=20:2[bg];"
                f"[fg_src]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps={plan.target_fps},format=yuv420p[vbase]"
            )

        current_v = "vbase"
        ass_escaped = escape_ffmpeg_filter_path(plan.ass_subtitle_path)
        filters.append(f"[{current_v}]ass='{ass_escaped}'[vsub]")
        current_v = "vsub"

        for idx, ov in enumerate(plan.overlays, start=1):
            next_v = f"vov{idx}"
            filters.append(
                f"[{current_v}][{idx}:v]overlay=x={ov.x}:y={ov.y}:"
                f"enable='between(t,{ov.start:.3f},{ov.end:.3f})'[{next_v}]"
            )
            current_v = next_v

        if plan.has_audio:
            audio_chain = "[0:a]"
            if abs(plan.audio_gain_db) > 0.05:
                audio_chain += f"volume={plan.audio_gain_db:.2f}dB,"
            audio_chain += (
                f"loudnorm=I={plan.target_lufs:.1f}:TP=-1.5:LRA=11,"
                "aresample=44100[aout]"
            )
            filters.append(audio_chain)
        else:
            null_idx = 1 + len(plan.overlays)
            filters.append(f"[{null_idx}:a]anull[aout]")

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                f"[{current_v}]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                self.settings.ffmpeg.preset,
                "-crf",
                str(self.settings.ffmpeg.crf),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-threads",
                str(self.settings.ffmpeg.threads),
                "-movflags",
                "+faststart",
                "-shortest",
                plan.output_path,
            ]
        )
        return cmd

    def render(self, plan: EditPlan, log_dir: Path) -> AgentResult:
        """Run FFmpeg render and write command/stderr logs."""
        out_path = Path(plan.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        cmd = self.build_ffmpeg_command(plan)
        proc = run_subprocess(cmd)

        log_file = log_dir / f"ffmpeg_{plan.clip_id}_rev{plan.revision}.log"
        log_file.write_text(
            "COMMAND:\n" + " ".join(cmd) + "\n\nSTDERR:\n" + proc.stderr,
            encoding="utf-8",
        )

        if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            return AgentResult(
                success=False,
                error_code="FFMPEG_RENDER_FAILED",
                message=f"FFmpeg render failed (see {log_file.name}).",
                artifacts={"ffmpeg_log": str(log_file)},
            )

        return AgentResult(
            success=True,
            message=f"Rendered {out_path.name}",
            artifacts={"video": str(out_path), "ffmpeg_log": str(log_file)},
        )
