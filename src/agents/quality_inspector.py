"""Agent 8: Quality Inspector Agent — deterministic ffprobe/FFmpeg/rule QA checks."""

from __future__ import annotations

import re
from pathlib import Path

from core.config import Settings
from core.contracts import save_contract
from core.ffmpeg_utils import FFmpegExecutionError, probe_media, run_subprocess
from core.models import ClipCandidate, EditPlan, JobManifest, QAIssue, QAReport

_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?[0-9.]+)\s*dB")
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?[0-9.]+)\s*dB")
_BLACK_RE = re.compile(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)")
_FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9.]+)")
_FREEZE_END_RE = re.compile(r"freeze_end:\s*([0-9.]+)")


class QualityInspectorAgent:
    """Runs automated technical and campaign compliance checks on rendered MP4 clips."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _measure_volume(self, video_path: Path) -> tuple[float | None, float | None]:
        """Measure mean and max audio volume in dB via FFmpeg volumedetect."""
        proc = run_subprocess(
            [
                self.settings.ffmpeg.ffmpeg_bin,
                "-i",
                str(video_path),
                "-af",
                "volumedetect",
                "-f",
                "null",
                "-",
            ]
        )
        mean_db: float | None = None
        max_db: float | None = None
        for line in proc.stderr.splitlines():
            m_mean = _MEAN_VOL_RE.search(line)
            if m_mean:
                mean_db = float(m_mean.group(1))
            m_max = _MAX_VOL_RE.search(line)
            if m_max:
                max_db = float(m_max.group(1))
        return mean_db, max_db

    def _detect_black_intervals(self, video_path: Path) -> list[tuple[float, float]]:
        """Detect black frame intervals lasting >= 0.4s."""
        proc = run_subprocess(
            [
                self.settings.ffmpeg.ffmpeg_bin,
                "-i",
                str(video_path),
                "-vf",
                "blackdetect=d=0.4:pix_th=0.10",
                "-f",
                "null",
                "-",
            ]
        )
        intervals: list[tuple[float, float]] = []
        for line in proc.stderr.splitlines():
            m = _BLACK_RE.search(line)
            if m:
                intervals.append((round(float(m.group(1)), 3), round(float(m.group(2)), 3)))
        return intervals

    def _detect_freeze_intervals(self, video_path: Path) -> list[tuple[float, float]]:
        """Detect frozen video intervals lasting >= 2.0s."""
        proc = run_subprocess(
            [
                self.settings.ffmpeg.ffmpeg_bin,
                "-i",
                str(video_path),
                "-vf",
                "freezedetect=n=-60dB:d=2.0",
                "-f",
                "null",
                "-",
            ]
        )
        intervals: list[tuple[float, float]] = []
        start_t: float | None = None
        for line in proc.stderr.splitlines():
            m_s = _FREEZE_START_RE.search(line)
            if m_s:
                start_t = float(m_s.group(1))
                continue
            m_e = _FREEZE_END_RE.search(line)
            if m_e and start_t is not None:
                intervals.append((round(start_t, 3), round(float(m_e.group(1)), 3)))
                start_t = None
        return intervals

    def inspect(
        self,
        *,
        manifest: JobManifest,
        clip: ClipCandidate,
        plan: EditPlan,
        clip_dir: Path,
    ) -> QAReport:
        """Inspect rendered clip and emit a structured QAReport."""
        video_path = Path(plan.output_path)
        issues: list[QAIssue] = []

        if not video_path.exists() or video_path.stat().st_size == 0:
            issues.append(
                QAIssue(
                    code="FILE_INVALID",
                    message="Rendered MP4 file is missing or empty.",
                )
            )
            report = QAReport(
                clip_id=plan.clip_id,
                revision=plan.revision,
                passed=False,
                issues=issues,
            )
            save_contract(report, clip_dir / "qa_report.json")
            return report

        try:
            probe = probe_media(video_path, self.settings.ffmpeg.ffprobe_bin)
        except FFmpegExecutionError as exc:
            issues.append(QAIssue(code="FILE_INVALID", message=str(exc)))
            report = QAReport(
                clip_id=plan.clip_id,
                revision=plan.revision,
                passed=False,
                issues=issues,
            )
            save_contract(report, clip_dir / "qa_report.json")
            return report

        streams = probe.get("streams", [])
        fmt = probe.get("format", {})
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        measured_dur = round(float(fmt.get("duration") or 0.0), 3)
        measured_w = int(v_stream.get("width") or 0) if v_stream else 0
        measured_h = int(v_stream.get("height") or 0) if v_stream else 0

        if measured_w != plan.target_width or measured_h != plan.target_height:
            issues.append(
                QAIssue(
                    code="RESOLUTION_MISMATCH",
                    message=f"Expected {plan.target_width}x{plan.target_height}, got {measured_w}x{measured_h}.",
                    metric={"width": measured_w, "height": measured_h},
                )
            )

        if measured_dur + 0.25 < manifest.campaign.min_clip_seconds:
            issues.append(
                QAIssue(
                    code="DURATION_TOO_SHORT",
                    message=f"Clip duration {measured_dur}s is below minimum {manifest.campaign.min_clip_seconds}s.",
                    metric={"duration": measured_dur},
                )
            )
        if measured_dur - 0.25 > manifest.campaign.max_clip_seconds:
            issues.append(
                QAIssue(
                    code="DURATION_TOO_LONG",
                    message=f"Clip duration {measured_dur}s exceeds maximum {manifest.campaign.max_clip_seconds}s.",
                    metric={"duration": measured_dur},
                )
            )

        mean_vol: float | None = None
        max_vol: float | None = None
        if a_stream is None:
            issues.append(QAIssue(code="AUDIO_MISSING", message="Output MP4 has no audio track."))
        elif plan.has_audio:
            mean_vol, max_vol = self._measure_volume(video_path)
            if mean_vol is not None and mean_vol < -32.0:
                issues.append(
                    QAIssue(
                        code="AUDIO_TOO_QUIET",
                        message=f"Mean audio volume ({mean_vol:.1f} dB) is too quiet.",
                        metric={"mean_volume_db": mean_vol},
                    )
                )
            if max_vol is not None and mean_vol is not None and max_vol > -0.1 and mean_vol > -6.0:
                issues.append(
                    QAIssue(
                        code="AUDIO_CLIPPING",
                        message=f"Audio may be clipping (max={max_vol:.1f} dB).",
                        metric={"max_volume_db": max_vol},
                    )
                )

        black_intervals = self._detect_black_intervals(video_path)
        if black_intervals:
            issues.append(
                QAIssue(
                    code="BLACK_FRAMES_DETECTED",
                    message=f"Detected {len(black_intervals)} black frame interval(s).",
                    metric={"intervals": black_intervals},
                )
            )

        freeze_intervals = self._detect_freeze_intervals(video_path)
        if freeze_intervals:
            issues.append(
                QAIssue(
                    code="FREEZE_FRAMES_DETECTED",
                    message=f"Detected {len(freeze_intervals)} frozen frame interval(s).",
                    metric={"intervals": freeze_intervals},
                )
            )

        combined_text = f"{clip.hook_title} {clip.social_caption}".lower()
        for banned in manifest.campaign.banned_words:
            word = banned.strip().lower()
            if word and word in combined_text:
                issues.append(
                    QAIssue(
                        code="BANNED_WORD_FOUND",
                        message=f"Banned campaign term '{banned}' found in clip text.",
                        metric={"word": banned},
                    )
                )

        has_ticker_overlay = any(ov.kind == "ticker" for ov in plan.overlays)
        if not has_ticker_overlay:
            issues.append(
                QAIssue(
                    code="MISSING_CAMPAIGN_TEXT",
                    message="Ticker overlay is missing from the edit plan.",
                )
            )

        passed = not any(issue.severity == "error" for issue in issues)
        report = QAReport(
            clip_id=plan.clip_id,
            revision=plan.revision,
            passed=passed,
            measured_duration=measured_dur,
            measured_width=measured_w,
            measured_height=measured_h,
            mean_volume_db=mean_vol,
            max_volume_db=max_vol,
            black_intervals=black_intervals,
            freeze_intervals=freeze_intervals,
            issues=issues,
        )
        save_contract(report, clip_dir / f"qa_report_rev{plan.revision}.json")
        save_contract(report, clip_dir / "qa_report.json")
        return report
