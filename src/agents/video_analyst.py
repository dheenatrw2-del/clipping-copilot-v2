"""Agent 3: Video Analyst Agent — offline audio energy, silence, scene cut, and transcript extraction."""

from __future__ import annotations

import re
import wave
from pathlib import Path

import numpy as np

from core.config import Settings
from core.contracts import load_contract, save_contract
from core.ffmpeg_utils import run_subprocess
from core.models import (
    AgentResult,
    EnergyPeak,
    JobManifest,
    SilenceInterval,
    TranscriptSegment,
    VideoAnalysis,
)

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)"
)
_SCENE_PTS_RE = re.compile(r"pts_time:([0-9.]+)")
_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def _hms_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    """Convert SRT timestamp components into seconds."""
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_file(srt_path: Path) -> list[TranscriptSegment]:
    """Parse a standard UTF-8 .srt subtitle file into TranscriptSegments."""
    content = srt_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not content:
        return []

    segments: list[TranscriptSegment] = []
    blocks = re.split(r"\r?\n\s*\r?\n", content)
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        time_idx = 1 if _SRT_TIME_RE.search(lines[1]) else 0
        match = _SRT_TIME_RE.search(lines[time_idx])
        if not match:
            continue
        start = _hms_to_seconds(*match.groups()[:4])
        end = _hms_to_seconds(*match.groups()[4:])
        text = " ".join(lines[time_idx + 1 :]).strip()
        if text and end > start:
            segments.append(
                TranscriptSegment(start=round(start, 3), end=round(end, 3), text=text)
            )
    return segments


class VideoAnalystAgent:
    """Analyzes source video locally using FFmpeg, numpy, and optional faster-whisper."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _extract_wav(self, video_path: Path, wav_path: Path) -> bool:
        """Extract 16kHz mono PCM WAV for fast local analysis."""
        proc = run_subprocess(
            [
                self.settings.ffmpeg.ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ]
        )
        return proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44

    def _detect_silences(self, wav_path: Path) -> list[SilenceInterval]:
        """Detect silent intervals using FFmpeg silencedetect."""
        proc = run_subprocess(
            [
                self.settings.ffmpeg.ffmpeg_bin,
                "-i",
                str(wav_path),
                "-af",
                "silencedetect=noise=-35dB:d=0.6",
                "-f",
                "null",
                "-",
            ]
        )
        silences: list[SilenceInterval] = []
        current_start: float | None = None
        for line in proc.stderr.splitlines():
            m_start = _SILENCE_START_RE.search(line)
            if m_start:
                current_start = float(m_start.group(1))
                continue
            m_end = _SILENCE_END_RE.search(line)
            if m_end and current_start is not None:
                end_t = float(m_end.group(1))
                dur = float(m_end.group(2))
                if end_t > current_start:
                    silences.append(
                        SilenceInterval(
                            start=round(current_start, 3),
                            end=round(end_t, 3),
                            duration=round(dur, 3),
                        )
                    )
                current_start = None
        return silences

    def _compute_energy_peaks(
        self,
        wav_path: Path,
        duration_seconds: float,
        min_clip_sec: float,
        max_clip_sec: float,
    ) -> list[EnergyPeak]:
        """Compute 1-second RMS energy buckets and locate top non-overlapping windows."""
        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if samples.size == 0 or sample_rate <= 0:
            return []

        bucket_size = sample_rate
        total_buckets = max(1, int(np.ceil(samples.size / bucket_size)))
        rms_scores: list[float] = []
        for idx in range(total_buckets):
            chunk = samples[idx * bucket_size : (idx + 1) * bucket_size]
            rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
            rms_scores.append(rms)

        target_len = int(min(max_clip_sec, max(min_clip_sec, min(25.0, duration_seconds))))
        window_buckets = max(1, min(target_len, len(rms_scores)))

        candidates: list[tuple[float, int, int]] = []
        for start_i in range(0, len(rms_scores) - window_buckets + 1):
            window = rms_scores[start_i : start_i + window_buckets]
            score = float(np.mean(window) + 0.5 * np.max(window))
            candidates.append((score, start_i, start_i + window_buckets))

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected: list[EnergyPeak] = []
        for score, s_i, e_i in candidates:
            if any(not (e_i <= p.start or s_i >= p.end) for p in selected):
                continue
            selected.append(
                EnergyPeak(
                    start=float(s_i),
                    end=min(float(e_i), duration_seconds),
                    peak_score=round(score, 2),
                    reason="audio_rms_peak",
                )
            )
            if len(selected) >= 5:
                break
        return selected

    def _detect_scene_cuts(self, video_path: Path) -> list[float]:
        """Detect visual scene change timestamps using FFmpeg."""
        proc = run_subprocess(
            [
                self.settings.ffmpeg.ffmpeg_bin,
                "-i",
                str(video_path),
                "-vf",
                "select='gt(scene,0.35)',showinfo",
                "-f",
                "null",
                "-",
            ]
        )
        cuts: list[float] = []
        for line in proc.stderr.splitlines():
            match = _SCENE_PTS_RE.search(line)
            if match:
                cuts.append(round(float(match.group(1)), 3))
        return cuts[:200]

    def _transcribe_with_whisper(self, wav_path: Path) -> list[TranscriptSegment] | None:
        """Attempt local offline transcription via faster-whisper if installed."""
        if not self.settings.whisper.enabled:
            return None
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError:
            return None

        model = WhisperModel(
            self.settings.whisper.model_size,
            device="cpu",
            compute_type=self.settings.whisper.compute_type,
            cpu_threads=self.settings.whisper.cpu_threads,
        )
        raw_segments, _ = model.transcribe(
            str(wav_path),
            language=self.settings.whisper.language,
            vad_filter=True,
        )
        results: list[TranscriptSegment] = []
        for seg in raw_segments:
            text = str(seg.text).strip()
            if text and seg.end > seg.start:
                results.append(
                    TranscriptSegment(
                        start=round(float(seg.start), 3),
                        end=round(float(seg.end), 3),
                        text=text,
                    )
                )
        return results

    def run(
        self,
        *,
        manifest: JobManifest,
        job_dir: Path,
        cache_dir: Path,
    ) -> AgentResult:
        """Analyze video or reuse cached analysis for identical video hash."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{manifest.video.file_hash}.json"
        out_path = job_dir / "analysis.json"

        # Skip cache if user supplied a custom .srt override for this job.
        if cache_path.exists() and not manifest.subtitle_override_path:
            cached = load_contract(VideoAnalysis, cache_path)
            cached.job_id = manifest.job_id
            save_contract(cached, out_path)
            return AgentResult(
                success=True,
                message="Loaded cached video analysis.",
                artifacts={"analysis": str(out_path), "cache_hit": "true"},
            )

        video_path = Path(manifest.video.path)
        wav_path = job_dir / "temp_audio.wav"
        silences: list[SilenceInterval] = []
        peaks: list[EnergyPeak] = []
        segments: list[TranscriptSegment] = []
        transcript_source = "none"

        has_wav = False
        if manifest.video.has_audio:
            has_wav = self._extract_wav(video_path, wav_path)

        try:
            if has_wav:
                silences = self._detect_silences(wav_path)
                peaks = self._compute_energy_peaks(
                    wav_path,
                    manifest.video.duration_seconds,
                    manifest.campaign.min_clip_seconds,
                    manifest.campaign.max_clip_seconds,
                )

            if manifest.subtitle_override_path:
                segments = parse_srt_file(Path(manifest.subtitle_override_path))
                transcript_source = "user_srt"
            elif has_wav:
                whisper_segments = self._transcribe_with_whisper(wav_path)
                if whisper_segments is not None:
                    segments = whisper_segments
                    transcript_source = "faster_whisper"

            scene_cuts = self._detect_scene_cuts(video_path)
        finally:
            if self.settings.pipeline.cleanup_temp_wav and wav_path.exists():
                wav_path.unlink(missing_ok=True)

        if not peaks:
            end_fallback = min(
                manifest.video.duration_seconds,
                manifest.campaign.max_clip_seconds,
            )
            peaks = [
                EnergyPeak(
                    start=0.0,
                    end=round(end_fallback, 3),
                    peak_score=1.0,
                    reason="default_start_window",
                )
            ]

        analysis = VideoAnalysis(
            job_id=manifest.job_id,
            video_hash=manifest.video.file_hash,
            transcript_source=transcript_source,
            no_speech_mode=(len(segments) == 0),
            segments=segments,
            energy_peaks=peaks,
            silences=silences,
            scene_cuts=scene_cuts,
        )
        save_contract(analysis, out_path)
        if not manifest.subtitle_override_path:
            save_contract(analysis, cache_path)

        return AgentResult(
            success=True,
            message=f"Video analysis complete (transcript={transcript_source}, peaks={len(peaks)}).",
            artifacts={"analysis": str(out_path), "cache_hit": "false"},
        )
