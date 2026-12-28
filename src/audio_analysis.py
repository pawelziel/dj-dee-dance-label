"""Audio feature extraction (beat pulse, RMS energy, spectrum bands) and LRC timing."""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .models import LyricLine

logger = logging.getLogger(__name__)


@dataclass
class AudioFeatures:
    duration_seconds: float
    fps: int
    num_frames: int
    rms_energy: np.ndarray        # shape: (num_frames,), normalized 0..1
    bass_energy: np.ndarray       # shape: (num_frames,), normalized 0..1
    spectrum_bars: np.ndarray     # shape: (num_frames, num_bars), normalized 0..1


def probe_duration(audio_path: str | Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def decode_mono_pcm(audio_path: str | Path, sample_rate: int = 22050) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    samples = np.frombuffer(raw, dtype=np.float32)
    return samples


def analyze_audio(audio_path: str | Path, fps: int = 24, num_bars: int = 40) -> AudioFeatures:
    sr = 22050
    samples = decode_mono_pcm(audio_path, sample_rate=sr)
    if samples.size == 0:
        raise ValueError(f"Decoded empty audio from {audio_path}")

    duration = float(samples.size) / float(sr)
    num_frames = max(1, int(np.ceil(duration * fps)))
    hop = sr / float(fps)
    win_size = 1024
    window = np.hanning(win_size).astype(np.float32)
    freqs = np.fft.rfftfreq(win_size, d=1.0 / sr)

    # Log-spaced frequency edges from 45 Hz to 9500 Hz for spectrum visualizer
    edges = np.geomspace(45.0, 9500.0, num_bars + 1)
    bar_bins: list[tuple[int, int]] = []
    for i in range(num_bars):
        lo = int(np.searchsorted(freqs, edges[i], side="left"))
        hi = int(np.searchsorted(freqs, edges[i + 1], side="right"))
        if hi <= lo:
            hi = min(lo + 1, freqs.size)
        bar_bins.append((lo, hi))

    bass_lo = int(np.searchsorted(freqs, 35.0, side="left"))
    bass_hi = int(np.searchsorted(freqs, 145.0, side="right"))

    rms = np.zeros(num_frames, dtype=np.float32)
    bass = np.zeros(num_frames, dtype=np.float32)
    bars = np.zeros((num_frames, num_bars), dtype=np.float32)

    padded = np.pad(samples, (win_size // 2, win_size // 2), mode="constant")
    for idx in range(num_frames):
        center = int(idx * hop) + win_size // 2
        chunk = padded[center - win_size // 2 : center + win_size // 2]
        if chunk.size < win_size:
            chunk = np.pad(chunk, (0, win_size - chunk.size))
        rms[idx] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
        spec = np.abs(np.fft.rfft(chunk * window))
        bass[idx] = float(np.mean(spec[bass_lo:bass_hi]) + 1e-8)
        for b_idx, (lo, hi) in enumerate(bar_bins):
            bars[idx, b_idx] = float(np.mean(spec[lo:hi]) + 1e-8)

    def _norm(arr: np.ndarray, percentile: float = 98.0) -> np.ndarray:
        scale = float(np.percentile(arr, percentile))
        if scale <= 1e-8:
            return np.zeros_like(arr)
        return np.clip(arr / scale, 0.0, 1.0)

    rms_n = _norm(rms)
    bass_n = _norm(bass)
    # Apply slight attack/decay smoothing to bars so animation feels crisp and club-grade
    bars_n = _norm(np.log1p(bars * 2.5), percentile=99.0)
    for idx in range(1, num_frames):
        bars_n[idx] = np.maximum(bars_n[idx], bars_n[idx - 1] * 0.72)
        bass_n[idx] = max(bass_n[idx], bass_n[idx - 1] * 0.65)
        rms_n[idx] = max(rms_n[idx], rms_n[idx - 1] * 0.80)

    return AudioFeatures(
        duration_seconds=duration,
        fps=fps,
        num_frames=num_frames,
        rms_energy=rms_n,
        bass_energy=bass_n,
        spectrum_bars=bars_n,
    )


_LRC_PATTERN = re.compile(r"\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]\s*(.+)")


def parse_lrc(lrc_text: str, duration_seconds: float) -> list[LyricLine]:
    raw: list[tuple[float, str]] = []
    for line in lrc_text.splitlines():
        m = _LRC_PATTERN.match(line.strip())
        if not m:
            continue
        mins = int(m.group(1))
        secs = float(m.group(2))
        text = m.group(3).strip()
        if not text or text.startswith("["):
            continue
        t = mins * 60.0 + secs
        if 0.0 <= t < duration_seconds:
            raw.append((t, text))
    if not raw:
        return []
    raw.sort(key=lambda x: x[0])
    result: list[LyricLine] = []
    for i, (start, text) in enumerate(raw):
        end = raw[i + 1][0] - 0.1 if i + 1 < len(raw) else min(duration_seconds - 1.5, start + 4.5)
        end = max(start + 0.8, min(end, duration_seconds - 0.5))
        result.append(LyricLine(start=start, end=end, text=text))
    return result


def build_lyric_timeline(lyrics: str, duration_seconds: float, lrc_text: str = "") -> list[LyricLine]:
    if lrc_text:
        parsed = parse_lrc(lrc_text, duration_seconds)
        if len(parsed) >= 3:
            logger.info("Using %d synced LRC lyric cues from AI music model.", len(parsed))
            return parsed

    lines: list[str] = []
    for raw in lyrics.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            continue
        lines.append(s)
    if not lines:
        return []

    intro_pad = min(6.0, duration_seconds * 0.06)
    outro_pad = min(6.0, duration_seconds * 0.06)
    usable = max(10.0, duration_seconds - intro_pad - outro_pad)
    step = usable / float(len(lines))

    timeline: list[LyricLine] = []
    for i, text in enumerate(lines):
        start = intro_pad + i * step
        end = min(duration_seconds - outro_pad, start + step * 0.94)
        timeline.append(LyricLine(start=start, end=end, text=text))
    return timeline


def format_lyrics_as_lrc(lyrics: str, duration_seconds: float) -> str:
    """Convert plain structured lyrics into approximate LRC timestamps for DiffRhythm."""
    timeline = build_lyric_timeline(lyrics, duration_seconds)
    out: list[str] = []
    for cue in timeline:
        mins = int(cue.start // 60)
        secs = cue.start - mins * 60
        out.append(f"[{mins:02d}:{secs:05.2f}]{cue.text}")
    return "\n".join(out)
