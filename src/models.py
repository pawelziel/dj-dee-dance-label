"""Shared data models for tracks, lyrics, visuals, and run outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LyricLine:
    start: float
    end: float
    text: str


@dataclass
class TrackBlueprint:
    title: str
    subgenre: str
    bpm: int
    key_signature: str
    mood: str
    color_palette: list[str]
    music_prompt: str
    lyrics: str
    language: str
    scene_prompts: list[str]
    description: str
    tags: list[str]
    vocal_style: str = "energetic female & synth-processed pop-dance vocals"
    visual_theme: str = "cyberpunk neon club & festival lasers"
    source: str = "gemini"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AudioResult:
    audio_path: str
    duration_seconds: float
    provider: str
    sample_rate: int = 44100
    lrc_text: str = ""
    is_instrumental: bool = False


@dataclass
class RunResult:
    blueprint: TrackBlueprint
    audio_provider: str
    visual_provider: str
    audio_path: str
    video_path: str
    thumbnail_path: str
    youtube_video_id: str | None = None
    youtube_url: str | None = None
    warnings: list[str] = field(default_factory=list)
