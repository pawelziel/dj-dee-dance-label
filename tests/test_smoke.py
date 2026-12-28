"""Smoke tests for the autonomous @DjDeeDance AI music label pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from src.audio_analysis import analyze_audio, build_lyric_timeline, format_lyrics_as_lrc, parse_lrc
from src.config import Config
from src.lyrics_planner import plan_track
from src.music_generator import _generate_procedural_edm
from src.state import HistoryStore
from src.video_renderer import render_music_video, render_thumbnail
from src.visual_generator import generate_scenes
from src.youtube_uploader import build_youtube_title


def test_config_and_bpm_bounds() -> None:
    cfg = Config()
    assert 130 <= cfg.bpm_min <= cfg.bpm_max <= 165
    assert cfg.youtube_category_id == "10"


def test_lrc_roundtrip() -> None:
    lyrics = "[Verse 1]\nLine one\nLine two\n[Chorus]\nLine three\nLine four"
    lrc = format_lyrics_as_lrc(lyrics, 60.0)
    parsed = parse_lrc(lrc, 60.0)
    assert len(parsed) == 4
    assert parsed[0].text == "Line one"


def test_history_store(tmp_path: Path) -> None:
    h = HistoryStore(tmp_path / "history.json")
    h.record(
        title="Electric Horizon",
        subgenre="Eurodance",
        bpm=138,
        key_signature="A minor",
        mood="euphoric",
        audio_provider="procedural",
        visual_provider="procedural-neon",
        youtube_video_id="abc123",
    )
    h2 = HistoryStore(tmp_path / "history.json")
    assert h2.recent_titles() == ["Electric Horizon"]


def test_end_to_end_dry_pipeline(tmp_path: Path) -> None:
    os.environ["GEMINI_API_KEY"] = ""
    os.environ["CLOUDFLARE_ACCOUNT_ID"] = ""
    os.environ["CLOUDFLARE_API_TOKEN"] = ""
    os.environ["TARGET_DURATION_SECONDS"] = "30"
    os.environ["VIDEO_WIDTH"] = "640"
    os.environ["VIDEO_HEIGHT"] = "360"
    os.environ["VIDEO_FPS"] = "12"
    os.environ["NUM_VIDEO_SCENES"] = "3"

    cfg = Config()
    bp = plan_track(cfg, recent_titles=[], recent_subgenres=[])
    assert 130 <= bp.bpm <= 150
    assert len(build_youtube_title(bp)) <= 100

    audio = _generate_procedural_edm(bp, cfg, tmp_path)
    assert Path(audio.audio_path).exists()
    assert audio.duration_seconds >= 20.0

    feats = analyze_audio(audio.audio_path, fps=cfg.video_fps, num_bars=24)
    assert feats.spectrum_bars.shape[1] == 24
    assert len(build_lyric_timeline(bp.lyrics, audio.duration_seconds)) >= 4

    scenes, vis_provider, _ = generate_scenes(bp, cfg, tmp_path)
    assert len(scenes) == 3
    assert vis_provider == "procedural-neon"

    thumb = render_thumbnail(bp, scenes, cfg, tmp_path / "thumb.jpg")
    assert thumb.exists() and thumb.stat().st_size > 10_000

    video = render_music_video(bp, audio, scenes, cfg, tmp_path / "video.mp4")
    assert video.exists() and video.stat().st_size > 100_000
