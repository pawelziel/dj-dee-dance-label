"""Smoke tests for the autonomous @DjDeeDance AI music label pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from src.audio_analysis import analyze_audio, build_lyric_timeline, format_lyrics_as_lrc, parse_lrc
from src.config import Config
from src.lyrics_planner import _build_prompt, plan_track
from src.music_generator import (
    _build_acestep_v15_args,
    _build_diffrhythm_args,
    _extract_literal_choices,
    _generate_procedural_edm,
)
from src.prompts import load_prompts, render_template
from src.state import HistoryStore
from src.video_renderer import render_music_video, render_thumbnail
from src.visual_generator import _build_cloudflare_payload, _format_flux_prompt, generate_scenes
from src.youtube_uploader import build_youtube_title


def test_config_and_bpm_bounds() -> None:
    cfg = Config()
    assert 130 <= cfg.bpm_min <= cfg.bpm_max <= 165
    assert cfg.youtube_category_id == "10"
    assert cfg.prompts_file == Path("config/prompts.yaml")


def test_cloudflare_flux_payload_strict_schema() -> None:
    long_prompt = "x" * 2500
    payload = _build_cloudflare_payload(long_prompt, steps=4)
    assert set(payload.keys()) == {"prompt", "steps"}
    assert "seed" not in payload
    assert len(payload["prompt"]) == 2048
    assert payload["steps"] == 4
    assert _build_cloudflare_payload("neon club", steps=99)["steps"] == 8
    assert _build_cloudflare_payload("neon club", steps=0)["steps"] == 1


def test_diffrhythm_and_acestep_schema_args() -> None:
    dr_params = [
        {"parameter_name": "lrc", "parameter_default": ""},
        {"parameter_name": "ref_audio_path", "parameter_default": {"url": "https://example.com/default.wav"}},
        {"parameter_name": "text_prompt", "parameter_default": None},
        {"parameter_name": "Music_Duration", "parameter_default": 95},
    ]
    dr_args = _build_diffrhythm_args(
        dr_params,
        lrc_prompt="[00:02.00]Go",
        text_prompt="Eurodance 138 BPM",
        target_duration=60,  # below slider minimum -> clamped to 95
        file_handle_fn=lambda url: f"HANDLE:{url}",
    )
    assert dr_args[0] == "[00:02.00]Go"
    assert dr_args[1] == "HANDLE:https://example.com/default.wav"
    assert dr_args[2] == "Eurodance 138 BPM"
    assert dr_args[3] == 95.0

    bp = plan_track(Config(), recent_titles=[], recent_subgenres=[])
    ace_params = [
        {
            "parameter_name": "selected_model",
            "label": "models",
            "parameter_default": "acestep-v15-xl-turbo",
            "python_type": {"type": "Literal['acestep-v15-xl-turbo', 'acestep-v15-turbo']"},
        },
        {"parameter_name": "generation_mode", "label": "", "parameter_default": "custom"},
        {"parameter_name": "param_4", "label": "Prompt", "parameter_default": None},
        {"parameter_name": "param_5", "label": "Lyrics", "parameter_default": None},
    ]
    assert _extract_literal_choices(ace_params[0]) == ["acestep-v15-xl-turbo", "acestep-v15-turbo"]
    ace_args = _build_acestep_v15_args(ace_params, bp, 120, selected_model="acestep-v15-turbo")
    assert ace_args[0] == "acestep-v15-turbo"
    assert ace_args[1] == "custom"
    assert ace_args[2] == bp.music_prompt
    assert ace_args[3] == bp.lyrics


def test_prompts_config_and_template_rendering() -> None:
    prompts = load_prompts("config/prompts.yaml")
    rendered = _build_prompt(
        prompts=prompts,
        bpm=138,
        subgenre="Eurodance",
        key_signature="A minor",
        num_scenes=4,
        recent_titles=["Old Track"],
        channel_handle="@DjDeeDance",
    )
    assert "Eurodance" in rendered
    assert "138" in rendered
    assert "Old Track" in rendered
    assert '"title":' in rendered
    assert "{bpm}" not in rendered
    assert "{subgenre}" not in rendered

    # Literal JSON braces remain intact when not listed as known placeholder keys
    assert render_template('{"custom": "{val}", "other": "{keep}"}', val="ok") == '{"custom": "ok", "other": "{keep}"}'

    flux_prompt = _format_flux_prompt("neon stage", prompts.visual)
    assert flux_prompt.startswith("neon stage, ")
    assert len(flux_prompt) <= prompts.visual.max_prompt_length
    assert prompts.visual.scene_style_suffix in flux_prompt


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
