"""Lyrics, metadata, and storyboard planner powered by Google Gemini Free Tier."""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

from .config import Config
from .models import TrackBlueprint
from .prompts import PromptsConfig, load_prompts, render_template

logger = logging.getLogger(__name__)


def _extract_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fence_match:
        raw = fence_match.group(1)
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    return json.loads(raw)


def _build_prompt(
    *,
    prompts: PromptsConfig,
    bpm: int,
    subgenre: str,
    key_signature: str,
    num_scenes: int,
    recent_titles: list[str],
    channel_handle: str,
) -> str:
    avoid = ", ".join(recent_titles[-25:]) if recent_titles else "none"
    return render_template(
        prompts.planner.blueprint_template,
        channel_handle=channel_handle,
        subgenre=subgenre,
        bpm=bpm,
        key_signature=key_signature,
        avoid_titles=avoid,
        num_scenes=num_scenes,
    )


def _fallback_blueprint(
    *,
    prompts: PromptsConfig,
    bpm: int,
    subgenre: str,
    key_signature: str,
    num_scenes: int,
    recent_titles: list[str],
    channel_handle: str,
) -> TrackBlueprint:
    recent_lower = {t.lower() for t in recent_titles}
    available = [t for t in prompts.fallback.titles if t.lower() not in recent_lower]
    title = random.choice(available) if available else f"Neon Drive {random.randint(10, 99)}"
    palette = random.choice(prompts.planner.palettes)

    lyrics = render_template(prompts.fallback.lyrics_template, title=title)
    base_scenes = prompts.fallback.scene_prompts
    scene_prompts = [base_scenes[i % len(base_scenes)] for i in range(num_scenes)]

    music_prompt = render_template(
        prompts.fallback.music_prompt_template,
        subgenre=subgenre,
        bpm=bpm,
        key_signature=key_signature,
    )
    subgenre_hashtag = subgenre.replace(" ", "").replace("-", "")
    description = render_template(
        prompts.fallback.description_template,
        title=title,
        subgenre=subgenre,
        subgenre_hashtag=subgenre_hashtag,
        bpm=bpm,
        key_signature=key_signature,
        channel_handle=channel_handle,
    )
    tags = [
        render_template(tag, subgenre_lower=subgenre.lower(), bpm=bpm)
        for tag in prompts.fallback.tags_template
    ]
    return TrackBlueprint(
        title=title,
        subgenre=subgenre,
        bpm=bpm,
        key_signature=key_signature,
        mood="euphoric high-energy",
        color_palette=palette,
        music_prompt=music_prompt,
        lyrics=lyrics,
        language="en",
        scene_prompts=scene_prompts,
        description=description,
        tags=tags,
        source="fallback",
    )


def _normalize_blueprint(
    data: dict[str, Any],
    *,
    prompts: PromptsConfig,
    bpm: int,
    subgenre: str,
    key_signature: str,
    config: Config,
) -> TrackBlueprint:
    title = str(data.get("title") or "Neon Pulse Tonight").strip().strip("\"'")
    title = re.sub(r"\s+", " ", title)[:85]
    raw_bpm = data.get("bpm", bpm)
    try:
        final_bpm = int(raw_bpm)
    except (TypeError, ValueError):
        final_bpm = bpm
    final_bpm = max(config.bpm_min, min(config.bpm_max, final_bpm))

    palette = data.get("color_palette")
    if not isinstance(palette, list) or len(palette) < 3:
        palette = random.choice(prompts.planner.palettes)
    palette = [str(c) if re.fullmatch(r"#[0-9A-Fa-f]{6}", str(c)) else "#00F5FF" for c in palette[:3]]

    scenes = data.get("scene_prompts")
    if not isinstance(scenes, list) or len(scenes) < 2:
        scenes = _fallback_blueprint(
            prompts=prompts,
            bpm=final_bpm,
            subgenre=subgenre,
            key_signature=key_signature,
            num_scenes=config.num_video_scenes,
            recent_titles=[],
            channel_handle=config.youtube_channel_handle,
        ).scene_prompts
    scenes = [str(s).strip() for s in scenes if str(s).strip()]
    while len(scenes) < config.num_video_scenes:
        scenes.append(scenes[-1])
    scenes = scenes[: config.num_video_scenes]

    tags = data.get("tags")
    if not isinstance(tags, list):
        tags = ["edm", "dance", "electronic music", "ai music", f"{final_bpm} bpm"]
    tags = [str(t).strip()[:40] for t in tags if str(t).strip()][:15]

    description = str(data.get("description") or "").strip()
    if "AI" not in description and "synthetic" not in description.lower():
        description += render_template(
            prompts.fallback.ai_disclosure_footer,
            channel_handle=config.youtube_channel_handle,
        )
    description = description[:4500]

    lyrics = str(data.get("lyrics") or "").strip()
    if not lyrics:
        lyrics = _fallback_blueprint(
            prompts=prompts,
            bpm=final_bpm,
            subgenre=subgenre,
            key_signature=key_signature,
            num_scenes=config.num_video_scenes,
            recent_titles=[],
            channel_handle=config.youtube_channel_handle,
        ).lyrics

    music_prompt = str(data.get("music_prompt") or "").strip()
    if str(final_bpm) not in music_prompt:
        music_prompt = f"{subgenre}, {final_bpm} BPM, {key_signature}, {music_prompt}".strip(", ")

    return TrackBlueprint(
        title=title,
        subgenre=str(data.get("subgenre") or subgenre).strip(),
        bpm=final_bpm,
        key_signature=str(data.get("key_signature") or key_signature).strip(),
        mood=str(data.get("mood") or "euphoric high-energy").strip(),
        color_palette=palette,
        music_prompt=music_prompt,
        lyrics=lyrics,
        language=str(data.get("language") or "en").strip()[:5] or "en",
        scene_prompts=scenes,
        description=description,
        tags=tags,
        vocal_style=str(data.get("vocal_style") or "energetic dance vocals").strip(),
        visual_theme=str(data.get("visual_theme") or "neon club lasers").strip(),
        source=str(data.get("_source") or "gemini"),
    )


def plan_track(config: Config, recent_titles: list[str], recent_subgenres: list[str]) -> TrackBlueprint:
    prompts = load_prompts(config.prompts_file)
    bpm = random.randint(config.bpm_min, config.bpm_max)
    subgenres = prompts.planner.subgenres
    subgenre_pool = [s for s in subgenres if s not in recent_subgenres[-3:]] or subgenres
    subgenre = random.choice(subgenre_pool)
    key_signature = random.choice(prompts.planner.keys)

    if not config.gemini_api_key:
        logger.warning("GEMINI_API_KEY not set — using built-in Dance/EDM blueprint generator.")
        return _fallback_blueprint(
            prompts=prompts,
            bpm=bpm,
            subgenre=subgenre,
            key_signature=key_signature,
            num_scenes=config.num_video_scenes,
            recent_titles=recent_titles,
            channel_handle=config.youtube_channel_handle,
        )

    prompt = _build_prompt(
        prompts=prompts,
        bpm=bpm,
        subgenre=subgenre,
        key_signature=key_signature,
        num_scenes=config.num_video_scenes,
        recent_titles=recent_titles,
        channel_handle=config.youtube_channel_handle,
    )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        logger.warning("google-genai not installed (%s) — using fallback blueprint.", exc)
        return _fallback_blueprint(
            prompts=prompts,
            bpm=bpm,
            subgenre=subgenre,
            key_signature=key_signature,
            num_scenes=config.num_video_scenes,
            recent_titles=recent_titles,
            channel_handle=config.youtube_channel_handle,
        )

    client = genai.Client(api_key=config.gemini_api_key)
    models_to_try = [config.gemini_model]
    if config.gemini_fallback_model and config.gemini_fallback_model != config.gemini_model:
        models_to_try.append(config.gemini_fallback_model)

    for model_name in models_to_try:
        try:
            logger.info("Planning track with Gemini model: %s (%s, %d BPM)", model_name, subgenre, bpm)
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=1.0,
                    response_mime_type="application/json",
                ),
            )
            text = (response.text or "").strip()
            if not text:
                raise ValueError("Empty response from Gemini")
            data = _extract_json(text)
            data["_source"] = f"gemini:{model_name}"
            bp = _normalize_blueprint(
                data,
                prompts=prompts,
                bpm=bpm,
                subgenre=subgenre,
                key_signature=key_signature,
                config=config,
            )
            logger.info("Blueprint created: '%s' | %s | %d BPM | %s", bp.title, bp.subgenre, bp.bpm, bp.key_signature)
            return bp
        except Exception as exc:
            logger.warning("Gemini model %s failed: %s", model_name, exc)

    logger.warning("All Gemini models failed — falling back to built-in blueprint.")
    return _fallback_blueprint(
        prompts=prompts,
        bpm=bpm,
        subgenre=subgenre,
        key_signature=key_signature,
        num_scenes=config.num_video_scenes,
        recent_titles=recent_titles,
        channel_handle=config.youtube_channel_handle,
    )
