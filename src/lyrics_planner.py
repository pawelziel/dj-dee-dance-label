"""Lyrics, metadata, and storyboard planner powered by Google Gemini Free Tier."""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

from .config import Config
from .models import TrackBlueprint

logger = logging.getLogger(__name__)

SUBGENRES = [
    "Eurodance",
    "Big Room House",
    "Progressive Dance",
    "Future Rave",
    "Trance Anthem",
    "Festival EDM",
    "Uplifting Hands-Up",
    "Melodic Techno-Dance",
    "Slap House",
    "Electro Pop Dance",
]

KEYS = [
    "A minor",
    "C minor",
    "D minor",
    "E minor",
    "F minor",
    "G minor",
    "F# minor",
    "B minor",
    "C major",
    "G major",
    "D major",
    "A major",
]

PALETTES = [
    ["#00F5FF", "#FF00AA", "#7B2FFF"],
    ["#FF3D81", "#FFD166", "#3A86FF"],
    ["#00FF9D", "#00B8FF", "#8B5CF6"],
    ["#FF6B00", "#FF006E", "#4CC9F0"],
    ["#72EFDD", "#6930C3", "#F72585"],
]

FALLBACK_TITLES = [
    "Neon Pulse Tonight",
    "Afterglow Horizon",
    "Midnight Velocity",
    "Electric Heartbeat",
    "Skyline Euphoria",
    "Chasing Starlight",
    "Static Into Gold",
    "Zero Gravity Drop",
    "Ultraviolet Rush",
    "Lights Across The Floor",
    "Heartbeat Overdrive",
    "Break The Silence",
]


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
    bpm: int,
    subgenre: str,
    key_signature: str,
    num_scenes: int,
    recent_titles: list[str],
    channel_handle: str,
) -> str:
    avoid = ", ".join(recent_titles[-25:]) if recent_titles else "none"
    return f"""You are the executive music producer and creative director for the autonomous Dance/EDM label {channel_handle}.
Create ONE brand-new, catchy, original Dance/EDM single blueprint strictly in JSON (no markdown fences, no extra prose).

Constraints:
- Subgenre: {subgenre}
- BPM: {bpm} (must be {bpm})
- Key signature: {key_signature}
- Language of lyrics: English (club/festival anthem style, uplifting, energetic, singable)
- Avoid reusing or echoing these recent titles: {avoid}
- Lyrics structure MUST fit a ~2 minute radio/club edit with section tags on their own lines:
  [Verse 1]
  4 short rhythmic lines
  [Pre-Chorus]
  2-4 building lines
  [Chorus]
  4 memorable hook lines
  [Drop]
  1-2 punchy vocal chop lines
  [Verse 2]
  4 lines
  [Chorus]
  4 memorable hook lines
  [Outro]
  2 fading lines
- Include exactly {num_scenes} distinct visual scene prompts in English for FLUX.1 image generation (16:9 cinematic music video frames matching the lyrics and emotional arc: intro, verse, build-up, peak drop, breakdown, finale).
  IMPORTANT: Do NOT include words, logos, letters, text, or watermarks inside any scene_prompt! Describe lighting, environment, camera angle, neon colors, atmosphere.
- Return valid JSON with EXACT keys:
{{
  "title": "Short catchy song title (2-4 words, no quotes, no emoji)",
  "subgenre": "{subgenre}",
  "bpm": {bpm},
  "key_signature": "{key_signature}",
  "mood": "e.g. euphoric, hypnotic, high-energy",
  "vocal_style": "short description of voice & energy",
  "visual_theme": "overall music video visual concept",
  "color_palette": ["#hex1", "#hex2", "#hex3"],
  "music_prompt": "concise rich style prompt for AI music model (genre, {bpm} BPM, {key_signature}, synths, bassline, four-on-the-floor kick, sidechain, vocal delivery, club mastering)",
  "lyrics": "full structured lyrics with [Verse 1], [Pre-Chorus], [Chorus], [Drop], [Verse 2], [Chorus], [Outro]",
  "scene_prompts": ["scene 1...", "scene 2...", ...],
  "description": "Engaging YouTube description in English (2-3 short lines, mention {bpm} BPM, {subgenre}, AI-generated music & visuals, and {channel_handle}, plus 3-5 hashtags)",
  "tags": ["dance", "edm", "electronic music", "... up to 12 tags"]
}}"""


def _fallback_blueprint(
    *,
    bpm: int,
    subgenre: str,
    key_signature: str,
    num_scenes: int,
    recent_titles: list[str],
    channel_handle: str,
) -> TrackBlueprint:
    recent_lower = {t.lower() for t in recent_titles}
    available = [t for t in FALLBACK_TITLES if t.lower() not in recent_lower]
    title = random.choice(available) if available else f"Neon Drive {random.randint(10, 99)}"
    palette = random.choice(PALETTES)

    lyrics = (
        "[Verse 1]\n"
        "City lights are burning blue across the midnight sky\n"
        "Hear the bassline rising up and feel the speakers cry\n"
        "Leave the quiet world behind, tonight we come alive\n"
        "Chasing echoes on the floor at one hundred miles high\n"
        "\n"
        "[Pre-Chorus]\n"
        "Hands up higher, sparks begin to fall\n"
        "Feel the static breaking through the wall\n"
        "\n"
        "[Chorus]\n"
        f"{title}, burning through the dark\n"
        "Every heartbeat lighting up a spark\n"
        "Spin the lasers till the morning breaks\n"
        "We own the rhythm that the bassline makes\n"
        "\n"
        "[Drop]\n"
        "Feel the rush, don't let go\n"
        "Turn it up, let it glow\n"
        "\n"
        "[Verse 2]\n"
        "Reflections dancing on the glass in ultraviolet rain\n"
        "Every synth wave pulls us close and washes out the pain\n"
        "Strobes are painting silver wings above the moving crowd\n"
        "Say the name into the night and sing it twice as loud\n"
        "\n"
        "[Chorus]\n"
        f"{title}, burning through the dark\n"
        "Every heartbeat lighting up a spark\n"
        "Spin the lasers till the morning breaks\n"
        "We own the rhythm that the bassline makes\n"
        "\n"
        "[Outro]\n"
        "Fading into sunrise gold\n"
        "Hold the beat, never fold\n"
    )

    base_scenes = [
        "wide aerial night shot of a futuristic neon metropolis skyline with glowing rain-slick boulevards, cyan and magenta volumetric fog, ultra detailed cinematic photography",
        "silhouette of an energetic electronic music DJ booth illuminated by sweeping cyan laser beams inside a massive futuristic glass warehouse club, hazy atmosphere, wide shot",
        "dynamic tunnel of glowing geometric light arches rushing forward in deep violet and electric pink, cyberpunk motion blur, photorealistic lighting",
        "massive festival crowd with hands raised bathed in golden strobe flares and turquoise lasers cutting through dense stage smoke, dramatic low angle",
        "dreamy slow-motion reflection of glowing neon skyscrapers on calm dark ocean waves under starry aurora sky, rich blues and magentas, wide cinematic frame",
        "radiant sunrise breaking over a futuristic coastal skyline above fading festival lights and glowing clouds, warm amber and electric cyan contrast, cinematic wide shot",
        "macro shot of glowing translucent equalizer crystals vibrating with light particles in dark studio space, vibrant neon spectrum lighting, shallow depth of field",
        "lone silhouetted dancer standing on a mirror-wet rooftop overlooking a glittering cyberpunk skyline surrounded by floating glowing embers, moody cinematic shot",
    ]
    scene_prompts = [base_scenes[i % len(base_scenes)] for i in range(num_scenes)]

    music_prompt = (
        f"High-energy {subgenre}, {bpm} BPM, {key_signature}, four-on-the-floor punchy kick drum, "
        "sidechained supersaw chords, rolling acid-tinged bassline, soaring uplifting lead melody, "
        "crispy offbeat hi-hats, cinematic build-up risers, explosive festival drop, "
        "clean energetic pop-dance vocals, loud club master, stereo wide"
    )
    description = (
        f"{title} — Original AI-generated {subgenre} anthem at {bpm} BPM ({key_signature}).\n"
        f"Music, lyrics, and visuals autonomously produced for {channel_handle}.\n\n"
        f"Contains synthetic AI-generated audio and visuals.\n"
        f"#EDM #DanceMusic #{subgenre.replace(' ', '').replace('-', '')} #AI #DjDeeDance"
    )
    tags = [
        "edm",
        "dance music",
        subgenre.lower(),
        f"{bpm} bpm",
        "club music",
        "festival anthem",
        "electronic music",
        "ai music",
        "dj dee",
        "workout music",
        "party mix",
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


def _normalize_blueprint(data: dict[str, Any], *, bpm: int, subgenre: str, key_signature: str, config: Config) -> TrackBlueprint:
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
        palette = random.choice(PALETTES)
    palette = [str(c) if re.fullmatch(r"#[0-9A-Fa-f]{6}", str(c)) else "#00F5FF" for c in palette[:3]]

    scenes = data.get("scene_prompts")
    if not isinstance(scenes, list) or len(scenes) < 2:
        scenes = _fallback_blueprint(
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
        description += f"\n\nAI-generated Dance/EDM track & visuals for {config.youtube_channel_handle}."
    description = description[:4500]

    lyrics = str(data.get("lyrics") or "").strip()
    if not lyrics:
        lyrics = _fallback_blueprint(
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
    bpm = random.randint(config.bpm_min, config.bpm_max)
    subgenre_pool = [s for s in SUBGENRES if s not in recent_subgenres[-3:]] or SUBGENRES
    subgenre = random.choice(subgenre_pool)
    key_signature = random.choice(KEYS)

    if not config.gemini_api_key:
        logger.warning("GEMINI_API_KEY not set — using built-in Dance/EDM blueprint generator.")
        return _fallback_blueprint(
            bpm=bpm,
            subgenre=subgenre,
            key_signature=key_signature,
            num_scenes=config.num_video_scenes,
            recent_titles=recent_titles,
            channel_handle=config.youtube_channel_handle,
        )

    prompt = _build_prompt(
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
            bp = _normalize_blueprint(data, bpm=bpm, subgenre=subgenre, key_signature=key_signature, config=config)
            logger.info("Blueprint created: '%s' | %s | %d BPM | %s", bp.title, bp.subgenre, bp.bpm, bp.key_signature)
            return bp
        except Exception as exc:
            logger.warning("Gemini model %s failed: %s", model_name, exc)

    logger.warning("All Gemini models failed — falling back to built-in blueprint.")
    return _fallback_blueprint(
        bpm=bpm,
        subgenre=subgenre,
        key_signature=key_signature,
        num_scenes=config.num_video_scenes,
        recent_titles=recent_titles,
        channel_handle=config.youtube_channel_handle,
    )
