"""Visual scene generator: Cloudflare Workers AI FLUX.1 [schnell] (free 10k neurons/day) + procedural neon EDM art fallback."""

from __future__ import annotations

import base64
import logging
import math
import random
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

from .config import Config
from .models import TrackBlueprint
from .prompts import VisualPrompts, load_prompts

logger = logging.getLogger(__name__)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 245, 255)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _format_flux_prompt(prompt: str, visual_prompts: VisualPrompts) -> str:
    full_prompt = f"{prompt}, {visual_prompts.scene_style_suffix}"
    return full_prompt[: visual_prompts.max_prompt_length]


def _build_cloudflare_payload(full_prompt: str, steps: int = 4) -> dict[str, object]:
    # Official @cf/black-forest-labs/flux-1-schnell schema sets additionalProperties: false
    # and accepts ONLY 'prompt' (1..2048 chars) and 'steps' (1..8). Sending 'seed' returns HTTP 400.
    return {
        "prompt": full_prompt[:2048],
        "steps": max(1, min(8, int(steps))),
    }


def _generate_cloudflare_flux(
    prompt: str,
    config: Config,
    out_path: Path,
    seed: int = 0,
    visual_prompts: VisualPrompts | None = None,
) -> Path:
    del seed  # kept for call compatibility; flux-1-schnell rejects 'seed'
    vp = visual_prompts or load_prompts(config.prompts_file).visual
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{config.cloudflare_account_id}/ai/run/{config.cloudflare_image_model}"
    )
    headers = {
        "Authorization": f"Bearer {config.cloudflare_api_token}",
        "Content-Type": "application/json",
    }
    full_prompt = _format_flux_prompt(prompt, vp)
    payload = _build_cloudflare_payload(full_prompt, steps=4)
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    if not resp.ok:
        raise RuntimeError(
            f"Cloudflare HTTP {resp.status_code} for {config.cloudflare_image_model}: {resp.text[:400]}"
        )
    data = resp.json()
    b64_img = (data.get("result") or {}).get("image") or data.get("image")
    if not b64_img:
        raise RuntimeError(f"Cloudflare response missing image field: {list(data.keys())}")
    raw = base64.b64decode(b64_img)
    out_path.write_bytes(raw)
    # Resize cleanly to target video resolution (cover crop preserving aspect ratio)
    with Image.open(out_path) as img:
        img = img.convert("RGB")
        tw, th = config.video_width, config.video_height
        scale = max(tw / img.width, th / img.height)
        nw, nh = int(round(img.width * scale)), int(round(img.height * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - tw) // 2
        top = (nh - th) // 2
        cropped = resized.crop((left, top, left + tw, top + th))
        cropped.save(out_path, format="JPEG", quality=92)
    return out_path


def _generate_procedural_scene(
    blueprint: TrackBlueprint,
    scene_idx: int,
    config: Config,
    out_path: Path,
) -> Path:
    """Create a rich, atmospheric cyberpunk/synthwave club scene with lasers & horizon grid."""
    w, h = config.video_width, config.video_height
    rng = random.Random(hash((blueprint.title, scene_idx)))
    c1 = _hex_to_rgb(blueprint.color_palette[0])
    c2 = _hex_to_rgb(blueprint.color_palette[1])
    c3 = _hex_to_rgb(blueprint.color_palette[2])

    # Smooth diagonal neon gradient background
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = xx / w, yy / h
    phase = scene_idx * 0.8
    wave = 0.5 + 0.5 * np.sin((nx * 2.2 + ny * 1.4 + phase) * math.pi)
    base = np.zeros((h, w, 3), dtype=np.float32)
    for ch in range(3):
        dark = 10.0 + 18.0 * ny
        glow_a = c3[ch] * (0.28 + 0.25 * wave) * np.clip(1.2 - ny, 0.2, 1.0)
        glow_b = c2[ch] * (0.38 * np.exp(-((ny - 0.58) ** 2) / 0.04))
        base[..., ch] = np.clip(dark + glow_a + glow_b, 0, 255)

    img = Image.fromarray(base.astype(np.uint8), mode="RGB")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Glowing synthwave sun / halo behind horizon
    cx = int(w * (0.32 + 0.36 * ((scene_idx * 0.37) % 1.0)))
    cy = int(h * 0.50)
    sun_r = int(min(w, h) * (0.20 + 0.05 * (scene_idx % 3)))
    for k in range(6, 0, -1):
        rr = int(sun_r * (1.0 + k * 0.22))
        alpha = int(28 / k)
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(*c2, alpha))
    draw.ellipse((cx - sun_r, cy - sun_r, cx + sun_r, cy + sun_r), fill=(*c1, 210))

    # Perspective neon club floor grid
    horizon = int(h * 0.58)
    draw.rectangle((0, horizon, w, h), fill=(8, 6, 20, 220))
    for i in range(-14, 15):
        x_bottom = int(w * 0.5 + i * (w * 0.095))
        draw.line((w // 2, horizon, x_bottom, h), fill=(*c1, 145), width=2)
    for j in range(1, 14):
        frac = (j / 14.0) ** 2.1
        y_line = int(horizon + frac * (h - horizon))
        draw.line((0, y_line, w, y_line), fill=(*c2, 130), width=2)

    # Diagonal festival laser beams from ceiling truss
    num_lasers = 8
    for i in range(num_lasers):
        ox = int(w * (i + 0.5) / num_lasers)
        tx = int(w * rng.uniform(0.05, 0.95))
        col = c1 if i % 2 == 0 else c3
        draw.line((ox, 0, tx, int(h * 0.85)), fill=(*col, 70), width=6)
        draw.line((ox, 0, tx, int(h * 0.85)), fill=(255, 255, 255, 110), width=2)

    # Bokeh light particles
    for _ in range(45):
        px = rng.randint(0, w)
        py = rng.randint(0, int(h * 0.85))
        pr = rng.randint(2, 12)
        col = rng.choice([c1, c2, c3, (255, 255, 255)])
        draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(*col, rng.randint(40, 140)))

    glow = overlay.filter(ImageFilter.GaussianBlur(radius=3))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    img = Image.alpha_composite(img, overlay).convert("RGB")
    img.save(out_path, format="JPEG", quality=92)
    return out_path


def generate_scenes(blueprint: TrackBlueprint, config: Config, out_dir: Path) -> tuple[list[Path], str, list[str]]:
    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    paths: list[Path] = []
    cf_ok = 0
    visual_prompts = load_prompts(config.prompts_file).visual if config.has_cloudflare else None

    for idx, prompt in enumerate(blueprint.scene_prompts):
        out_path = scenes_dir / f"scene_{idx:02d}.jpg"
        if config.has_cloudflare:
            try:
                seed = random.randint(1, 2_000_000_000)
                _generate_cloudflare_flux(prompt, config, out_path, seed=seed, visual_prompts=visual_prompts)
                paths.append(out_path)
                cf_ok += 1
                continue
            except Exception as exc:
                msg = f"Cloudflare FLUX scene {idx} failed: {exc}"
                logger.warning(msg)
                warnings.append(msg)

        _generate_procedural_scene(blueprint, idx, config, out_path)
        paths.append(out_path)

    if cf_ok == len(paths):
        provider = "cloudflare-flux"
    elif cf_ok > 0:
        provider = "hybrid-flux-procedural"
    else:
        provider = "procedural-neon"
        if not config.has_cloudflare:
            logger.info("Cloudflare credentials not set — using procedural neon EDM scenes.")

    logger.info("Generated %d visual scenes (provider=%s).", len(paths), provider)
    return paths, provider, warnings
