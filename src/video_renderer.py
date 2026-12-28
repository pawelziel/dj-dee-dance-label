"""Beat-reactive music video & thumbnail renderer streaming RGB frames into FFmpeg."""

from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .audio_analysis import AudioFeatures, analyze_audio, build_lyric_timeline
from .config import Config
from .models import AudioResult, LyricLine, TrackBlueprint

logger = logging.getLogger(__name__)

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
]

_FONT_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES if bold else _FONT_REG_CANDIDATES
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 245, 255)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _wrap_text(text: str, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        cand = f"{cur} {word}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _crop_zoom(scene: np.ndarray, zoom: float, pan_x: float, pan_y: float, tw: int, th: int) -> np.ndarray:
    sh, sw = scene.shape[:2]
    cw = max(16, int(sw / zoom))
    ch = max(16, int(sh / zoom))
    max_x = max(0, sw - cw)
    max_y = max(0, sh - ch)
    x0 = int(max_x * max(0.0, min(1.0, 0.5 + pan_x)))
    y0 = int(max_y * max(0.0, min(1.0, 0.5 + pan_y)))
    cropped = scene[y0 : y0 + ch, x0 : x0 + cw]
    # Fast bilinear resize via Pillow
    return np.asarray(
        Image.fromarray(cropped).resize((tw, th), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _build_vignette_mask(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Soft radial vignette + slightly darker lower band for lyrics/spectrum contrast
    dx = (xx / w - 0.5) * 2.0
    dy = (yy / h - 0.5) * 2.0
    dist = np.sqrt(dx * dx + dy * dy)
    vig = np.clip(1.0 - 0.35 * np.maximum(0.0, dist - 0.45), 0.45, 1.0)
    bottom_shade = np.clip(1.0 - 0.45 * np.maximum(0.0, (yy / h - 0.62) / 0.38), 0.50, 1.0)
    return (vig * bottom_shade)[..., None].astype(np.float32)


def _active_lyric(timeline: list[LyricLine], t: float) -> tuple[str, float]:
    for cue in timeline:
        if cue.start <= t <= cue.end:
            dur = max(0.4, cue.end - cue.start)
            fade_in = min(0.35, dur * 0.25)
            fade_out = min(0.35, dur * 0.25)
            if t < cue.start + fade_in:
                alpha = (t - cue.start) / fade_in
            elif t > cue.end - fade_out:
                alpha = (cue.end - t) / fade_out
            else:
                alpha = 1.0
            return cue.text, max(0.0, min(1.0, alpha))
    return "", 0.0


def render_thumbnail(
    blueprint: TrackBlueprint,
    scene_paths: list[Path],
    config: Config,
    out_path: Path,
) -> Path:
    w, h = 1280, 720
    # Pick a peak/mid scene for strongest thumbnail impact
    bg_path = scene_paths[min(len(scene_paths) - 1, len(scene_paths) // 2)]
    bg = Image.open(bg_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)

    c1 = _hex_to_rgb(blueprint.color_palette[0])
    c2 = _hex_to_rgb(blueprint.color_palette[1])

    # Darken center-left slightly for razor-sharp typography
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rectangle((0, 0, w, h), fill=(8, 6, 20, 105))
    od.rectangle((0, h - 18, w, h), fill=(*c1, 235))
    od.rectangle((0, 0, w, 10), fill=(*c2, 235))

    title_font = _load_font(86, bold=True)
    badge_font = _load_font(34, bold=True)
    sub_font = _load_font(30, bold=False)

    # Top-left handle pill (vertically centered using bbox top offset)
    pill_text = f"{config.youtube_channel_handle}  •  {blueprint.bpm} BPM"
    pb = od.textbbox((0, 0), pill_text, font=badge_font)
    ptw, pth = pb[2] - pb[0], pb[3] - pb[1]
    pad_x, pad_y = 24, 14
    od.rounded_rectangle((56, 52, 56 + ptw + pad_x * 2, 52 + pth + pad_y * 2), radius=20, fill=(6, 6, 18, 200), outline=(*c1, 245), width=3)
    od.text((56 + pad_x - pb[0], 52 + pad_y - pb[1]), pill_text, font=badge_font, fill=(255, 255, 255, 255))

    # Centered bold title with neon glow
    wrapped = _wrap_text(blueprint.title.upper(), od, title_font, w - 140)[:2]
    total_h = len(wrapped) * 102
    y_start = (h - total_h) // 2 + 10

    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    for i, line in enumerate(wrapped):
        lb = od.textbbox((0, 0), line, font=title_font)
        lx = (w - (lb[2] - lb[0])) // 2
        ly = y_start + i * 102
        gd.text((lx, ly), line, font=title_font, fill=(*c1, 230))
        od.text((lx + 4, ly + 5), line, font=title_font, fill=(0, 0, 0, 235))
        od.text((lx, ly), line, font=title_font, fill=(255, 255, 255, 255))

    # High-contrast subgenre subtitle pill
    sub = f"{blueprint.subgenre.upper()}  •  {blueprint.key_signature.upper()}"
    sb = od.textbbox((0, 0), sub, font=sub_font)
    stw, sth = sb[2] - sb[0], sb[3] - sb[1]
    sx = (w - stw) // 2
    sy = y_start + total_h + 26
    od.rounded_rectangle((sx - 22, sy - 10, sx + stw + 22, sy + sth + 14), radius=14, fill=(6, 6, 18, 200), outline=(*c2, 220), width=2)
    od.text((sx - sb[0], sy - sb[1]), sub, font=sub_font, fill=(255, 255, 255, 255))

    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=14))
    composed = Image.alpha_composite(bg.convert("RGBA"), glow_layer)
    composed = Image.alpha_composite(composed, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out_path, format="JPEG", quality=92)
    return out_path


def render_music_video(
    blueprint: TrackBlueprint,
    audio_result: AudioResult,
    scene_paths: list[Path],
    config: Config,
    out_path: Path,
) -> Path:
    w, h = config.video_width, config.video_height
    fps = config.video_fps
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Analyzing audio for beat-reactive visuals: %s", audio_result.audio_path)
    features: AudioFeatures = analyze_audio(audio_result.audio_path, fps=fps, num_bars=40)
    duration = features.duration_seconds
    num_frames = features.num_frames

    timeline = build_lyric_timeline(blueprint.lyrics, duration, lrc_text=audio_result.lrc_text)
    logger.info("Rendering %d frames (%.1fs @ %dfps, %dx%d)...", num_frames, duration, fps, w, h)

    # Pre-upscale scenes slightly (1.18x) for smooth zoom/pan without losing sharpness
    up_w, up_h = int(w * 1.18), int(h * 1.18)
    scenes: list[np.ndarray] = []
    for sp in scene_paths:
        with Image.open(sp) as im:
            im = im.convert("RGB").resize((up_w, up_h), Image.Resampling.LANCZOS)
            scenes.append(np.asarray(im, dtype=np.uint8))

    c1 = _hex_to_rgb(blueprint.color_palette[0])
    c2 = _hex_to_rgb(blueprint.color_palette[1])
    c3 = _hex_to_rgb(blueprint.color_palette[2])
    vignette = _build_vignette_mask(w, h)

    title_font = _load_font(int(h * 0.072), bold=True)
    meta_font = _load_font(int(h * 0.030), bold=True)
    lyric_font = _load_font(int(h * 0.044), bold=True)
    hud_font = _load_font(int(h * 0.024), bold=True)

    num_scenes = len(scenes)
    scene_dur = duration / float(num_scenes)
    crossfade = min(1.8, scene_dur * 0.22)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        audio_result.audio_path,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        # Precompute bar geometry
        num_bars = features.spectrum_bars.shape[1]
        bar_area_w = int(w * 0.78)
        bar_x0 = (w - bar_area_w) // 2
        gap = max(2, int(w * 0.004))
        bar_w = max(4, (bar_area_w - gap * (num_bars - 1)) // num_bars)
        bar_base_y = int(h * 0.925)
        max_bar_h = int(h * 0.14)

        for frame_idx in range(num_frames):
            t = frame_idx / float(fps)
            bass = float(features.bass_energy[frame_idx])
            rms = float(features.rms_energy[frame_idx])
            bars = features.spectrum_bars[frame_idx]

            # Active scene + crossfade blending
            s_float = t / max(0.01, scene_dur)
            s_idx = min(num_scenes - 1, int(s_float))
            local_t = t - s_idx * scene_dur
            local_frac = local_t / max(0.01, scene_dur)

            # Beat-reactive zoom + gentle cinematic drift
            base_zoom = 1.04 + 0.08 * local_frac
            zoom = base_zoom + 0.045 * bass
            pan_dir = 1.0 if s_idx % 2 == 0 else -1.0
            pan_x = pan_dir * (local_frac - 0.5) * 0.35
            pan_y = math.sin(t * 0.25 + s_idx) * 0.18

            frame_np = _crop_zoom(scenes[s_idx], zoom, pan_x, pan_y, w, h).astype(np.float32)

            if s_idx < num_scenes - 1 and local_t > (scene_dur - crossfade):
                alpha_cf = (local_t - (scene_dur - crossfade)) / max(0.01, crossfade)
                alpha_cf = max(0.0, min(1.0, alpha_cf))
                next_np = _crop_zoom(scenes[s_idx + 1], 1.04 + 0.045 * bass, -pan_x * 0.5, 0.0, w, h).astype(np.float32)
                frame_np = frame_np * (1.0 - alpha_cf) + next_np * alpha_cf

            # Apply vignette + subtle kick-reactive brightness pulse
            gain = 1.0 + 0.14 * (bass ** 1.4) + 0.05 * rms
            frame_np = frame_np * vignette * gain

            # Clean fade from black (0.6s) and fade to black (3.5s)
            if t < 0.6:
                frame_np *= (t / 0.6)
            elif t > duration - 3.5:
                fade_mul = max(0.08, (duration - t) / 3.5)
                frame_np *= fade_mul

            img = Image.fromarray(np.clip(frame_np, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Subtle top progress bar
            prog_w = int(w * min(1.0, t / max(0.1, duration)))
            draw.rectangle((0, 0, w, 4), fill=(255, 255, 255, 35))
            draw.rectangle((0, 0, prog_w, 4), fill=(*c1, 220))

            # Minimal top-left HUD badge (after intro title fades out)
            if t > 5.0 and t < duration - 3.5:
                hud_text = f"{config.youtube_channel_handle}  •  {blueprint.title}  •  {blueprint.bpm} BPM"
                draw.text((28, 22), hud_text, font=hud_font, fill=(0, 0, 0, 150))
                draw.text((26, 20), hud_text, font=hud_font, fill=(255, 255, 255, 205))

            # Subtle thin border glow pulsing on strong bass hits
            if bass > 0.65:
                glow_alpha = int(min(130, (bass - 0.65) * 320))
                draw.rectangle((0, 0, w - 1, h - 1), outline=(*c2, glow_alpha), width=6)

            # Neon mirrored audio spectrum bars
            for b_idx in range(num_bars):
                val = float(bars[b_idx])
                bh = max(4, int(val * max_bar_h))
                bx = bar_x0 + b_idx * (bar_w + gap)
                col = _lerp_color(c1, c2, b_idx / max(1, num_bars - 1))
                draw.rounded_rectangle(
                    (bx, bar_base_y - bh, bx + bar_w, bar_base_y),
                    radius=3,
                    fill=(*col, 210),
                )
                # Subtle floor reflection
                rh = max(2, int(bh * 0.28))
                draw.rectangle(
                    (bx, bar_base_y + 2, bx + bar_w, bar_base_y + 2 + rh),
                    fill=(*col, 65),
                )

            # Synced Lyrics Overlay (middle-lower third above spectrum)
            if t >= 4.2 and t <= duration - 3.6:
                ltext, lalpha = _active_lyric(timeline, t)
                if ltext and lalpha > 0.02:
                    wrapped = _wrap_text(ltext, draw, lyric_font, int(w * 0.84))[:2]
                    line_step = int(h * 0.056)
                    base_y = int(bar_base_y - max_bar_h - 36 - len(wrapped) * line_step)
                    a_int = int(255 * lalpha)
                    max_lw = 0
                    line_boxes = []
                    for line in wrapped:
                        lb = draw.textbbox((0, 0), line, font=lyric_font)
                        lw = lb[2] - lb[0]
                        max_lw = max(max_lw, lw)
                        line_boxes.append((line, lb, lw))
                    pill_x0 = (w - max_lw) // 2 - 22
                    pill_x1 = (w + max_lw) // 2 + 22
                    pill_y0 = base_y - 10
                    pill_y1 = base_y + len(wrapped) * line_step + 8
                    draw.rounded_rectangle(
                        (pill_x0, pill_y0, pill_x1, pill_y1),
                        radius=14,
                        fill=(5, 5, 16, int(155 * lalpha)),
                    )
                    for li, (line, lb, lw) in enumerate(line_boxes):
                        lx = (w - lw) // 2
                        ly = base_y + li * line_step
                        draw.text((lx + 2, ly + 3), line, font=lyric_font, fill=(0, 0, 0, int(a_int * 0.9)))
                        draw.text((lx, ly), line, font=lyric_font, fill=(255, 255, 255, a_int))

            # Intro Title Card (0.3s .. 5.2s)
            if 0.3 <= t <= 5.2:
                if t < 1.0:
                    a = (t - 0.3) / 0.7
                elif t > 4.2:
                    a = (5.2 - t) / 1.0
                else:
                    a = 1.0
                a_int = int(255 * max(0.0, min(1.0, a)))
                t_lines = _wrap_text(blueprint.title.upper(), draw, title_font, int(w * 0.82))[:2]
                t_step = int(h * 0.088)
                cy = int(h * 0.38 - (len(t_lines) * t_step) / 2)
                for li, line in enumerate(t_lines):
                    tb = draw.textbbox((0, 0), line, font=title_font)
                    lx = (w - (tb[2] - tb[0])) // 2
                    ly = cy + li * t_step
                    draw.text((lx + 3, ly + 4), line, font=title_font, fill=(0, 0, 0, int(a_int * 0.9)))
                    draw.text((lx, ly), line, font=title_font, fill=(255, 255, 255, a_int))
                meta = f"{config.youtube_channel_handle}  •  {blueprint.subgenre.upper()}  •  {blueprint.bpm} BPM  •  {blueprint.key_signature.upper()}"
                mb = draw.textbbox((0, 0), meta, font=meta_font)
                mw, mh = mb[2] - mb[0], mb[3] - mb[1]
                mx = (w - mw) // 2
                my = cy + len(t_lines) * t_step + 18
                draw.rounded_rectangle(
                    (mx - 20, my - 8, mx + mw + 20, my + mh + 10),
                    radius=12,
                    fill=(6, 6, 18, int(190 * a)),
                    outline=(*c1, int(210 * a)),
                    width=2,
                )
                draw.text((mx - mb[0], my - mb[1]), meta, font=meta_font, fill=(255, 255, 255, a_int))

            # Clean fade-out outro tag (last 3.5s)
            if t >= duration - 3.5:
                a_out = min(1.0, (t - (duration - 3.5)) / 0.8)
                a_int = int(255 * a_out)
                tag1 = config.youtube_channel_handle
                tb1 = draw.textbbox((0, 0), tag1, font=title_font)
                draw.text(((w - (tb1[2] - tb1[0])) // 2, int(h * 0.40)), tag1, font=title_font, fill=(255, 255, 255, a_int))
                tag2 = f"{blueprint.title}  •  AI Dance/EDM Label"
                tb2 = draw.textbbox((0, 0), tag2, font=meta_font)
                draw.text(((w - (tb2[2] - tb2[0])) // 2, int(h * 0.51)), tag2, font=meta_font, fill=(*c3, a_int))

            out_rgb = Image.alpha_composite(img, overlay).convert("RGB")
            proc.stdin.write(out_rgb.tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_out[-600:]}")
    except Exception:
        proc.kill()
        proc.wait()
        raise

    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info("Rendered music video: %s (%.2f MB)", out_path, size_mb)
    return out_path
