"""Main entrypoint for the autonomous @DjDeeDance AI music label pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .lyrics_planner import plan_track
from .music_generator import generate_music
from .state import HistoryStore
from .video_renderer import render_music_video, render_thumbnail
from .youtube_uploader import build_youtube_title, upload_video

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("dj_dee_label")


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return slug[:40] or "track"


def _write_step_summary(summary_md: str) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(summary_md + "\n")
    except Exception as exc:
        logger.warning("Could not write GITHUB_STEP_SUMMARY: %s", exc)


def run_pipeline(
    config: Config,
    *,
    skip_upload: bool = False,
) -> dict:
    history = HistoryStore(config.history_file)
    warnings: list[str] = []

    # 1. Plan lyrics, musical metadata, and visual storyboard (Gemini Free Tier)
    blueprint = plan_track(
        config,
        recent_titles=history.recent_titles(),
        recent_subgenres=history.recent_subgenres(),
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = config.output_dir / f"{stamp}_{_slugify(blueprint.title)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "blueprint.json").write_text(
        json.dumps(blueprint.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 2. Generate Dance/EDM music (130-150 BPM): Custom -> ACE-Step 1.5 -> DiffRhythm -> Procedural
    audio_result, music_warnings = generate_music(blueprint, config, run_dir)
    warnings.extend(music_warnings)

    # 3. Generate matching visual scenes: Cloudflare FLUX.1 [schnell] -> Procedural neon fallback
    scene_paths, visual_provider, vis_warnings = generate_scenes_safe(blueprint, config, run_dir)
    warnings.extend(vis_warnings)

    # 4. Render beat-reactive music video + thumbnail
    thumbnail_path = render_thumbnail(blueprint, scene_paths, config, run_dir / "thumbnail.jpg")
    video_path = render_music_video(blueprint, audio_result, scene_paths, config, run_dir / "music_video.mp4")

    # 5. Upload to YouTube (if not dry-run / skip-upload)
    yt_title = build_youtube_title(blueprint)
    video_id: str | None = None
    video_url: str | None = None

    effective_skip = skip_upload or config.dry_run
    if effective_skip:
        logger.info("Skipping YouTube upload (dry_run=%s, skip_upload=%s).", config.dry_run, skip_upload)
    else:
        video_id, video_url, yt_warnings = upload_video(blueprint, video_path, thumbnail_path, config)
        warnings.extend(yt_warnings)

    # 6. Persist history to prevent duplicate tracks on subsequent 4x/day runs
    if not effective_skip or os.getenv("RECORD_DRY_RUN", "false").lower() == "true":
        history.record(
            title=blueprint.title,
            subgenre=blueprint.subgenre,
            bpm=blueprint.bpm,
            key_signature=blueprint.key_signature,
            mood=blueprint.mood,
            audio_provider=audio_result.provider,
            visual_provider=visual_provider,
            youtube_video_id=video_id,
        )

    report = {
        "title": yt_title,
        "subgenre": blueprint.subgenre,
        "bpm": blueprint.bpm,
        "key_signature": blueprint.key_signature,
        "planner_source": blueprint.source,
        "audio_provider": audio_result.provider,
        "visual_provider": visual_provider,
        "duration_seconds": round(audio_result.duration_seconds, 2),
        "video_path": str(video_path),
        "thumbnail_path": str(thumbnail_path),
        "youtube_video_id": video_id,
        "youtube_url": video_url,
        "made_for_kids": False,
        "contains_synthetic_media": True,
        "warnings": warnings,
    }
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        f"## 🎵 @DjDeeDance Release: {yt_title}",
        "",
        f"- **Style:** {blueprint.subgenre} | **{blueprint.bpm} BPM** | {blueprint.key_signature}",
        f"- **Duration:** {audio_result.duration_seconds:.1f}s",
        f"- **Providers:** planner=`{blueprint.source}` | audio=`{audio_result.provider}` | visuals=`{visual_provider}`",
        f"- **YouTube flags:** `selfDeclaredMadeForKids=false`, `containsSyntheticMedia=true`, end screen skipped",
        f"- **Video URL:** {video_url or '(skipped / dry-run)'}",
    ]
    if warnings:
        md_lines.append("\n### Warnings")
        for w in warnings:
            md_lines.append(f"- {w}")
    _write_step_summary("\n".join(md_lines))

    logger.info("Pipeline finished:\n%s", json.dumps(report, indent=2, ensure_ascii=False))
    return report


def generate_scenes_safe(blueprint, config: Config, run_dir: Path):
    from .visual_generator import generate_scenes

    return generate_scenes(blueprint, config, run_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous AI Dance/EDM label pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Generate track and video locally without uploading to YouTube")
    parser.add_argument("--skip-upload", action="store_true", help="Alias for --dry-run")
    parser.add_argument("--duration", type=int, default=None, help="Override target track duration in seconds")
    parser.add_argument("--providers", type=str, default=None, help="Comma-separated music providers (e.g. procedural)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory")
    args = parser.parse_args()

    if args.duration is not None:
        os.environ["TARGET_DURATION_SECONDS"] = str(args.duration)
    if args.providers is not None:
        os.environ["MUSIC_PROVIDERS"] = args.providers
    if args.output_dir is not None:
        os.environ["OUTPUT_DIR"] = str(args.output_dir)

    config = Config()
    run_pipeline(config, skip_upload=args.dry_run or args.skip_upload)


if __name__ == "__main__":
    main()
