"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _parse_list(value: str | None, default: list[str]) -> list[str]:
    if value is None or value.strip() == "":
        return list(default)
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def _parse_raw_list(value: str | None, default: list[str]) -> list[str]:
    if value is None or value.strip() == "":
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Config:
    # Google Gemini API (Free Tier)
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip())
    gemini_fallback_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash").strip()
    )

    # Cloudflare Workers AI (Free 10,000 neurons/day)
    cloudflare_account_id: str = field(
        default_factory=lambda: os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    )
    cloudflare_api_token: str = field(
        default_factory=lambda: os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    )
    cloudflare_image_model: str = field(
        default_factory=lambda: os.getenv(
            "CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell"
        ).strip()
    )
    num_video_scenes: int = field(default_factory=lambda: max(2, _parse_int(os.getenv("NUM_VIDEO_SCENES"), 6)))

    # Music generation
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", "").strip())
    acestep_space: str = field(
        default_factory=lambda: os.getenv("ACESTEP_SPACE", "ACE-Music/Ace-Step-v1.5").strip()
    )
    acestep_fallback_spaces: list[str] = field(
        default_factory=lambda: _parse_raw_list(
            os.getenv("ACESTEP_FALLBACK_SPACES"),
            ["multimodalart/Ace-Step-v1.5"],
        )
    )
    acestep_v1_space: str = field(
        default_factory=lambda: os.getenv("ACESTEP_V1_SPACE", "ACE-Music/ACE-Step").strip()
    )
    diffrhythm_space: str = field(
        default_factory=lambda: os.getenv("DIFFRHYTHM_SPACE", "ASLP-lab/DiffRhythm").strip()
    )
    custom_music_api_url: str = field(default_factory=lambda: os.getenv("CUSTOM_MUSIC_API_URL", "").strip())
    custom_music_api_token: str = field(
        default_factory=lambda: os.getenv("CUSTOM_MUSIC_API_TOKEN", "").strip()
    )
    music_providers: list[str] = field(
        default_factory=lambda: _parse_list(
            os.getenv("MUSIC_PROVIDERS"),
            ["custom", "acestep", "diffrhythm", "procedural"],
        )
    )
    target_duration_seconds: int = field(
        default_factory=lambda: max(30, min(240, _parse_int(os.getenv("TARGET_DURATION_SECONDS"), 120)))
    )
    bpm_min: int = field(default_factory=lambda: max(120, _parse_int(os.getenv("BPM_MIN"), 130)))
    bpm_max: int = field(default_factory=lambda: min(165, _parse_int(os.getenv("BPM_MAX"), 150)))

    # YouTube Data API v3
    youtube_client_id: str = field(default_factory=lambda: os.getenv("YOUTUBE_CLIENT_ID", "").strip())
    youtube_client_secret: str = field(default_factory=lambda: os.getenv("YOUTUBE_CLIENT_SECRET", "").strip())
    youtube_refresh_token: str = field(default_factory=lambda: os.getenv("YOUTUBE_REFRESH_TOKEN", "").strip())
    youtube_privacy_status: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_PRIVACY_STATUS", "public").strip() or "public"
    )
    youtube_channel_handle: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_CHANNEL_HANDLE", "@DjDeeDance").strip()
    )
    youtube_category_id: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_CATEGORY_ID", "10").strip() or "10"
    )
    youtube_default_language: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_DEFAULT_LANGUAGE", "en").strip() or "en"
    )

    # Video rendering
    video_width: int = field(default_factory=lambda: _parse_int(os.getenv("VIDEO_WIDTH"), 1280))
    video_height: int = field(default_factory=lambda: _parse_int(os.getenv("VIDEO_HEIGHT"), 720))
    video_fps: int = field(default_factory=lambda: _parse_int(os.getenv("VIDEO_FPS"), 24))

    # Runtime & paths
    dry_run: bool = field(default_factory=lambda: _parse_bool(os.getenv("DRY_RUN"), False))
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("OUTPUT_DIR", "output")))
    history_file: Path = field(default_factory=lambda: Path(os.getenv("HISTORY_FILE", "state/history.json")))
    prompts_file: Path = field(default_factory=lambda: Path(os.getenv("PROMPTS_FILE", "config/prompts.yaml")))

    @property
    def has_cloudflare(self) -> bool:
        return bool(self.cloudflare_account_id and self.cloudflare_api_token)

    @property
    def has_youtube_oauth(self) -> bool:
        return bool(self.youtube_client_id and self.youtube_client_secret and self.youtube_refresh_token)
