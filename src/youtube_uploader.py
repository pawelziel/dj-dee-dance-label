"""YouTube Data API v3 uploader with AI synthetic media disclosure and non-kids flag."""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Any

from .config import Config
from .models import TrackBlueprint

logger = logging.getLogger(__name__)

YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}


def build_youtube_title(blueprint: TrackBlueprint) -> str:
    # Keep title clean, catchy, and strictly under YouTube's 100-character limit
    candidate = f"{blueprint.title} | {blueprint.subgenre} ({blueprint.bpm} BPM)"
    if len(candidate) <= 100:
        return candidate
    return blueprint.title[:100].strip()


def _build_service(config: Config) -> Any:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        token=None,
        refresh_token=config.youtube_refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=config.youtube_client_id,
        client_secret=config.youtube_client_secret,
        scopes=[YOUTUBE_UPLOAD_SCOPE],
    )
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_video(
    blueprint: TrackBlueprint,
    video_path: Path,
    thumbnail_path: Path | None,
    config: Config,
) -> tuple[str, str, list[str]]:
    """Upload MP4 to YouTube with required flags.

    Returns (video_id, video_url, warnings).
    """
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    if not config.has_youtube_oauth:
        raise RuntimeError(
            "Missing YouTube OAuth secrets (YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, YOUTUBE_REFRESH_TOKEN)."
        )

    warnings: list[str] = []
    youtube = _build_service(config)
    title = build_youtube_title(blueprint)

    body = {
        "snippet": {
            "title": title,
            "description": blueprint.description,
            "tags": blueprint.tags,
            "categoryId": config.youtube_category_id,  # 10 = Music
            "defaultLanguage": config.youtube_default_language,
        },
        "status": {
            "privacyStatus": config.youtube_privacy_status,
            "selfDeclaredMadeForKids": False,    # NOT made for kids
            "containsSyntheticMedia": True,      # Altered / AI-generated content disclosure
        },
    }

    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    logger.info(
        "Uploading '%s' to YouTube (%s, madeForKids=False, containsSyntheticMedia=True)...",
        title,
        config.youtube_privacy_status,
    )

    response = None
    retry = 0
    max_retries = 5
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                logger.info("Upload progress: %d%%", int(status.progress() * 100))
        except HttpError as err:
            if err.resp.status in RETRIABLE_STATUS_CODES and retry < max_retries:
                retry += 1
                sleep_s = (2 ** retry) + random.uniform(0.0, 1.5)
                logger.warning("Retriable YouTube HTTP %s — retrying in %.1fs...", err.resp.status, sleep_s)
                time.sleep(sleep_s)
                continue
            raise

    video_id = str(response["id"])
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    logger.info("Upload complete! %s", video_url)

    # Best-effort custom thumbnail upload
    if thumbnail_path and thumbnail_path.exists():
        try:
            thumb_media = MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg", resumable=False)
            youtube.thumbnails().set(videoId=video_id, media_body=thumb_media).execute()
            logger.info("Custom thumbnail set for %s", video_id)
        except Exception as exc:
            msg = f"Custom thumbnail upload skipped/failed: {exc}"
            logger.warning(msg)
            warnings.append(msg)

    return video_id, video_url, warnings
