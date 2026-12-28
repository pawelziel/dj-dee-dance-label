"""Persistent history store to avoid repeating song titles and themes."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class HistoryStore:
    def __init__(self, path: Path, max_entries: int = 200) -> None:
        self.path = path
        self.max_entries = max_entries
        self.entries: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception as exc:
            logger.warning("Failed to read history file %s: %s", self.path, exc)
        return []

    def recent_titles(self, limit: int = 40) -> list[str]:
        return [str(item.get("title", "")) for item in self.entries[-limit:] if item.get("title")]

    def recent_subgenres(self, limit: int = 6) -> list[str]:
        return [str(item.get("subgenre", "")) for item in self.entries[-limit:] if item.get("subgenre")]

    def record(
        self,
        *,
        title: str,
        subgenre: str,
        bpm: int,
        key_signature: str,
        mood: str,
        audio_provider: str,
        visual_provider: str,
        youtube_video_id: str | None = None,
    ) -> None:
        self.entries.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "title": title,
                "subgenre": subgenre,
                "bpm": bpm,
                "key_signature": key_signature,
                "mood": mood,
                "audio_provider": audio_provider,
                "visual_provider": visual_provider,
                "youtube_video_id": youtube_video_id,
            }
        )
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries :]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.entries, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
