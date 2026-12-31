"""Loader and safe template renderer for external prompt configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PROMPTS_PATH = Path("config/prompts.yaml")


def render_template(template: str, **values: object) -> str:
    """Substitute only known {placeholder} keys without touching literal braces."""
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


@dataclass(frozen=True)
class PlannerPrompts:
    blueprint_template: str
    subgenres: list[str]
    keys: list[str]
    palettes: list[list[str]]


@dataclass(frozen=True)
class VisualPrompts:
    scene_style_suffix: str
    max_prompt_length: int


@dataclass(frozen=True)
class FallbackPrompts:
    titles: list[str]
    lyrics_template: str
    scene_prompts: list[str]
    music_prompt_template: str
    description_template: str
    tags_template: list[str]
    ai_disclosure_footer: str


@dataclass(frozen=True)
class PromptsConfig:
    planner: PlannerPrompts
    visual: VisualPrompts
    fallback: FallbackPrompts


def _require_section(data: dict[str, Any], name: str, path: Path) -> dict[str, Any]:
    section = data.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Prompts config '{path}' is missing required mapping section '{name}'.")
    return section


def _require_str(section: dict[str, Any], key: str, section_name: str, path: Path) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Prompts config '{path}' is missing non-empty string '{section_name}.{key}'.")
    return value


def _require_str_list(section: dict[str, Any], key: str, section_name: str, path: Path) -> list[str]:
    value = section.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Prompts config '{path}' is missing non-empty list '{section_name}.{key}'.")
    items = [str(item).strip() for item in value if str(item).strip()]
    if not items:
        raise ValueError(f"Prompts config '{path}' list '{section_name}.{key}' has no non-empty entries.")
    return items


def load_prompts(path: Path | str | None = None) -> PromptsConfig:
    target = Path(path) if path else DEFAULT_PROMPTS_PATH
    if not target.exists():
        raise FileNotFoundError(f"Prompts configuration file not found: {target}")

    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Prompts config '{target}' must contain a top-level YAML mapping.")

    planner_sec = _require_section(raw, "planner", target)
    visual_sec = _require_section(raw, "visual", target)
    fallback_sec = _require_section(raw, "fallback", target)

    raw_palettes = planner_sec.get("palettes")
    if not isinstance(raw_palettes, list) or not raw_palettes:
        raise ValueError(f"Prompts config '{target}' is missing non-empty list 'planner.palettes'.")
    palettes = [
        [str(color).strip() for color in palette]
        for palette in raw_palettes
        if isinstance(palette, list) and len(palette) >= 3
    ]
    if not palettes:
        raise ValueError(f"Prompts config '{target}' must define at least one 3-color palette in 'planner.palettes'.")

    max_len_raw = visual_sec.get("max_prompt_length", 2000)
    try:
        max_prompt_length = max(100, int(max_len_raw))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Prompts config '{target}' field 'visual.max_prompt_length' must be an integer.") from exc

    return PromptsConfig(
        planner=PlannerPrompts(
            blueprint_template=_require_str(planner_sec, "blueprint_template", "planner", target).rstrip("\n"),
            subgenres=_require_str_list(planner_sec, "subgenres", "planner", target),
            keys=_require_str_list(planner_sec, "keys", "planner", target),
            palettes=palettes,
        ),
        visual=VisualPrompts(
            scene_style_suffix=_require_str(visual_sec, "scene_style_suffix", "visual", target).strip(),
            max_prompt_length=max_prompt_length,
        ),
        fallback=FallbackPrompts(
            titles=_require_str_list(fallback_sec, "titles", "fallback", target),
            lyrics_template=_require_str(fallback_sec, "lyrics_template", "fallback", target).rstrip("\n") + "\n",
            scene_prompts=_require_str_list(fallback_sec, "scene_prompts", "fallback", target),
            music_prompt_template=_require_str(fallback_sec, "music_prompt_template", "fallback", target).strip(),
            description_template=_require_str(fallback_sec, "description_template", "fallback", target).strip(),
            tags_template=_require_str_list(fallback_sec, "tags_template", "fallback", target),
            ai_disclosure_footer=_require_str(fallback_sec, "ai_disclosure_footer", "fallback", target),
        ),
    )
