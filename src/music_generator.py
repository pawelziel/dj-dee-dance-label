"""Hybrid Dance/EDM music generator: custom HTTP API -> ACE-Step 1.5 HF -> DiffRhythm HF -> procedural EDM synth."""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from .audio_analysis import format_lyrics_as_lrc, probe_duration
from .config import Config
from .models import AudioResult, TrackBlueprint

logger = logging.getLogger(__name__)


def _extract_filepath(item: Any) -> str | None:
    if isinstance(item, str) and item:
        return item
    if isinstance(item, dict):
        path = item.get("path") or item.get("name")
        if isinstance(path, str) and path:
            return path
    return None


def _copy_or_download(source_path: str, dest_dir: Path, stem: str = "track") -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if source_path.startswith(("http://", "https://")):
        ext = Path(source_path.split("?")[0]).suffix or ".mp3"
        out = dest_dir / f"{stem}{ext}"
        with requests.get(source_path, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with out.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        return out
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"Generated audio file not found: {src}")
    out = dest_dir / f"{stem}{src.suffix or '.mp3'}"
    shutil.copy2(src, out)
    return out


def _generate_via_custom_api(blueprint: TrackBlueprint, config: Config, out_dir: Path) -> AudioResult:
    if not config.custom_music_api_url:
        raise RuntimeError("CUSTOM_MUSIC_API_URL is not configured")

    headers = {"Content-Type": "application/json"}
    if config.custom_music_api_token:
        headers["Authorization"] = f"Bearer {config.custom_music_api_token}"

    payload = {
        "prompt": blueprint.music_prompt,
        "lyrics": blueprint.lyrics,
        "bpm": blueprint.bpm,
        "key_signature": blueprint.key_signature,
        "duration": config.target_duration_seconds,
        "language": blueprint.language,
    }
    logger.info("Requesting music from custom API: %s", config.custom_music_api_url)
    resp = requests.post(config.custom_music_api_url, json=payload, headers=headers, timeout=300)
    resp.raise_for_status()

    out_dir.mkdir(parents=True, exist_ok=True)
    content_type = resp.headers.get("Content-Type", "")
    lrc_text = ""
    if "application/json" in content_type:
        data = resp.json()
        audio_url = data.get("audio_url") or data.get("url")
        if not audio_url:
            raise RuntimeError(f"Custom API JSON missing audio_url: {list(data.keys())}")
        lrc_text = str(data.get("lrc") or "")
        out_path = _copy_or_download(audio_url, out_dir, "track_custom")
    else:
        ext = ".wav" if "wav" in content_type else ".mp3"
        out_path = out_dir / f"track_custom{ext}"
        out_path.write_bytes(resp.content)

    dur = probe_duration(out_path)
    if dur < 15.0:
        raise RuntimeError(f"Custom API audio too short ({dur:.1f}s)")
    return AudioResult(audio_path=str(out_path), duration_seconds=dur, provider="custom", lrc_text=lrc_text)


def _build_acestep_v15_args(
    params: list[dict[str, Any]],
    blueprint: TrackBlueprint,
    target_duration_seconds: int,
    selected_model: str | None = None,
) -> list[Any]:
    args: list[Any] = [p.get("parameter_default") for p in params]
    vocal_lang = (
        blueprint.language
        if blueprint.language in {"en", "zh", "ja", "ko", "es", "fr", "de", "pt", "ru"}
        else "en"
    )
    overrides_by_label = {
        "prompt": blueprint.music_prompt,
        "lyrics": blueprint.lyrics,
        "bpm (optional)": int(blueprint.bpm),
        "key signature (optional)": blueprint.key_signature,
        "time signature (optional)": "4",
        "vocal language": vocal_lang,
        "audio duration (seconds)": float(target_duration_seconds),
        "batch size": 1,
        "audio format": "mp3",
        "random seed": True,
        "get lrc": True,
        "get scores": False,
    }
    for i, p in enumerate(params):
        label = str(p.get("label") or "").strip().lower()
        pname = str(p.get("parameter_name") or "").strip().lower()
        if pname == "selected_model" and selected_model:
            args[i] = selected_model
        elif pname == "generation_mode":
            args[i] = "custom"
        elif pname == "param_4" and args[i] is None:
            args[i] = blueprint.music_prompt
        elif pname == "param_5" and args[i] is None:
            args[i] = blueprint.lyrics
        elif label in overrides_by_label:
            args[i] = overrides_by_label[label]
    return args


def _extract_literal_choices(param: dict[str, Any]) -> list[str]:
    py_type = str((param.get("python_type") or {}).get("type") or "")
    if not py_type.startswith("Literal[") or not py_type.endswith("]"):
        return []
    inner = py_type[len("Literal[") : -1]
    return [item.strip().strip("'\"") for item in inner.split(",") if item.strip().strip("'\"")]


def _run_acestep_v15_space(
    space_id: str,
    blueprint: TrackBlueprint,
    config: Config,
    out_dir: Path,
) -> AudioResult:
    from gradio_client import Client

    logger.info("Connecting to Hugging Face Space: %s", space_id)
    kwargs: dict[str, Any] = {"verbose": False}
    if config.hf_token:
        kwargs["token"] = config.hf_token
    client = Client(space_id, **kwargs)

    info = client.view_api(all_endpoints=True, print_info=False, return_format="dict")
    endpoint = "/generation_wrapper"
    ep_info = info.get("named_endpoints", {}).get(endpoint)
    if not ep_info:
        raise RuntimeError(f"Endpoint {endpoint} not found on {space_id}")

    params = ep_info["parameters"]
    # Try default selected_model first, and if uninitialized, try other advertised models
    model_candidates: list[str | None] = [None]
    for p in params:
        if str(p.get("parameter_name") or "").strip().lower() == "selected_model":
            default_model = p.get("parameter_default")
            choices = _extract_literal_choices(p)
            model_candidates = [default_model] + [m for m in choices if m != default_model]
            break

    last_err: Exception | None = None
    for candidate_model in model_candidates:
        args = _build_acestep_v15_args(
            params,
            blueprint,
            config.target_duration_seconds,
            selected_model=candidate_model,
        )
        logger.info(
            "Generating '%s' via ACE-Step 1.5 (%s, model=%s, %d BPM, %s, %ds)...",
            blueprint.title,
            space_id,
            candidate_model or "default",
            blueprint.bpm,
            blueprint.key_signature,
            config.target_duration_seconds,
        )
        result = client.predict(*args, api_name=endpoint)
        if not isinstance(result, (list, tuple)) or len(result) < 1:
            last_err = RuntimeError(f"Unexpected ACE-Step result type: {type(result)}")
            continue

        audio_fp = _extract_filepath(result[0])
        if not audio_fp:
            status = result[10] if len(result) > 10 else "unknown status"
            last_err = RuntimeError(f"ACE-Step ({space_id}, model={candidate_model}) returned no audio file (status: {status})")
            logger.warning(str(last_err))
            if "not fully initialized" in str(status).lower():
                continue
            raise last_err

        out_path = _copy_or_download(audio_fp, out_dir, "track_acestep")
        dur = probe_duration(out_path)
        if dur < 15.0:
            raise RuntimeError(f"ACE-Step returned suspiciously short audio ({dur:.1f}s)")

        lrc_text = ""
        for slot in result[8:]:
            if isinstance(slot, str) and "[00:" in slot:
                lrc_text = slot
                break
        if not lrc_text:
            for slot in (result[8] if len(result) > 8 and isinstance(result[8], list) else []):
                fp = _extract_filepath(slot)
                if fp and fp.lower().endswith(".lrc") and Path(fp).exists():
                    lrc_text = Path(fp).read_text(encoding="utf-8", errors="ignore")
                    break

        logger.info("ACE-Step 1.5 succeeded (%s): %s (%.1fs)", space_id, out_path.name, dur)
        return AudioResult(audio_path=str(out_path), duration_seconds=dur, provider="acestep", lrc_text=lrc_text)

    raise last_err or RuntimeError(f"ACE-Step ({space_id}) failed for all models")


def _generate_via_acestep_v1_space(blueprint: TrackBlueprint, config: Config, out_dir: Path) -> AudioResult:
    from gradio_client import Client

    space_id = config.acestep_v1_space
    logger.info("Connecting to ACE-Step v1 Hugging Face Space: %s", space_id)
    kwargs: dict[str, Any] = {"verbose": False}
    if config.hf_token:
        kwargs["token"] = config.hf_token
    client = Client(space_id, **kwargs)

    info = client.view_api(all_endpoints=True, print_info=False, return_format="dict")
    endpoint = "/__call__"
    ep_info = info.get("named_endpoints", {}).get(endpoint)
    if not ep_info:
        raise RuntimeError(f"Endpoint {endpoint} not found on {space_id}")

    params = ep_info["parameters"]
    args: list[Any] = [p.get("parameter_default") for p in params]
    overrides = {
        "audio_duration": float(min(240, max(30, config.target_duration_seconds))),
        "prompt": blueprint.music_prompt,
        "lyrics": blueprint.lyrics,
        "infer_step": 40,
    }
    for i, p in enumerate(params):
        pname = str(p.get("parameter_name") or "").strip().lower()
        if pname in overrides:
            args[i] = overrides[pname]

    logger.info(
        "Generating '%s' via ACE-Step v1 (%s, %d BPM, %ds)...",
        blueprint.title,
        space_id,
        blueprint.bpm,
        config.target_duration_seconds,
    )
    result = client.predict(*args, api_name=endpoint)
    first_item = result[0] if isinstance(result, (list, tuple)) and result else result
    audio_fp = _extract_filepath(first_item)
    if not audio_fp:
        raise RuntimeError(f"ACE-Step v1 ({space_id}) returned no audio file: {result!r}")

    out_path = _copy_or_download(audio_fp, out_dir, "track_acestep_v1")
    dur = probe_duration(out_path)
    if dur < 15.0:
        raise RuntimeError(f"ACE-Step v1 returned suspiciously short audio ({dur:.1f}s)")

    logger.info("ACE-Step v1 succeeded: %s (%.1fs)", out_path.name, dur)
    return AudioResult(audio_path=str(out_path), duration_seconds=dur, provider="acestep_v1")


def _generate_via_acestep_space(blueprint: TrackBlueprint, config: Config, out_dir: Path) -> AudioResult:
    spaces_to_try = [config.acestep_space]
    for fallback in config.acestep_fallback_spaces:
        if fallback and fallback not in spaces_to_try:
            spaces_to_try.append(fallback)

    errors: list[str] = []
    for space_id in spaces_to_try:
        try:
            return _run_acestep_v15_space(space_id, blueprint, config, out_dir)
        except Exception as exc:
            errors.append(f"{space_id}: {exc}")
            logger.warning("ACE-Step 1.5 space '%s' failed: %s", space_id, exc)

    if config.acestep_v1_space:
        try:
            return _generate_via_acestep_v1_space(blueprint, config, out_dir)
        except Exception as exc:
            errors.append(f"{config.acestep_v1_space}: {exc}")
            logger.warning("ACE-Step v1 space '%s' failed: %s", config.acestep_v1_space, exc)

    raise RuntimeError(" | ".join(errors))


def _build_diffrhythm_args(
    params: list[dict[str, Any]],
    *,
    lrc_prompt: str,
    text_prompt: str,
    target_duration: int,
    file_handle_fn: Any | None = None,
) -> list[Any]:
    # DiffRhythm's Gradio slider enforces [95, 285] and uses capitalized 'Music_Duration'.
    clamped_duration = float(max(95, min(285, int(target_duration))))
    args: list[Any] = [p.get("parameter_default") for p in params]
    overrides = {
        "lrc": lrc_prompt,
        "text_prompt": text_prompt,
        "seed": 0,
        "randomize_seed": True,
        "steps": 32,
        "cfg_strength": 4.0,
        "file_type": "mp3",
        "odeint_method": "euler",
        "preference_infer": "speed first",
        "music_duration": clamped_duration,
    }
    for i, p in enumerate(params):
        pname = str(p.get("parameter_name") or "").strip().lower()
        if pname in overrides:
            args[i] = overrides[pname]
        elif pname == "ref_audio_path":
            # DiffRhythm's session state defaults to audio-prompt mode; keep a valid file handle.
            default_val = p.get("parameter_default")
            if isinstance(default_val, dict) and default_val.get("url") and file_handle_fn is not None:
                args[i] = file_handle_fn(default_val["url"])
    return args


def _generate_via_diffrhythm_space(blueprint: TrackBlueprint, config: Config, out_dir: Path) -> AudioResult:
    from gradio_client import Client, handle_file

    logger.info("Connecting to Hugging Face Space: %s", config.diffrhythm_space)
    kwargs: dict[str, Any] = {"verbose": False}
    if config.hf_token:
        kwargs["token"] = config.hf_token
    client = Client(config.diffrhythm_space, **kwargs)

    info = client.view_api(all_endpoints=True, print_info=False, return_format="dict")
    endpoint = "/infer_music"
    ep_info = info.get("named_endpoints", {}).get(endpoint)
    if not ep_info:
        raise RuntimeError(f"Endpoint {endpoint} not found on {config.diffrhythm_space}")

    # DiffRhythm slider supports 95..285s; cap to 95..150s for reliable free ZeroGPU runtime
    target_dur = max(95, min(config.target_duration_seconds, 150))
    lrc_prompt = format_lyrics_as_lrc(blueprint.lyrics, float(target_dur))

    args = _build_diffrhythm_args(
        ep_info["parameters"],
        lrc_prompt=lrc_prompt,
        text_prompt=blueprint.music_prompt,
        target_duration=target_dur,
        file_handle_fn=handle_file,
    )

    logger.info(
        "Generating '%s' via DiffRhythm (%d BPM, %ds)...",
        blueprint.title,
        blueprint.bpm,
        target_dur,
    )
    res = client.predict(*args, api_name=endpoint)
    audio_fp = _extract_filepath(res)
    if not audio_fp:
        raise RuntimeError(f"DiffRhythm returned no audio file: {res!r}")

    out_path = _copy_or_download(audio_fp, out_dir, "track_diffrhythm")
    dur = probe_duration(out_path)
    if dur < 15.0:
        raise RuntimeError(f"DiffRhythm returned short audio ({dur:.1f}s)")

    logger.info("DiffRhythm succeeded: %s (%.1fs)", out_path.name, dur)
    return AudioResult(audio_path=str(out_path), duration_seconds=dur, provider="diffrhythm", lrc_text=lrc_prompt)


# ---------------------------------------------------------------------------
# Procedural Stereo Dance/EDM Synthesizer (130-150 BPM, 100% CPU fallback)
# ---------------------------------------------------------------------------

_NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _parse_key(key_signature: str) -> tuple[int, bool]:
    parts = key_signature.strip().split()
    note = parts[0].upper() if parts else "A"
    is_minor = "min" in key_signature.lower()
    root = 45 + _NOTE_OFFSETS.get(note, 9) - 9  # base around A2 (45)
    while root < 40:
        root += 12
    while root > 51:
        root -= 12
    return root, is_minor


def _poly_saw(phase: np.ndarray) -> np.ndarray:
    return 2.0 * (phase - np.floor(phase + 0.5))


def _generate_procedural_edm(blueprint: TrackBlueprint, config: Config, out_dir: Path) -> AudioResult:
    """Synthesize a punchy, structured stereo Dance/EDM track at the exact BPM & key."""
    sr = 44100
    bpm = int(blueprint.bpm)
    spb = 60.0 / bpm            # seconds per beat
    bar_sec = spb * 4.0         # 4/4 time
    target_bars = max(16, int(round(config.target_duration_seconds / bar_sec)))
    # Align to 4-bar phrases for tight club structure
    target_bars = max(16, (target_bars // 4) * 4)
    duration = target_bars * bar_sec
    n_samples = int(duration * sr)
    logger.info(
        "Synthesizing procedural Dance/EDM track: '%s' | %d BPM | %s | %d bars (%.1fs)",
        blueprint.title, bpm, blueprint.key_signature, target_bars, duration,
    )

    root, is_minor = _parse_key(blueprint.key_signature)
    if is_minor:
        scale = [0, 2, 3, 5, 7, 8, 10]
        # Euphoric minor festival progression: i - VI - III - VII
        prog = [
            (0, [0, 3, 7, 12]),
            (8, [0, 4, 7, 12]),
            (3, [0, 4, 7, 12]),
            (10, [0, 4, 7, 12]),
        ]
    else:
        scale = [0, 2, 4, 5, 7, 9, 11]
        # Uplifting major progression: I - V - vi - IV
        prog = [
            (0, [0, 4, 7, 12]),
            (7, [0, 4, 7, 12]),
            (9, [0, 3, 7, 12]),
            (5, [0, 4, 7, 12]),
        ]

    rng = np.random.default_rng(abs(hash(blueprint.title)) % (2**32))

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    # Pre-build kick, clap, hi-hat one-shots
    kick_len = int(0.32 * sr)
    kt = np.arange(kick_len, dtype=np.float32) / sr
    kick_freq = 48.0 + 135.0 * np.exp(-kt * 26.0)
    kick_phase = 2.0 * np.pi * np.cumsum(kick_freq) / sr
    kick = np.sin(kick_phase) * np.exp(-kt * 9.5)
    kick += 0.25 * np.sin(2.0 * np.pi * 1600.0 * kt) * np.exp(-kt * 160.0)
    kick = np.tanh(kick * 1.65).astype(np.float32) * 0.92

    clap_len = int(0.22 * sr)
    ct = np.arange(clap_len, dtype=np.float32) / sr
    clap_noise = rng.standard_normal(clap_len).astype(np.float32)
    sos_bp = butter(3, [900, 3600], btype="bandpass", fs=sr, output="sos")
    clap_noise = sosfilt(sos_bp, clap_noise).astype(np.float32)
    clap_env = (
        np.exp(-ct * 48.0)
        + 0.7 * np.exp(-np.maximum(0.0, ct - 0.011) * 42.0) * (ct >= 0.011)
        + 0.85 * np.exp(-np.maximum(0.0, ct - 0.023) * 14.0) * (ct >= 0.023)
    )
    clap = (clap_noise * clap_env * 0.55).astype(np.float32)

    hat_len = int(0.11 * sr)
    ht = np.arange(hat_len, dtype=np.float32) / sr
    hat_noise = rng.standard_normal(hat_len).astype(np.float32)
    sos_hp = butter(3, 6200, btype="highpass", fs=sr, output="sos")
    hat_open = (sosfilt(sos_hp, hat_noise) * np.exp(-ht * 24.0) * 0.26).astype(np.float32)
    hat_closed = (sosfilt(sos_hp, hat_noise) * np.exp(-ht * 68.0) * 0.14).astype(np.float32)

    def _add(buf_l: np.ndarray, buf_r: np.ndarray, start_idx: int, sig: np.ndarray, gl: float = 1.0, gr: float = 1.0) -> None:
        if start_idx >= n_samples:
            return
        end_idx = min(n_samples, start_idx + sig.size)
        seg = sig[: end_idx - start_idx]
        buf_l[start_idx:end_idx] += seg * gl
        buf_r[start_idx:end_idx] += seg * gr

    # Arrange sections dynamically across target_bars
    # Ratio: intro (12%), build1 (12%), drop1 (28%), break (12%), build2 (8%), drop2 (20%), outro (8%)
    def _section(bar: int) -> str:
        r = bar / float(target_bars)
        if r < 0.12:
            return "intro"
        if r < 0.24:
            return "build1"
        if r < 0.52:
            return "drop1"
        if r < 0.64:
            return "break"
        if r < 0.72:
            return "build2"
        if r < 0.92:
            return "drop2"
        return "outro"

    # Compose two catchy 16-step melody motifs in the chosen scale
    def _make_motif() -> list[int | None]:
        pattern: list[int | None] = []
        for step in range(16):
            if step in {0, 3, 6, 8, 10, 12, 14}:
                deg = int(rng.choice([0, 2, 4, 6, 7, 9]))
                pattern.append(deg)
            else:
                pattern.append(None)
        return pattern

    motif_a = _make_motif()
    motif_b = _make_motif()

    # Track-level sidechain envelope (1.0 open, ducks right on each kick beat in drops/intro)
    sc_env = np.ones(n_samples, dtype=np.float32)

    for bar in range(target_bars):
        sec = _section(bar)
        bar_start = int(bar * bar_sec * sr)
        chord_offset, chord_tones = prog[bar % len(prog)]
        bass_midi = root + chord_offset - 12  # deep sub octave
        if bass_midi < 31:
            bass_midi += 12

        # Kick + Clap + Hats
        if sec in {"intro", "drop1", "drop2", "outro"}:
            for beat in range(4):
                b_idx = bar_start + int(beat * spb * sr)
                _add(left, right, b_idx, kick, 1.0, 1.0)
                # Sidechain ducking window
                sc_len = min(int(spb * 0.85 * sr), n_samples - b_idx)
                if sc_len > 0:
                    st = np.arange(sc_len, dtype=np.float32) / sr
                    duck = 0.22 + 0.78 * (1.0 - np.exp(-st * 11.0))
                    sc_env[b_idx : b_idx + sc_len] = np.minimum(sc_env[b_idx : b_idx + sc_len], duck)

                if sec in {"drop1", "drop2"} and beat in {1, 3}:
                    _add(left, right, b_idx, clap, 0.92, 0.96)
                # Offbeat open hi-hat
                if sec in {"drop1", "drop2", "intro"}:
                    oh_idx = b_idx + int(spb * 0.5 * sr)
                    _add(left, right, oh_idx, hat_open, 0.85, 1.05)

        if sec in {"drop1", "drop2"}:
            for s16 in range(16):
                if s16 % 2 == 1:
                    _add(left, right, bar_start + int(s16 * spb * 0.25 * sr), hat_closed, 0.9, 0.9)

        # Build-up snare/clap roll + white-noise riser
        if sec in {"build1", "build2"}:
            sub_sec = bar / float(target_bars)
            local = 0.5 if sec == "build1" else 0.8
            divs = 4 if (bar % 2 == 0) else 8
            for d in range(divs):
                idx = bar_start + int(d * (bar_sec / divs) * sr)
                gain = 0.45 + 0.55 * (d / max(1, divs))
                _add(left, right, idx, clap, gain * local, gain * local * 1.02)

            # Noise riser sweep across the bar
            bar_n = min(int(bar_sec * sr), n_samples - bar_start)
            if bar_n > 0:
                rt = np.linspace(0.0, 1.0, bar_n, dtype=np.float32)
                riser = rng.standard_normal(bar_n).astype(np.float32) * (0.04 + 0.14 * rt)
                cutoff = min(sr * 0.42, 400.0 + 4800.0 * (1.0 - max(0.0, min(1.0, (0.24 - sub_sec) * 6.0 if sec == "build1" else (0.72 - sub_sec) * 8.0))))
                sos_lp = butter(2, cutoff, btype="lowpass", fs=sr, output="sos")
                riser = sosfilt(sos_lp, riser).astype(np.float32)
                _add(left, right, bar_start, riser, 0.85, 0.95)

        # Rolling Bassline (offbeat / 16th energy)
        if sec in {"drop1", "drop2", "intro", "outro"}:
            step_n = int(spb * 0.25 * sr)
            t_step = np.arange(step_n, dtype=np.float32) / sr
            freq_b = _midi_to_hz(bass_midi)
            pattern_steps = [2, 3, 6, 7, 10, 11, 14, 15] if sec in {"drop1", "drop2"} else [2, 6, 10, 14]
            for s16 in pattern_steps:
                s_idx = bar_start + int(s16 * spb * 0.25 * sr)
                if s_idx >= n_samples:
                    break
                env = np.exp(-t_step * 9.0) * (1.0 - np.exp(-t_step * 220.0))
                wave = 0.65 * np.sin(2.0 * np.pi * freq_b * t_step) + 0.35 * _poly_saw(freq_b * t_step)
                sos_b = butter(3, 520.0 if sec in {"drop1", "drop2"} else 280.0, btype="lowpass", fs=sr, output="sos")
                bass_sig = (sosfilt(sos_b, wave) * env * 0.42).astype(np.float32)
                # Apply sidechain directly per hit segment
                sl = min(bass_sig.size, n_samples - s_idx)
                bass_sig[:sl] *= sc_env[s_idx : s_idx + sl]
                _add(left, right, s_idx, bass_sig, 0.95, 0.95)

        # Detuned Supersaw Chords (wide stereo)
        if sec in {"build1", "drop1", "break", "build2", "drop2"}:
            bar_n = min(int(bar_sec * sr), n_samples - bar_start)
            if bar_n > 0:
                bt = np.arange(bar_n, dtype=np.float32) / sr
                pad_l = np.zeros(bar_n, dtype=np.float32)
                pad_r = np.zeros(bar_n, dtype=np.float32)
                for tone in chord_tones:
                    hz = _midi_to_hz(root + chord_offset + tone + 12)
                    for detune, gl, gr in [(-0.008, 1.0, 0.2), (-0.003, 0.8, 0.6), (0.0, 0.7, 0.7), (0.003, 0.6, 0.8), (0.008, 0.2, 1.0)]:
                        saw = _poly_saw(hz * (1.0 + detune) * bt)
                        pad_l += saw * gl
                        pad_r += saw * gr
                pad_l /= (len(chord_tones) * 2.8)
                pad_r /= (len(chord_tones) * 2.8)
                cutoff = 3800.0 if sec in {"drop1", "drop2"} else (1100.0 if sec == "break" else 2200.0)
                sos_pad = butter(2, cutoff, btype="lowpass", fs=sr, output="sos")
                pad_l = sosfilt(sos_pad, pad_l).astype(np.float32)
                pad_r = sosfilt(sos_pad, pad_r).astype(np.float32)

                gain = 0.22 if sec in {"drop1", "drop2"} else 0.16
                if sec in {"drop1", "drop2"}:
                    env = sc_env[bar_start : bar_start + bar_n]
                else:
                    env = np.sin(np.linspace(0.15, math.pi - 0.15, bar_n, dtype=np.float32))
                left[bar_start : bar_start + bar_n] += pad_l * env * gain
                right[bar_start : bar_start + bar_n] += pad_r * env * gain

        # Catchy Pluck/Supersaw Lead Melody in Drops & Break
        if sec in {"drop1", "drop2", "break", "build2"}:
            motif = motif_a if (bar % 4 < 2) else motif_b
            step_n = int(spb * 0.35 * sr)
            lt = np.arange(step_n, dtype=np.float32) / sr
            l_env = np.exp(-lt * (7.5 if sec in {"drop1", "drop2"} else 4.5)) * (1.0 - np.exp(-lt * 260.0))
            for s16, deg in enumerate(motif):
                if deg is None:
                    continue
                octave = deg // len(scale)
                semi = scale[deg % len(scale)] + octave * 12
                lead_midi = root + chord_offset + 24 + semi
                if sec == "drop2" and s16 % 4 == 0:
                    lead_midi += 12  # euphoric drop2 lift
                hz = _midi_to_hz(lead_midi)
                sig_l = (0.55 * _poly_saw(hz * 0.996 * lt) + 0.45 * np.sin(2.0 * np.pi * hz * lt)) * l_env * 0.16
                sig_r = (0.55 * _poly_saw(hz * 1.004 * lt) + 0.45 * np.sin(2.0 * np.pi * hz * lt)) * l_env * 0.16
                s_idx = bar_start + int(s16 * spb * 0.25 * sr)
                _add(left, right, s_idx, sig_l.astype(np.float32), 1.0, 0.3)
                _add(left, right, s_idx, sig_r.astype(np.float32), 0.3, 1.0)

    # Ping-pong stereo delay (dotted 8th note) for lush club space
    delay_samples = int(spb * 0.75 * sr)
    if 0 < delay_samples < n_samples:
        fb_l = np.zeros_like(left)
        fb_r = np.zeros_like(right)
        fb_l[delay_samples:] = right[:-delay_samples] * 0.28
        fb_r[delay_samples:] = left[:-delay_samples] * 0.28
        if delay_samples * 2 < n_samples:
            fb_l[delay_samples * 2 :] += left[: -delay_samples * 2] * 0.12
            fb_r[delay_samples * 2 :] += right[: -delay_samples * 2] * 0.12
        left += fb_l
        right += fb_r

    # Clean fade-in (0.4s) and crisp fade-out (3.5s)
    fi = min(int(0.4 * sr), n_samples)
    fo = min(int(3.5 * sr), n_samples)
    left[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    right[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    left[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.5
    right[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.5

    # Club mastering: gentle saturation + peak normalize to -1.0 dBFS
    stereo = np.stack([left, right], axis=1)
    stereo = np.tanh(stereo * 1.15)
    peak = float(np.max(np.abs(stereo))) or 1.0
    target_peak = 10.0 ** (-1.0 / 20.0)
    stereo = stereo * (target_peak / peak)

    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / "track_procedural.wav"
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(wav_path, sr, pcm16)

    # Convert to compact 192 kbps MP3 using ffmpeg if available
    mp3_path = out_dir / "track_procedural.mp3"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)],
            check=True,
        )
        wav_path.unlink(missing_ok=True)
        final_path = mp3_path
    except Exception:
        final_path = wav_path

    dur = probe_duration(final_path)
    return AudioResult(
        audio_path=str(final_path),
        duration_seconds=dur,
        provider="procedural",
        sample_rate=sr,
        is_instrumental=True,
    )


def generate_music(blueprint: TrackBlueprint, config: Config, out_dir: Path) -> tuple[AudioResult, list[str]]:
    warnings: list[str] = []
    providers = config.music_providers or ["custom", "acestep", "diffrhythm", "procedural"]
    if "procedural" not in providers:
        providers.append("procedural")

    for provider in providers:
        try:
            if provider == "custom":
                if not config.custom_music_api_url:
                    continue
                return _generate_via_custom_api(blueprint, config, out_dir), warnings
            elif provider == "acestep":
                return _generate_via_acestep_space(blueprint, config, out_dir), warnings
            elif provider == "acestep_v1":
                return _generate_via_acestep_v1_space(blueprint, config, out_dir), warnings
            elif provider == "diffrhythm":
                return _generate_via_diffrhythm_space(blueprint, config, out_dir), warnings
            elif provider == "procedural":
                return _generate_procedural_edm(blueprint, config, out_dir), warnings
        except Exception as exc:
            msg = f"Music provider '{provider}' failed: {exc}"
            logger.warning(msg)
            warnings.append(msg)

    return _generate_procedural_edm(blueprint, config, out_dir), warnings
