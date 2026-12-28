"""
Optional local CPU ASR engine powered by TinyASR (`dkaraush/tinyasr` via `tinyasr-python`).

Uses quantized INT4 Rust/SIMD models (~35 MB disk, ~46 MB RAM, 40-120x realtime on CPU)
with built-in Silero VAD, punctuation, capitalization, and word-level timestamps.
"""

from __future__ import annotations

import os
import tempfile
import threading
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from src.cancellation import CancellationToken

try:
    import tinyasr as _tinyasr_mod
except ImportError:  # pragma: no cover
    _tinyasr_mod = None

_TINYASR_MODEL_CACHE: dict[tuple[str, str, int], object] = {}
_TINYASR_CACHE_LOCK = threading.Lock()


def is_tinyasr_available() -> bool:
    return _tinyasr_mod is not None


def resolve_tinyasr_languages(
    language: str,
    supported_languages: Optional[Sequence[str]] = None,
) -> Optional[list[str]]:
    """
    Maps Interview Anonymizer language option ('ru', 'en', 'auto') to TinyASR
    language restriction list for the trilingual `en-ru-uk` model.
    """
    lang = (language or "ru").strip().lower()
    allowed = {c.strip().lower() for c in (supported_languages or ()) if c}

    def _filter(codes: list[str]) -> Optional[list[str]]:
        if not allowed:
            return codes
        kept = [c for c in codes if c in allowed]
        return kept if kept else None

    if lang == "en":
        return _filter(["en"])
    if lang == "auto":
        # Prefer RU+EN code-switching when both are supported so IT terms stay Latin
        # without stray Ukrainian switches on Russian speech.
        if not allowed or ("ru" in allowed and "en" in allowed):
            return ["ru", "en"]
        return None
    return _filter(["ru"])


def tinyasr_words_to_timed_units(words: Iterable) -> list:
    """
    Converts TinyASR `Word(text, start, end, join)` items into word-level `TimedUnit`s.

    TinyASR emits punctuation and attached suffixes as separate Word entries with
    `join=True`. Merging `join=True` tokens onto the preceding TimedUnit keeps
    punctuation glued to its word and prevents diarization from splitting punctuation
    onto a neighboring speaker.
    """
    from src.transcriber import TimedUnit, clean_hallucinated_text

    units: list[TimedUnit] = []
    for item in words or ():
        if isinstance(item, dict):
            raw_text = str(item.get("text") or "")
            raw_start = item.get("start", 0.0)
            raw_end = item.get("end", raw_start)
            join_prev = bool(item.get("join", False))
        else:
            raw_text = str(getattr(item, "text", "") or "")
            raw_start = getattr(item, "start", 0.0)
            raw_end = getattr(item, "end", raw_start)
            join_prev = bool(getattr(item, "join", False))

        piece = raw_text.strip()
        if not piece:
            continue

        w_start = max(0.0, float(raw_start or 0.0))
        w_end = max(w_start + 0.02, float(raw_end or (w_start + 0.08)))

        if join_prev and units:
            prev = units[-1]
            prev.text = f"{prev.text}{piece}"
            prev.end = max(prev.end, w_end)
            continue

        cleaned = clean_hallucinated_text(piece)
        if not cleaned:
            # Keep standalone punctuation only if attached to an existing word; drop isolated garbage
            continue

        units.append(TimedUnit(start=w_start, end=w_end, text=f" {cleaned}"))

    return units


def _get_tinyasr_model(model_path: str, vad_path: str, threads: int) -> object:
    if _tinyasr_mod is None:
        raise RuntimeError(
            "Для модели TinyASR требуется пакет `tinyasr` (Python 3.12+ на Linux x86-64 или macOS arm64). "
            "В Docker он устанавливается автоматически после пересборки: docker compose up --build -d."
        )

    eff_threads = max(1, min(64, int(threads or 1)))
    cache_key = (os.path.abspath(model_path), os.path.abspath(vad_path), eff_threads)
    with _TINYASR_CACHE_LOCK:
        cached = _TINYASR_MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        loaded = _tinyasr_mod.Model(
            model_path,
            vad=vad_path,
            offline=True,
            threads=eff_threads,
        )
        _TINYASR_MODEL_CACHE[cache_key] = loaded
        return loaded


def transcribe_with_tinyasr(
    samples: np.ndarray,
    sample_rate: int,
    model_dir: str,
    model_file: str = "models/en-ru-uk.tzf.gz",
    vad_file: str = "models/silero_vad.onnx.gz",
    threads: int = 4,
    language: str = "ru",
    status_cb: Optional[Callable[[str], None]] = None,
    cancel_token: Optional[CancellationToken] = None,
) -> list:
    """
    Runs offline TinyASR transcription over normalized 16 kHz mono float32 samples
    and returns word-level `list[TimedUnit]`.
    """
    from src.transcriber import TimedUnit, Transcriber, clean_hallucinated_text

    if cancel_token:
        cancel_token.check()

    if samples is None or len(samples) < 160:
        return []

    model_path = os.path.join(model_dir, *model_file.split("/"))
    vad_path = os.path.join(model_dir, *vad_file.split("/"))
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"TinyASR model file not found: {model_path}")
    if not os.path.isfile(vad_path):
        raise FileNotFoundError(f"TinyASR VAD file not found: {vad_path}")

    eff_threads = max(1, min(64, int(threads or 1)))
    model = _get_tinyasr_model(model_path, vad_path, eff_threads)

    if cancel_token:
        cancel_token.check()

    supported = getattr(model, "languages", None)
    tiny_langs = resolve_tinyasr_languages(language, supported)

    if status_cb:
        lang_desc = "+".join(tiny_langs) if tiny_langs else "auto"
        status_cb(
            f"Локальная транскрибация TinyASR (CPU Rust INT4, потоков: {eff_threads}, язык: {lang_desc})..."
        )

    fd, tmp_wav = tempfile.mkstemp(prefix="tinyasr_in_", suffix=".wav")
    os.close(fd)
    try:
        Transcriber._write_wav_16k_mono(tmp_wav, samples, sample_rate=sample_rate)
        if cancel_token:
            cancel_token.check()
        result = model.transcribe(tmp_wav, language=tiny_langs)
    finally:
        try:
            os.remove(tmp_wav)
        except OSError:
            pass

    if cancel_token:
        cancel_token.check()

    words = getattr(result, "words", None) or ()
    units = tinyasr_words_to_timed_units(words)

    if not units:
        fallback_txt = clean_hallucinated_text(str(getattr(result, "text", "") or ""))
        if fallback_txt:
            dur = len(samples) / float(sample_rate) if sample_rate > 0 else 0.1
            units.append(TimedUnit(start=0.0, end=max(0.1, dur), text=f" {fallback_txt}"))

    return units
