"""Offline Whisper transcription helpers (faster-whisper preferred)."""

from __future__ import annotations

import io
import logging
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import soundfile as sf

# Prefer small models for interactive macOS use.
DEFAULT_MODEL = "base"
FALLBACK_MODEL = "tiny"

# Whisper sometimes emits bare punctuation or glued fragments.
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[A-Za-z0-9]+")


def whisper_available() -> tuple[bool, str]:
    """Return (ok, backend_name)."""
    try:
        import faster_whisper  # noqa: F401

        return True, "faster-whisper"
    except ImportError:
        pass
    try:
        import whisper  # noqa: F401

        return True, "openai-whisper"
    except ImportError:
        return False, "none"


@lru_cache(maxsize=2)
def _load_faster_whisper(model_size: str) -> Any:
    from faster_whisper import WhisperModel
    import ctranslate2

    # The CPU path prints an experimental MPS tip on Apple Silicon.
    # Keep warnings that are actual failures.
    ctranslate2.set_log_level(logging.ERROR)
    # int8 is a good default on Apple Silicon / CPU.
    return WhisperModel(model_size, device="cpu", compute_type="int8")


@lru_cache(maxsize=2)
def _load_openai_whisper(model_size: str) -> Any:
    import whisper

    return whisper.load_model(model_size)


def get_whisper_model(model_size: str = DEFAULT_MODEL) -> tuple[Any, str]:
    """
    Lazy-load a Whisper model. Prefer faster-whisper; fall back to openai-whisper.

    Call from a Streamlit `@st.cache_resource` wrapper so the model is shared.
    """
    ok, backend = whisper_available()
    if not ok:
        raise RuntimeError(
            "No Whisper backend installed. "
            "Install with: pip install faster-whisper  "
            "(or pip install openai-whisper)"
        )
    try:
        if backend == "faster-whisper":
            return _load_faster_whisper(model_size), "faster-whisper"
        return _load_openai_whisper(model_size), "openai-whisper"
    except Exception:
        # Retry with tinier model if base fails (download/memory).
        if model_size != FALLBACK_MODEL:
            return get_whisper_model(FALLBACK_MODEL)
        raise


def _write_temp_wav(data: bytes) -> Path:
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    sf.write(tmp_path, y, sr)
    return tmp_path


def normalize_word_token(raw: Any) -> str:
    """
    Turn a Whisper token into a single display word.

    Strips leading/trailing punctuation and whitespace so joins never smash
    into 'morning.I' or bare '.' fragments.
    """
    text = str(raw or "").strip()
    if not text:
        return ""
    # Whisper often prefixes a space: " morning"
    text = text.replace("\u3000", " ").strip()
    # Drop tokens that are only punctuation / symbols.
    if not re.search(r"[A-Za-z0-9]", text):
        return ""
    # Keep the lexical core (handles "don't", "it's").
    match = _WORD_TOKEN_RE.search(text)
    if not match:
        return ""
    return match.group(0)


def split_phrase_tokens(text: str) -> list[str]:
    """Split a segment/phrase into normal spaced words."""
    return [m.group(0) for m in _WORD_TOKEN_RE.finditer(str(text or ""))]


def words_to_phrase(words: list[dict[str, Any]]) -> str:
    """Join timed words into a readable spaced phrase."""
    parts = [normalize_word_token(w.get("word")) for w in words]
    return " ".join(p for p in parts if p)


def _distribute_words(
    tokens: list[str],
    *,
    start: float,
    end: float,
) -> list[dict[str, Any]]:
    """Spread phrase tokens evenly across a time span (segment fallback)."""
    if not tokens:
        return []
    start_f = float(start or 0.0)
    end_f = max(float(end or start_f), start_f)
    span = max(end_f - start_f, 0.05 * len(tokens))
    step = span / max(len(tokens), 1)
    out: list[dict[str, Any]] = []
    for i, token in enumerate(tokens):
        w_start = start_f + i * step
        w_end = start_f + (i + 1) * step
        out.append({"word": token, "start": w_start, "end": w_end})
    return out


# Keep every word from an ordinary take. The ceiling only bounds a pathological clip.
TIMED_WORD_LIMIT = 400
# Ordinary takes stay complete. The ceiling only bounds a pathological transcript.
TRANSCRIPT_CHAR_LIMIT = 4000


def keep_transcript(text: str | None) -> str:
    """Return the take transcript without the old 120-character snippet cut."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) <= TRANSCRIPT_CHAR_LIMIT:
        return cleaned
    return cleaned[:TRANSCRIPT_CHAR_LIMIT].rstrip()


def fullest_transcript(
    snippet: str | None,
    words: list[dict[str, Any]] | None = None,
) -> str:
    """Prefer the timed-word phrase when an older stored snippet was cut short."""
    stored = keep_transcript(snippet)
    if not words:
        return stored
    phrase = keep_transcript(words_to_phrase(words))
    if len(phrase) > len(stored):
        return phrase
    return stored or phrase


def clean_timed_words(
    words: list[dict[str, Any]], *, limit: int = TIMED_WORD_LIMIT
) -> list[dict[str, Any]]:
    """Normalize, de-glue, and bound timed words for UI + persistence."""
    out: list[dict[str, Any]] = []
    for item in words:
        if len(out) >= limit:
            break
        raw = str(item.get("word") or "")
        try:
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or start)
        except (TypeError, ValueError):
            start, end = 0.0, 0.0
        end = max(end, start)

        parts = split_phrase_tokens(raw)
        if not parts:
            continue
        # One Whisper token → one display word; multi-word blobs get split in time.
        pieces = (
            [{"word": parts[0], "start": start, "end": end}]
            if len(parts) == 1
            else _distribute_words(parts, start=start, end=end)
        )
        for piece in pieces:
            if len(out) >= limit:
                break
            out.append(
                {
                    "word": str(piece["word"])[:40],
                    "start": round(float(piece["start"]), 2),
                    "end": round(float(piece["end"]), 2),
                }
            )
    return out


def _faster_whisper_timed(model: Any, path: Path) -> tuple[str, list[dict[str, Any]], Any]:
    segments, info = model.transcribe(
        str(path),
        beam_size=1,
        vad_filter=True,
        # Quiet delivery sits near the default speech threshold and can drop
        # soft words. A lower threshold and longer pad keep those words.
        vad_parameters={
            "threshold": 0.28,
            "neg_threshold": 0.18,
            "min_silence_duration_ms": 2000,
            "speech_pad_ms": 700,
        },
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    parts: list[str] = []
    words: list[dict[str, Any]] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if text:
            parts.append(text)
        seg_words = getattr(seg, "words", None) or []
        if seg_words:
            for w in seg_words:
                token = getattr(w, "word", None)
                normalized = normalize_word_token(token)
                if not normalized:
                    # Keep raw for _clip_words splitter if it's a multi-word blob.
                    raw = str(token or "").strip()
                    if raw:
                        words.append(
                            {
                                "word": raw,
                                "start": float(getattr(w, "start", 0.0) or 0.0),
                                "end": float(getattr(w, "end", 0.0) or 0.0),
                            }
                        )
                    continue
                words.append(
                    {
                        "word": normalized,
                        "start": float(getattr(w, "start", 0.0) or 0.0),
                        "end": float(getattr(w, "end", 0.0) or 0.0),
                    }
                )
        elif text:
            # Segment-level fallback — split into words, don't store one glued blob.
            tokens = split_phrase_tokens(text)
            words.extend(
                _distribute_words(
                    tokens,
                    start=float(getattr(seg, "start", 0.0) or 0.0),
                    end=float(getattr(seg, "end", 0.0) or 0.0),
                )
            )
    # Rebuild text from cleaned words when possible so UI never shows smashed glue.
    cleaned_phrase = words_to_phrase(words)
    text = cleaned_phrase or " ".join(parts).strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text, words, info


def _openai_whisper_timed(model: Any, path: Path) -> tuple[str, list[dict[str, Any]], Any]:
    result = model.transcribe(str(path), fp16=False, word_timestamps=True)
    words: list[dict[str, Any]] = []
    for seg in result.get("segments") or []:
        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                token = w.get("word")
                normalized = normalize_word_token(token)
                if normalized:
                    words.append(
                        {
                            "word": normalized,
                            "start": float(w.get("start") or 0.0),
                            "end": float(w.get("end") or 0.0),
                        }
                    )
                else:
                    raw = str(token or "").strip()
                    if raw:
                        words.append(
                            {
                                "word": raw,
                                "start": float(w.get("start") or 0.0),
                                "end": float(w.get("end") or 0.0),
                            }
                        )
        else:
            chunk = (seg.get("text") or "").strip()
            if chunk:
                words.extend(
                    _distribute_words(
                        split_phrase_tokens(chunk),
                        start=float(seg.get("start") or 0.0),
                        end=float(seg.get("end") or 0.0),
                    )
                )
    cleaned_phrase = words_to_phrase(words)
    text = cleaned_phrase or (result.get("text") or "").strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text, words, result


def transcribe_audio(
    data: bytes,
    *,
    model_size: str = DEFAULT_MODEL,
    model_and_backend: tuple[Any, str] | None = None,
) -> dict[str, Any]:
    """
    Transcribe clip bytes. Returns text, timed words/segments, and backend metadata.

    Does not keep audio on disk beyond a temp file for the call.
    """
    if model_and_backend is None:
        model, backend = get_whisper_model(model_size)
    else:
        model, backend = model_and_backend

    tmp_path = _write_temp_wav(data)
    try:
        if backend == "faster-whisper":
            text, words, info = _faster_whisper_timed(model, tmp_path)
            language = getattr(info, "language", None)
        else:
            text, words, info = _openai_whisper_timed(model, tmp_path)
            language = info.get("language") if isinstance(info, dict) else None

        timed = clean_timed_words(words)
        phrase = keep_transcript(words_to_phrase(timed) or text)
        snippet = phrase
        return {
            "text": phrase,
            "snippet": snippet,
            "words": timed,
            "language": language,
            "backend": backend,
            "model_size": model_size,
        }
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
