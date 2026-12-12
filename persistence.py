"""JSON persistence under logs/profiles/<id>/ — features and calibration, never raw audio."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
PROFILES_ROOT = LOGS_DIR / "profiles"

# Active profile paths — set via set_profile_context() before read/write.
_active_profile_id: str | None = None
BASELINE_PATH = LOGS_DIR / "baseline.json"
HISTORY_PATH = LOGS_DIR / "history.json"
CALIBRATION_PATH = LOGS_DIR / "calibration.json"
THRESHOLDS_PATH = LOGS_DIR / "thresholds.json"
INTENSITY_PATH = LOGS_DIR / "intensity.json"
RECENT_FEEDBACK_PATH = LOGS_DIR / "recent_feedback.json"
RECENT_FEEDBACK_LIMIT = 24


def ensure_logs_dir() -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    return LOGS_DIR


def active_profile_id() -> str | None:
    return _active_profile_id


def set_profile_context(profile_id: str | None) -> Path | None:
    """
    Point persistence at logs/profiles/<profile_id>/.

    Call at the start of each app run after a profile is selected.
    """
    global _active_profile_id, BASELINE_PATH, HISTORY_PATH, CALIBRATION_PATH, THRESHOLDS_PATH
    global INTENSITY_PATH, RECENT_FEEDBACK_PATH
    _active_profile_id = profile_id
    if not profile_id:
        # Safe fallback paths (unused until a profile is chosen).
        ensure_logs_dir()
        BASELINE_PATH = LOGS_DIR / "_no_profile" / "baseline.json"
        HISTORY_PATH = LOGS_DIR / "_no_profile" / "history.json"
        CALIBRATION_PATH = LOGS_DIR / "_no_profile" / "calibration.json"
        THRESHOLDS_PATH = LOGS_DIR / "_no_profile" / "thresholds.json"
        INTENSITY_PATH = LOGS_DIR / "_no_profile" / "intensity.json"
        RECENT_FEEDBACK_PATH = LOGS_DIR / "_no_profile" / "recent_feedback.json"
        return None
    root = PROFILES_ROOT / profile_id
    root.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH = root / "baseline.json"
    HISTORY_PATH = root / "history.json"
    CALIBRATION_PATH = root / "calibration.json"
    THRESHOLDS_PATH = root / "thresholds.json"
    INTENSITY_PATH = root / "intensity.json"
    RECENT_FEEDBACK_PATH = root / "recent_feedback.json"
    return root


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex[:12]}"


def new_take_id() -> str:
    return f"take_{uuid.uuid4().hex[:12]}"


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _clip_snippet(snippet: Any) -> str | None:
    """Keep the take transcript. Older logs used a 120-character cut."""
    if not isinstance(snippet, str) or not snippet:
        return None
    from whisper_transcribe import keep_transcript

    kept = keep_transcript(snippet)
    return kept or None


def _strip_audio(row: dict[str, Any]) -> dict[str, Any]:
    row.pop("audio_bytes", None)
    row.pop("audio", None)
    return row


def save_baseline(baseline: dict[str, Any], meta: dict[str, Any] | None = None) -> Path:
    payload = {
        "updated_at": _utc_now(),
        "baseline": baseline,
        "meta": {**(meta or {}), "profile_id": _active_profile_id},
    }
    _write_json(BASELINE_PATH, payload)
    return BASELINE_PATH


def load_baseline() -> dict[str, Any] | None:
    data = _read_json(BASELINE_PATH, None)
    if not data:
        return None
    return data.get("baseline")


def clear_baseline() -> None:
    """Remove locked baseline so enrollment can start cleanly."""
    if BASELINE_PATH.exists():
        BASELINE_PATH.unlink()


def get_threshold_version() -> int:
    data = _read_json(THRESHOLDS_PATH, None)
    if not data:
        return 0
    try:
        return int(data.get("version") or 0)
    except (TypeError, ValueError):
        return 0


def save_thresholds(thresholds: dict[str, float], *, bump: bool = True) -> Path:
    version = get_threshold_version()
    if bump:
        version += 1
    payload = {
        "updated_at": _utc_now(),
        "version": version,
        "thresholds": thresholds,
        "profile_id": _active_profile_id,
    }
    _write_json(THRESHOLDS_PATH, payload)
    return THRESHOLDS_PATH


def load_recent_feedback() -> list[dict[str, Any]]:
    """Recent confirmed and corrected readings kept for this person's calibration."""
    data = _read_json(RECENT_FEEDBACK_PATH, [])
    return data if isinstance(data, list) else []


def remember_feedback(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep the latest feedback events. Older ones fall off this short memory."""
    rows = load_recent_feedback()
    row = dict(event)
    row["ts"] = _utc_now()
    row["profile_id"] = _active_profile_id
    features = row.get("features")
    if isinstance(features, dict):
        row["features"] = {
            key: features.get(key)
            for key in (
                "rate",
                "pitch",
                "volume",
                "pitch_stability",
                "volume_spike",
                "volume_fluctuation",
            )
            if key in features
        }
    rows.append(row)
    rows = rows[-RECENT_FEEDBACK_LIMIT:]
    _write_json(RECENT_FEEDBACK_PATH, rows)
    return rows


def load_intensity_bias() -> float:
    """Personal offset learned from intensity corrections. Zero until someone corrects a level."""
    data = _read_json(INTENSITY_PATH, None)
    if not isinstance(data, dict):
        return 0.0
    try:
        return float(data.get("bias") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def save_intensity_bias(bias: float) -> Path:
    payload = {
        "updated_at": _utc_now(),
        "bias": round(float(bias), 4),
        "profile_id": _active_profile_id,
    }
    _write_json(INTENSITY_PATH, payload)
    return INTENSITY_PATH


def load_thresholds() -> dict[str, float] | None:
    data = _read_json(THRESHOLDS_PATH, None)
    if not data:
        return None
    th = data.get("thresholds")
    return th if isinstance(th, dict) else None


def log_take(
    *,
    session_id: str,
    phase: str,
    features: dict[str, Any] | None = None,
    predicted_state: str | None = None,
    expected_style: str | None = None,
    deviations: dict[str, Any] | None = None,
    transcript_snippet: str | None = None,
    phrase_id: str | None = None,
    phrase_index: int | None = None,
    user_feedback: str | None = None,
    threshold_version: int | None = None,
    status: str = "recorded",
    cues: list[str] | None = None,
    score: float | None = None,
    notes: list[str] | str | None = None,
    source: str | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Append a normalized take. Returns take_id. Never stores raw audio."""
    take_id = new_take_id()
    match: bool | None = None
    if expected_style and predicted_state:
        match = expected_style == predicted_state

    # When Scott enrolls a labeled take, the tapped state is the take's state.
    # Keep predicted_state for mismatch / calibration telemetry.
    display_state = expected_style or predicted_state or status
    row: dict[str, Any] = {
        "take_id": take_id,
        "session_id": session_id,
        "profile_id": _active_profile_id,
        "ts": _utc_now(),
        "phase": phase,
        "source": source or phase,
        "phrase_id": phrase_id,
        "phrase_index": phrase_index,
        "expected_style": expected_style,
        "predicted_state": predicted_state,
        "labeled": expected_style,
        "state": display_state,
        "features": features,
        "deviations": deviations,
        "transcript_snippet": _clip_snippet(transcript_snippet),
        "user_feedback": user_feedback,
        "threshold_version": (
            get_threshold_version() if threshold_version is None else threshold_version
        ),
        "status": status,
        "cues": cues or [],
        "score": score,
        "match": match,
        "notes": notes,
    }
    if extra:
        row.update(extra)
    _strip_audio(row)

    history = _read_json(HISTORY_PATH, [])
    if not isinstance(history, list):
        history = []
    history.append(row)
    history = history[-500:]
    _write_json(HISTORY_PATH, history)

    if phase in ("enrollment", "practice") or expected_style or user_feedback:
        cal = dict(row)
        cal["expected"] = expected_style
        cal["predicted"] = predicted_state
        append_calibration(cal)

    return take_id


def append_history(entry: dict[str, Any]) -> Path:
    history = _read_json(HISTORY_PATH, [])
    if not isinstance(history, list):
        history = []
    row = {
        "ts": _utc_now(),
        "take_id": entry.get("take_id") or new_take_id(),
        "profile_id": _active_profile_id,
        **entry,
    }
    _strip_audio(row)
    if "transcript_snippet" in row:
        row["transcript_snippet"] = _clip_snippet(row.get("transcript_snippet"))
    history.append(row)
    history = history[-500:]
    _write_json(HISTORY_PATH, history)
    return HISTORY_PATH


def load_history() -> list[dict[str, Any]]:
    data = _read_json(HISTORY_PATH, [])
    return data if isinstance(data, list) else []


def update_take_feedback(take_id: str, feedback: str) -> bool:
    history = load_history()
    found = False
    for row in history:
        if row.get("take_id") == take_id:
            row["user_feedback"] = feedback
            found = True
            break
    if found:
        _write_json(HISTORY_PATH, history)

    cal = load_calibration()
    for row in cal:
        if row.get("take_id") == take_id:
            row["user_feedback"] = feedback
    if cal:
        _write_json(CALIBRATION_PATH, cal[-200:])
    return found


def update_take_intensity(
    take_id: str,
    *,
    predicted: str,
    corrected: str | None = None,
    confirmed: bool = False,
) -> bool:
    """Store whether the predicted intensity was right, and the corrected level."""
    history = load_history()
    found = False
    for row in history:
        if row.get("take_id") == take_id:
            row["intensity_feedback"] = "correct" if confirmed else "corrected"
            row["predicted_intensity"] = predicted
            if corrected:
                row["corrected_intensity"] = corrected
            found = True
            break
    if found:
        _write_json(HISTORY_PATH, history)
        for row in history:
            if row.get("take_id") == take_id:
                cal = dict(row)
                cal["event"] = "intensity_feedback"
                append_calibration(cal)
                break
    return found


def update_take_correction(
    take_id: str,
    *,
    corrected_state: str,
    notes: list[str] | None = None,
    baseline_updated: bool = False,
) -> bool:
    """Mark a take with the tester's corrected state for calibration."""
    history = load_history()
    found = False
    for row in history:
        if row.get("take_id") == take_id:
            row["corrected_state"] = corrected_state
            row["expected_style"] = corrected_state
            row["labeled"] = corrected_state
            row["user_feedback"] = "corrected"
            if notes:
                prior = row.get("notes")
                if isinstance(prior, list):
                    row["notes"] = prior + list(notes)
                elif prior:
                    row["notes"] = [str(prior), *notes]
                else:
                    row["notes"] = list(notes)
            if row.get("predicted_state"):
                row["match"] = row.get("predicted_state") == corrected_state
            row["baseline_blended"] = bool(baseline_updated)
            found = True
            break
    if found:
        _write_json(HISTORY_PATH, history)
        # Mirror into calibration log for admin.
        for row in history:
            if row.get("take_id") == take_id:
                cal = dict(row)
                cal["expected"] = corrected_state
                cal["predicted"] = row.get("predicted_state")
                cal["event"] = "take_correction"
                append_calibration(cal)
                break
    return found


def append_calibration(entry: dict[str, Any]) -> Path:
    log = _read_json(CALIBRATION_PATH, [])
    if not isinstance(log, list):
        log = []
    row = {
        "ts": entry.get("ts") or _utc_now(),
        "profile_id": _active_profile_id,
        **entry,
    }
    if "take_id" not in row:
        row["take_id"] = new_take_id()
    _strip_audio(row)
    if "transcript_snippet" in row:
        row["transcript_snippet"] = _clip_snippet(row.get("transcript_snippet"))
    if row.get("expected_style") and not row.get("expected"):
        row["expected"] = row["expected_style"]
    if row.get("predicted_state") and not row.get("predicted"):
        row["predicted"] = row["predicted_state"]
    log.append(row)
    log = log[-200:]
    _write_json(CALIBRATION_PATH, log)
    return CALIBRATION_PATH


def load_calibration() -> list[dict[str, Any]]:
    data = _read_json(CALIBRATION_PATH, [])
    return data if isinstance(data, list) else []


def load_all_profiles_history() -> list[dict[str, Any]]:
    """Admin: merge history across every profile folder."""
    ensure_logs_dir()
    PROFILES_ROOT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for path in sorted(PROFILES_ROOT.glob("*/history.json")):
        pid = path.parent.name
        data = _read_json(path, [])
        if not isinstance(data, list):
            continue
        for row in data:
            if isinstance(row, dict):
                rows.append({**row, "profile_id": row.get("profile_id") or pid})
    rows.sort(key=lambda r: str(r.get("ts") or ""))
    return rows


def compute_admin_aggregates(history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Hit rates, state counts, and feedback tallies for the admin view."""
    from state_classifier import canonicalize_state

    rows = history if history is not None else load_history()
    labeled = [
        r
        for r in rows
        if (r.get("expected_style") or r.get("labeled") or r.get("expected"))
        and r.get("event") != "threshold_nudge"
        and not str(r.get("source") or "").endswith("_nudge")
    ]
    with_pred = []
    for r in labeled:
        expected = r.get("expected_style") or r.get("labeled") or r.get("expected")
        predicted = r.get("predicted_state") or r.get("predicted") or r.get("state")
        if expected and predicted and r.get("status") != "skipped":
            with_pred.append(
                {
                    **r,
                    "_e": canonicalize_state(str(expected)),
                    "_p": canonicalize_state(str(predicted)),
                }
            )

    hits = sum(1 for r in with_pred if r["_e"] == r["_p"])
    total = len(with_pred)
    by_expected = Counter(r["_e"] for r in with_pred)
    by_predicted = Counter(r["_p"] for r in with_pred)
    by_phase = Counter(r.get("phase") or "unknown" for r in rows)
    by_profile = Counter(r.get("profile_id") or "unknown" for r in rows)
    feedback = Counter(
        (r.get("user_feedback") or "none")
        for r in labeled
        if r.get("user_feedback") or r.get("status") != "skipped"
    )
    confusion: dict[str, Counter[str]] = {}
    for r in with_pred:
        confusion.setdefault(str(r["_e"]), Counter())[str(r["_p"])] += 1

    sessions = {r.get("session_id") for r in rows if r.get("session_id")}

    return {
        "take_count": len(rows),
        "session_count": len(sessions),
        "labeled_with_prediction": total,
        "hits": hits,
        "hit_rate": round(hits / total, 3) if total else None,
        "by_expected": dict(by_expected),
        "by_predicted": dict(by_predicted),
        "by_phase": dict(by_phase),
        "by_profile": dict(by_profile),
        "feedback": dict(feedback),
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }
