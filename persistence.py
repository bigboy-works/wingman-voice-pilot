"""JSON persistence for each profile — features and calibration, never raw audio."""

from __future__ import annotations

import uuid
from collections import Counter
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from store import data_dir, profiles_root, read_json, write_json

# Per-request profile, so two testers in the same process do not share paths.
_active_profile: ContextVar[str | None] = ContextVar("active_profile_id", default=None)
RECENT_FEEDBACK_LIMIT = 24


def ensure_logs_dir() -> Path:
    return data_dir()


def active_profile_id() -> str | None:
    return _active_profile.get()


def _profile_root() -> Path:
    profile_id = active_profile_id()
    if not profile_id or any(part in profile_id for part in ("/", "\\")) or profile_id in {".", ".."}:
        root = data_dir() / "_no_profile"
    else:
        root = profiles_root() / profile_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def _path(name: str) -> Path:
    return _profile_root() / name


def set_profile_context(profile_id: str | None) -> Path | None:
    """
    Point persistence at this tester's profile folder.

    Call at the start of each app run after a profile is selected.
    """
    if not profile_id:
        _active_profile.set(None)
        ensure_logs_dir()
        return None
    _active_profile.set(str(profile_id))
    return _profile_root()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex[:12]}"


def new_take_id() -> str:
    return f"take_{uuid.uuid4().hex[:12]}"


def _read_json(path: Path, default: Any) -> Any:
    return read_json(path, default)


def _write_json(path: Path, payload: Any) -> None:
    write_json(path, payload)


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
        "meta": {**(meta or {}), "profile_id": active_profile_id()},
    }
    path = _path("baseline.json")
    _write_json(path, payload)
    return path


def load_baseline() -> dict[str, Any] | None:
    data = _read_json(_path("baseline.json"), None)
    if not data:
        return None
    return data.get("baseline")


def clear_baseline() -> None:
    """Remove locked baseline so enrollment can start cleanly."""
    path = _path("baseline.json")
    if path.exists():
        path.unlink()


def get_threshold_version() -> int:
    data = _read_json(_path("thresholds.json"), None)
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
        "profile_id": active_profile_id(),
    }
    path = _path("thresholds.json")
    _write_json(path, payload)
    return path


def load_recent_feedback() -> list[dict[str, Any]]:
    """Recent confirmed and corrected readings kept for this person's calibration."""
    data = _read_json(_path("recent_feedback.json"), [])
    return data if isinstance(data, list) else []


def remember_feedback(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep the latest feedback events. Older ones fall off this short memory."""
    rows = load_recent_feedback()
    row = dict(event)
    row["ts"] = _utc_now()
    row["profile_id"] = active_profile_id()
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
    _write_json(_path("recent_feedback.json"), rows)
    return rows


def load_intensity_bias() -> float:
    """Personal offset learned from intensity corrections. Zero until someone corrects a level."""
    data = _read_json(_path("intensity.json"), None)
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
        "profile_id": active_profile_id(),
    }
    path = _path("intensity.json")
    _write_json(path, payload)
    return path


def load_thresholds() -> dict[str, float] | None:
    data = _read_json(_path("thresholds.json"), None)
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
    predicted_states = (extra or {}).get("predicted_states")
    if expected_style and (predicted_state or predicted_states):
        from state_classifier import family_was_heard

        match = family_was_heard(expected_style, predicted_state, predicted_states)

    # When Scott enrolls a labeled take, the tapped state is the take's state.
    # Keep predicted_state for mismatch / calibration telemetry.
    display_state = expected_style or predicted_state or status
    row: dict[str, Any] = {
        "take_id": take_id,
        "session_id": session_id,
        "profile_id": active_profile_id(),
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

    history_path = _path("history.json")
    history = _read_json(history_path, [])
    if not isinstance(history, list):
        history = []
    history.append(row)
    history = history[-500:]
    _write_json(history_path, history)

    if phase in ("enrollment", "practice") or expected_style or user_feedback:
        cal = dict(row)
        cal["expected"] = expected_style
        cal["predicted"] = predicted_state
        append_calibration(cal)

    return take_id


def append_history(entry: dict[str, Any]) -> Path:
    history_path = _path("history.json")
    history = _read_json(history_path, [])
    if not isinstance(history, list):
        history = []
    row = {
        "ts": _utc_now(),
        "take_id": entry.get("take_id") or new_take_id(),
        "profile_id": active_profile_id(),
        **entry,
    }
    _strip_audio(row)
    if "transcript_snippet" in row:
        row["transcript_snippet"] = _clip_snippet(row.get("transcript_snippet"))
    history.append(row)
    history = history[-500:]
    _write_json(history_path, history)
    return history_path


def load_history() -> list[dict[str, Any]]:
    data = _read_json(_path("history.json"), [])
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
        _write_json(_path("history.json"), history)

    cal = load_calibration()
    for row in cal:
        if row.get("take_id") == take_id:
            row["user_feedback"] = feedback
    if cal:
        _write_json(_path("calibration.json"), cal[-200:])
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
        _write_json(_path("history.json"), history)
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
    corrected_states: list[str] | None = None,
    notes: list[str] | None = None,
    baseline_updated: bool = False,
) -> bool:
    """Mark a take with the tester's corrected state for calibration."""
    from state_classifier import family_was_heard, normalize_states

    history = load_history()
    found = False
    saved_states = normalize_states(corrected_states or corrected_state)
    for row in history:
        if row.get("take_id") == take_id:
            row["corrected_state"] = corrected_state
            row["corrected_states"] = saved_states
            row["expected_style"] = corrected_state
            row["expected_styles"] = saved_states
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
            if row.get("predicted_state") or row.get("predicted_states"):
                row["match"] = family_was_heard(
                    saved_states,
                    row.get("predicted_state"),
                    row.get("predicted_states"),
                )
            row["baseline_blended"] = bool(baseline_updated)
            found = True
            break
    if found:
        _write_json(_path("history.json"), history)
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
    calibration_path = _path("calibration.json")
    log = _read_json(calibration_path, [])
    if not isinstance(log, list):
        log = []
    row = {
        "ts": entry.get("ts") or _utc_now(),
        "profile_id": active_profile_id(),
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
    _write_json(calibration_path, log)
    return calibration_path


def load_calibration() -> list[dict[str, Any]]:
    data = _read_json(_path("calibration.json"), [])
    return data if isinstance(data, list) else []


def load_all_profiles_history() -> list[dict[str, Any]]:
    """Admin: merge history across every profile folder."""
    ensure_logs_dir()
    rows: list[dict[str, Any]] = []
    for path in sorted(profiles_root().glob("*/history.json")):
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
    from state_classifier import canonicalize_state, family_was_heard, normalize_states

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
        expected = r.get("expected_styles") or r.get("expected_style") or r.get("labeled") or r.get("expected")
        predicted = r.get("predicted_state") or r.get("predicted") or r.get("state")
        predicted_states = r.get("predicted_states") or r.get("states")
        if expected and (predicted or predicted_states) and r.get("status") != "skipped":
            heard = normalize_states(predicted_states or predicted)
            with_pred.append(
                {
                    **r,
                    "_e": canonicalize_state(str(expected[0] if isinstance(expected, list) else expected)),
                    "_p": heard[0],
                    "_hit": family_was_heard(expected, predicted, predicted_states),
                }
            )

    hits = sum(1 for r in with_pred if r["_hit"])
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
