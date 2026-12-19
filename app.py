"""Wingman Voice Lab — profile → enrollment or live monitor."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import streamlit as st

from admin_view import render_admin_gate_controls, render_admin_view, sync_admin_gate_from_query
from enrollment import empty_enrollment_state, phrase_count, render_enrollment_wizard
from feedback_ui import render_feedback_prompt, render_take_feedback_question
from monitor_charts import render_monitor, render_take_history
from persistence import (
    clear_baseline,
    get_threshold_version,
    load_baseline,
    load_history,
    load_intensity_bias,
    load_recent_feedback,
    load_thresholds,
    log_take,
    new_session_id,
    save_baseline,
    save_intensity_bias,
    save_thresholds,
    remember_feedback,
    set_profile_context,
    update_take_correction,
    update_take_intensity,
)
from profile_gate import render_profile_gate, route_after_profile_select
from profiles import clear_profile_baseline, get_profile, touch_profile
from mic_volume import (
    annotate_mic,
    apply_unready_mic_caution,
    baseline_for_mic,
    inherit_first_mic,
    remember_mic_volume,
)
from record_controls import capture_audio_clip
from state_classifier import (
    DESIGN_STATES,
    canonicalize_state,
    classify_state,
    default_thresholds,
    display_state_label,
    display_states_label,
    normalize_states,
    states_from_result,
    estimate_intensity,
    nudge_intensity_bias,
    nudge_thresholds_from_label,
)
from voice_features import blend_baseline, extract_feature_timeseries, extract_features
from whisper_transcribe import (
    DEFAULT_MODEL,
    clean_timed_words,
    fullest_transcript,
    whisper_available,
    words_to_phrase,
)

st.set_page_config(
    page_title="Wingman Voice Lab",
    page_icon=":material/monitor_heart:",
    layout="wide",
)

HISTORY_CHART_LIMIT = 40
ENROLL_PILL_COLS = 4

# Plain-language notes for Enroll mode — what it sounds like / what to aim for.
# Keep free of DSP jargon; shown with the Speak cue after a family is tapped.
STATE_NOTES: dict[str, dict[str, str]] = {
    "neutral": {
        "sounds_like": (
            "Your everyday speaking voice — clear, comfortable, nothing special. "
            "Calm, focused, or confident delivery belongs here too."
        ),
        "aim_for": "Talk the way you would to a friend about your day. No acting.",
    },
    "happy": {
        "sounds_like": (
            "Warm and upbeat — a real smile in the voice. "
            "Excited or playful energy still counts as happy."
        ),
        "aim_for": (
            "Brighter / a bit higher pitch, lighter bounce, a touch more energy. "
            "Keep it friendly — different from sad."
        ),
    },
    "rushed": {
        "sounds_like": (
            "Moving fast — busy, wrapping up, or short on patience. "
            "Hurried and impatient takes enroll as rushed."
        ),
        "aim_for": "Quicker pace, slightly louder or clipped. Urgency without falling apart.",
    },
    "frustrated": {
        "sounds_like": (
            "Annoyed that something still isn’t working, or an edge in the voice. "
            "Irritated delivery enrolls as frustrated."
        ),
        "aim_for": "Clipped pace, a bit louder or sharper, pitch that tightens. Not a full yell.",
    },
    "nervous": {
        "sounds_like": (
            "Uneasy — breath catches, rhythm wobbles, or the voice sounds pressed. "
            "Stressed or anxious delivery enrolls as nervous."
        ),
        "aim_for": "Slight shake or uneven pace. Don’t force a stutter.",
    },
    "thinking": {
        "sounds_like": (
            "Working something out — slower, steadier, a little more settled than usual. "
            "A question by itself is not thinking."
        ),
        "aim_for": (
            "Slow down a bit and keep the voice even. "
            "Don't shake it up. Uneasy delivery is nervous, not thinking."
        ),
    },
    "suppressed": {
        "sounds_like": (
            "Held back — the voice stays close to your usual loudness, but pitch and volume move less."
        ),
        "aim_for": (
            "Keep the level near your everyday voice and flatten the bounce. "
            "Don't drop into a sad, quiet collapse."
        ),
    },
    "sad": {
        "sounds_like": (
            "Down and quiet — something hurt, or heavy and withdrawn."
        ),
        "aim_for": (
            "Softer, lower, slower than your everyday voice. Gentle, not theatrical."
        ),
    },
}
ENROLL_NOTES = STATE_NOTES


def init_state() -> None:
    defaults: dict[str, Any] = {
        "profile_id": None,
        "profile_name": None,
        "phase": "gate",  # gate | enrollment | live | practice
        "enrollment": empty_enrollment_state(),
        "baseline": None,
        "thresholds": default_thresholds(),
        "trace": [],
        "last_result": None,
        "transcribe_enabled": True,
        "whisper_model_size": DEFAULT_MODEL,
        "session_id": new_session_id(),
        "pending_feedback": [],
        "admin_unlocked": False,
        "signed_in_name": None,
        "view": "tester",
        "hydrated": False,
        # Post-baseline primary mode: Enroll (label takes) vs Test (soundbite).
        "work_mode": "Test",
        "enroll_state": None,
        # Live-while-recording preview (CCv2 trailing-window snapshots).
        "is_recording": False,
        "live_preview": None,
        "live_preview_source": None,
        "live_snapshot_bytes": None,
        "live_snapshot_meta": None,
        "live_snapshot_pending": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    sync_admin_gate_from_query()

    pid = st.session_state.get("profile_id")
    if not pid:
        set_profile_context(None)
        st.session_state.phase = "gate"
        return

    set_profile_context(str(pid))
    touch_profile(str(pid))
    meta = get_profile(str(pid))
    if meta:
        st.session_state.profile_name = meta.get("name")

    if not st.session_state.hydrated:
        st.session_state.baseline = load_baseline()
        st.session_state.thresholds = load_thresholds() or default_thresholds()
        st.session_state.enrollment = empty_enrollment_state()
        st.session_state.trace = []
        st.session_state.last_result = None
        st.session_state.pending_feedback = []
        st.session_state.session_id = new_session_id()

        nxt = route_after_profile_select()
        st.session_state.phase = nxt
        if nxt == "live":
            # Land on unmistakable Enroll | Test — default to Test soundbites.
            st.session_state.work_mode = st.session_state.get("work_mode") or "Test"
        if nxt == "live" and st.session_state.baseline is not None:
            prior = load_history()
            for row in prior[-HISTORY_CHART_LIMIT:]:
                feats = row.get("features") or {}
                dev = row.get("deviations") or {}
                raw_words = row.get("words") or []
                # Re-normalize any older smashed tokens stored in history.
                words = clean_timed_words(raw_words) if raw_words else []
                transcript = fullest_transcript(
                    row.get("transcript_snippet") or "",
                    words,
                )
                st.session_state.trace.append(
                    {
                        "t": f"take {len(st.session_state.trace) + 1}",
                        "rate_pct": (dev or {}).get("rate_pct", 0.0),
                        "pitch_pct": (dev or {}).get("pitch_pct", 0.0),
                        "volume_pct": (dev or {}).get("volume_pct", 0.0),
                        "state": canonicalize_state(
                            row.get("state")
                            or row.get("predicted_state")
                            or "neutral"
                        ),
                        "states": list(
                            row.get("corrected_states")
                            or row.get("predicted_states")
                            or row.get("states")
                            or [
                                canonicalize_state(
                                    row.get("state")
                                    or row.get("predicted_state")
                                    or "neutral"
                                )
                            ]
                        ),
                        "rate": feats.get("rate"),
                        "pitch": feats.get("pitch"),
                        "volume": feats.get("volume"),
                        "transcript": transcript,
                        "words": words,
                        "duration_s": feats.get("duration_s"),
                    }
                )
        st.session_state.hydrated = True


@st.cache_resource(show_spinner="Loading Whisper model…")
def cached_whisper(model_size: str):
    from whisper_transcribe import get_whisper_model

    return get_whisper_model(model_size)


def maybe_transcribe(audio_bytes: bytes) -> dict[str, Any] | None:
    if not st.session_state.transcribe_enabled:
        return None
    ok, _ = whisper_available()
    if not ok:
        return None
    from whisper_transcribe import transcribe_audio

    model_and_backend = cached_whisper(st.session_state.whisper_model_size)
    return transcribe_audio(
        audio_bytes,
        model_size=st.session_state.whisper_model_size,
        model_and_backend=model_and_backend,
    )


def extract_and_optional_transcribe(
    audio_bytes: bytes,
) -> tuple[dict[str, Any], str | None, list[dict[str, Any]]]:
    transcript_info = maybe_transcribe(audio_bytes)
    transcript = (transcript_info or {}).get("text")
    features = extract_features(audio_bytes, transcript=transcript)
    words = list((transcript_info or {}).get("words") or [])
    snippet = fullest_transcript(
        (transcript_info or {}).get("snippet") or transcript,
        words,
    ) or None
    return features, snippet, words


def _session_mic(*, live: bool = False) -> tuple[str, str]:
    if live:
        meta = st.session_state.get("live_snapshot_meta") or {}
        mic_id = str(meta.get("mic_id") or st.session_state.get("active_mic_id") or "")
        label = str(
            meta.get("mic_label")
            or st.session_state.get("active_mic_label")
            or "Unknown microphone"
        )
        return mic_id, label
    return (
        str(st.session_state.get("last_clip_mic_id") or ""),
        str(st.session_state.get("last_clip_mic_label") or "Unknown microphone"),
    )


def _baseline_ready_for_mic(
    mic_id: str,
    mic_label: str,
    *,
    take_volume: float | None = None,
) -> tuple[dict[str, Any], bool, str]:
    baseline = st.session_state.baseline
    inherited, changed = inherit_first_mic(baseline, mic_id, mic_label)
    if changed:
        st.session_state.baseline = inherited
        save_baseline(
            inherited,
            meta={"source": "mic_volume_inherit", "mic_label": mic_label},
        )
        baseline = inherited
    return baseline_for_mic(
        baseline,
        mic_id,
        mic_label,
        take_volume=take_volume,
    )


def process_live_snapshot(audio_bytes: bytes) -> dict[str, Any] | None:
    """Fast path while recording: features + classify, no Whisper / no history write."""
    if st.session_state.baseline is None:
        return None
    features = extract_features(audio_bytes, transcript=None)
    mic_id, mic_label = _session_mic(live=True)
    features["mic_id"] = mic_id
    features["mic_label"] = mic_label
    compare_base, mic_ready, mic_label = _baseline_ready_for_mic(
        mic_id,
        mic_label,
        take_volume=float(features.get("volume") or 0.0),
    )
    result = classify_state(
        features,
        compare_base,
        st.session_state.thresholds,
        scenario="live",
        intensity_bias=load_intensity_bias(),
        recent_feedback=load_recent_feedback(),
    )
    if not mic_ready:
        result = apply_unready_mic_caution(result, mic_label)
    annotate_mic(result, label=mic_label, ready=mic_ready, mic_id=mic_id)
    series = extract_feature_timeseries(
        audio_bytes,
        baseline=compare_base,
    )
    stamp = datetime.now().strftime("%H:%M:%S")
    preview = {
        "features": features,
        "result": result,
        "deviations": result["deviations"],
        "stamp": stamp,
        "series_points": series.get("points") or [],
        "duration_s": series.get("duration_s") or features.get("duration_s") or 0.0,
    }
    st.session_state.live_preview = preview
    st.session_state.live_preview_source = "stream"
    return preview


def process_clip(
    audio_bytes: bytes,
    *,
    labeled: str | None = None,
    phrase_id: str | None = None,
    calibrate: bool = False,
) -> dict[str, Any]:
    features, snippet, words = extract_and_optional_transcribe(audio_bytes)
    mic_id, mic_label = _session_mic()
    features["mic_id"] = mic_id
    features["mic_label"] = mic_label
    compare_base, mic_ready, mic_label = _baseline_ready_for_mic(
        mic_id,
        mic_label,
        take_volume=float(features.get("volume") or 0.0),
    )
    result = classify_state(
        features,
        compare_base,
        st.session_state.thresholds,
        transcript=snippet,
        scenario="enroll" if labeled else "test",
        intensity_bias=load_intensity_bias(),
        recent_feedback=load_recent_feedback(),
    )
    if not mic_ready:
        result = apply_unready_mic_caution(result, mic_label)
    annotate_mic(result, label=mic_label, ready=mic_ready, mic_id=mic_id)
    series = extract_feature_timeseries(
        audio_bytes,
        baseline=compare_base,
    )
    stamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.trace.append(
        {
            "t": stamp,
            "rate_pct": result["deviations"]["rate_pct"],
            "pitch_pct": result["deviations"]["pitch_pct"],
            "volume_pct": result["deviations"]["volume_pct"],
            # Enrolled label wins the take's displayed state; keep model guess too.
            "state": labeled or result["state"],
            "states": [labeled] if labeled else list(result.get("states") or [result["state"]]),
            "predicted_state": result["state"],
            "predicted_states": list(result.get("states") or [result["state"]]),
            "labeled": labeled,
            "rate": features["rate"],
            "pitch": features["pitch"],
            "volume": features["volume"],
            "transcript": snippet or "",
            "words": words,
            "duration_s": features.get("duration_s"),
            "series_points": series.get("points") or [],
            "intensity_label": result.get("intensity_label"),
        }
    )
    st.session_state.trace = st.session_state.trace[-HISTORY_CHART_LIMIT:]

    extra: dict[str, Any] = {
        "words": words,
        "temperature": result.get("temperature"),
        "confidence": result.get("confidence"),
        "scenario": result.get("scenario"),
        "held_for_confidence": result.get("held_for_confidence"),
        "scores": result.get("scores"),
        "mic_label": mic_label,
        "mic_id": mic_id,
        "mic_ready": mic_ready,
        "word_indicators": result.get("word_indicators") or [],
        "intensity": result.get("intensity"),
        "intensity_score": result.get("intensity_score"),
        "intensity_label": result.get("intensity_label"),
        "intensity_note": result.get("intensity_note"),
        "directed_at_agent": result.get("directed_at_agent"),
        "agitation": result.get("agitation"),
    }
    if labeled:
        extra["intentional_label"] = True

    take_id = log_take(
        session_id=st.session_state.session_id,
        phase=st.session_state.phase,
        features=features,
        predicted_state=result["state"],
        expected_style=labeled,
        deviations=result["deviations"],
        transcript_snippet=snippet,
        phrase_id=phrase_id,
        cues=result.get("cues"),
        score=result.get("score"),
        threshold_version=get_threshold_version(),
        extra=extra,
    )

    notes: list[str] = []
    if (
        labeled
        and canonicalize_state(labeled) == "neutral"
        and st.session_state.baseline is not None
    ):
        learned = remember_mic_volume(st.session_state.baseline, features, mic_id, mic_label)
        st.session_state.baseline = learned
        save_baseline(
            learned,
            meta={
                "source": "mic_volume_normal",
                "mic_label": mic_label,
                "session_id": st.session_state.session_id,
            },
        )
        notes.append(f"learned volume baseline for {mic_label}")
    if calibrate and labeled and st.session_state.baseline is not None:
        new_th, nudge_notes = nudge_thresholds_from_label(
            st.session_state.thresholds,
            expected=labeled,
            predicted=result["state"],
            features=features,
            baseline=compare_base,
        )
        notes.extend(nudge_notes)
        st.session_state.thresholds = new_th
        save_thresholds(new_th, bump=True)
        log_take(
            session_id=st.session_state.session_id,
            phase=st.session_state.phase,
            source="intentional_nudge",
            features=features,
            predicted_state=result["state"],
            expected_style=labeled,
            deviations=result["deviations"],
            transcript_snippet=snippet,
            phrase_id=phrase_id,
            cues=result.get("cues"),
            score=result.get("score"),
            notes=notes,
            threshold_version=get_threshold_version(),
            extra={
                "prior_take_id": take_id,
                "event": "threshold_nudge",
                "intentional_label": True,
            },
        )

    st.session_state.live_preview = None
    st.session_state.live_preview_source = None
    st.session_state.live_snapshot_pending = False
    st.session_state.is_recording = False

    st.session_state.last_result = {
        "take_id": take_id,
        "features": features,
        "result": result,
        "transcript_snippet": snippet or "",
        "words": words,
        "labeled": labeled,
        "stamp": stamp,
        "calibration_notes": notes,
        "correction_applied": False,
        "corrected_state": None,
        "series_points": series.get("points") or [],
        "duration_s": series.get("duration_s") or features.get("duration_s") or 0.0,
    }
    return st.session_state.last_result


def _note_feedback_sample() -> None:
    """Count this feedback toward how settled this person's readings are."""
    baseline = st.session_state.get("baseline")
    if not isinstance(baseline, dict):
        return
    updated = dict(baseline)
    updated["feedback_samples"] = float(updated.get("feedback_samples") or 0.0) + 1.0
    st.session_state.baseline = updated
    save_baseline(
        updated,
        meta={
            "source": "feedback_calibration",
            "session_id": st.session_state.session_id,
        },
    )


def _remember_current_feedback(
    *,
    confirmed_state: str,
    kind: str,
    intensity: str | None = None,
    confirmed_states: list[str] | None = None,
) -> None:
    last = st.session_state.get("last_result") or {}
    result = last.get("result") or {}
    remember_feedback(
        {
            "take_id": last.get("take_id"),
            "kind": kind,
            "confirmed_state": confirmed_state,
            "confirmed_states": confirmed_states or [confirmed_state],
            "predicted_state": result.get("state"),
            "predicted_states": list(result.get("states") or [result.get("state")]),
            "lead_state": result.get("lead_state"),
            "held_for_confidence": result.get("held_for_confidence"),
            "held_lead": next(
                (
                    str(cue).replace("model lead was ", "")
                    for cue in (result.get("cues") or [])
                    if str(cue).startswith("model lead was ")
                ),
                None,
            ),
            "intensity": intensity or result.get("intensity"),
            "features": last.get("features") or {},
        }
    )


def apply_confirmed_reading() -> None:
    """Yes means the shown state was right, and that reading calibrates this person."""
    last = st.session_state.get("last_result")
    if not last or not last.get("features") or st.session_state.baseline is None:
        return
    result = last.get("result") or {}
    confirmed = canonicalize_state(str(result.get("state") or "neutral"))
    features = last["features"]
    notes: list[str] = ["confirmed reading used as calibration"]

    if confirmed == "neutral":
        blended = blend_baseline(st.session_state.baseline, features, weight=0.12)
        blended = remember_mic_volume(
            blended,
            features,
            features.get("mic_id"),
            features.get("mic_label"),
            weight=0.12,
        )
        st.session_state.baseline = blended
        notes.append("blended confirmed-neutral take into personal baseline")
        held_lead = next(
            (
                canonicalize_state(str(cue).replace("model lead was ", ""))
                for cue in (result.get("cues") or [])
                if str(cue).startswith("model lead was ")
            ),
            None,
        )
        if result.get("held_for_confidence") and held_lead and held_lead != "neutral":
            new_th, nudge_notes = nudge_thresholds_from_label(
                st.session_state.thresholds,
                expected="neutral",
                predicted=held_lead,
                features=features,
                baseline=baseline_for_mic(
                    blended,
                    features.get("mic_id"),
                    features.get("mic_label"),
                    take_volume=float(features.get("volume") or 0.0),
                )[0],
            )
            st.session_state.thresholds = new_th
            save_thresholds(new_th, bump=True)
            notes.append(f"confirmed neutral after the model held a {held_lead} lead")
            notes.extend(nudge_notes)
    else:
        new_th, nudge_notes = nudge_thresholds_from_label(
            st.session_state.thresholds,
            expected=confirmed,
            predicted=confirmed,
            features=features,
            baseline=baseline_for_mic(
                st.session_state.baseline,
                features.get("mic_id"),
                features.get("mic_label"),
                take_volume=float(features.get("volume") or 0.0),
            )[0],
        )
        # A confirmed match does not change thresholds; it still counts as calibration.
        notes.extend(nudge_notes)

    _note_feedback_sample()
    _remember_current_feedback(
        confirmed_state=confirmed,
        confirmed_states=states_from_result(result),
        kind="confirmed",
    )
    last["calibration_notes"] = notes
    last["feedback_calibrated"] = True
    st.session_state.last_result = last


def apply_take_correction(corrected_state: str | list[str]) -> None:
    """Tester says the last take was actually one state, or a mix of states."""
    last = st.session_state.get("last_result")
    if not last or not last.get("take_id") or not last.get("features"):
        return
    if st.session_state.baseline is None:
        return

    predicted = (last.get("result") or {}).get("state")
    features = last["features"]
    notes: list[str] = []
    baseline_updated = False
    corrected_states = normalize_states(corrected_state)
    corrected_state = corrected_states[0]

    if corrected_states == ["neutral"]:
        blended = blend_baseline(st.session_state.baseline, features)
        blended = remember_mic_volume(
            blended,
            features,
            features.get("mic_id"),
            features.get("mic_label"),
        )
        st.session_state.baseline = blended
        save_baseline(
            blended,
            meta={
                "source": "take_correction_normal",
                "prior_take_id": last["take_id"],
                "session_id": st.session_state.session_id,
                "mic_label": features.get("mic_label"),
            },
        )
        baseline_updated = True
        notes.append("blended corrected-neutral take into personal baseline")
        if features.get("mic_label"):
            notes.append(
                f"learned volume baseline for {features.get('mic_label')}"
            )
        # Soften false-positive sensitivity when we thought it wasn't neutral.
        if predicted and canonicalize_state(str(predicted)) != "neutral":
            new_th, nudge_notes = nudge_thresholds_from_label(
                st.session_state.thresholds,
                expected="neutral",
                predicted=predicted,
                features=features,
                baseline=baseline_for_mic(
                    blended,
                    features.get("mic_id"),
                    features.get("mic_label"),
                    take_volume=float(features.get("volume") or 0.0),
                )[0],
            )
            st.session_state.thresholds = new_th
            save_thresholds(new_th, bump=True)
            notes.extend(nudge_notes)
    else:
        heard = states_from_result(last.get("result") or {})
        for expected in corrected_states:
            if expected in heard:
                continue
            new_th, nudge_notes = nudge_thresholds_from_label(
                st.session_state.thresholds,
                expected=expected,
                predicted=predicted or "neutral",
                features=features,
                baseline=baseline_for_mic(
                    st.session_state.baseline,
                    features.get("mic_id"),
                    features.get("mic_label"),
                    take_volume=float(features.get("volume") or 0.0),
                )[0],
            )
            st.session_state.thresholds = new_th
            save_thresholds(new_th, bump=True)
            notes.extend(nudge_notes)

    update_take_correction(
        str(last["take_id"]),
        corrected_state=corrected_state,
        corrected_states=corrected_states,
        notes=notes,
        baseline_updated=baseline_updated,
    )
    last["correction_applied"] = True
    last["corrected_state"] = corrected_state
    last["corrected_states"] = corrected_states
    last["calibration_notes"] = notes
    result = dict(last.get("result") or {})
    if st.session_state.baseline is not None and last.get("features"):
        result.update(
            estimate_intensity(
                last["features"],
                st.session_state.baseline,
                state=corrected_state,
                transcript=last.get("transcript_snippet"),
                scores=result.get("scores") if isinstance(result.get("scores"), dict) else {},
                bias=load_intensity_bias(),
            )
        )
        last["result"] = result
    last["intensity_reviewed"] = False
    st.session_state.last_result = last
    _note_feedback_sample()
    _remember_current_feedback(confirmed_state=corrected_state, kind="corrected")


def apply_intensity_feedback(*, confirmed: bool, corrected: str | None = None) -> None:
    """Save whether the predicted level was right, and learn from a correction."""
    last = st.session_state.get("last_result")
    if not last or not last.get("take_id"):
        return
    result = last.get("result") or {}
    predicted = str(result.get("intensity") or "none")
    update_take_intensity(
        str(last["take_id"]),
        predicted=predicted,
        corrected=corrected,
        confirmed=confirmed,
    )
    if not confirmed and corrected and corrected != predicted:
        save_intensity_bias(
            nudge_intensity_bias(load_intensity_bias(), predicted, corrected)
        )
        result = dict(result)
        result["intensity"] = corrected
        result["intensity_label"] = (
            "mild agitation" if corrected == "low" and canonicalize_state(str(result.get("state") or "")) == "neutral" else (
                "settled" if corrected == "none" else corrected
            )
        )
        result["intensity_note"] = (
            "mild agitation" if result["intensity_label"] == "mild agitation" else None
        )
        last["result"] = result
        last["corrected_intensity"] = corrected
    last["intensity_reviewed"] = True
    last["intensity_confirmed"] = bool(confirmed)
    st.session_state.last_result = last
    result = last.get("result") or {}
    _remember_current_feedback(
        confirmed_state=canonicalize_state(
            str(last.get("corrected_state") or result.get("state") or "neutral")
        ),
        kind="intensity_confirmed" if confirmed else "intensity_corrected",
        intensity=corrected or predicted,
    )


def switch_profile() -> None:
    st.session_state.profile_id = None
    st.session_state.profile_name = None
    st.session_state.phase = "gate"
    st.session_state.hydrated = False
    st.session_state.baseline = None
    st.session_state.trace = []
    st.session_state.last_result = None
    st.session_state.pending_feedback = []
    st.session_state.view = "tester"
    st.session_state.is_recording = False
    st.session_state.live_preview = None
    st.session_state.live_preview_source = None
    st.session_state.live_snapshot_pending = False
    set_profile_context(None)


def start_re_enroll() -> None:
    pid = st.session_state.get("profile_id")
    if pid:
        clear_profile_baseline(str(pid))
        clear_baseline()
    st.session_state.baseline = None
    st.session_state.thresholds = default_thresholds()
    st.session_state.enrollment = empty_enrollment_state()
    st.session_state.trace = []
    st.session_state.last_result = None
    st.session_state.pending_feedback = []
    st.session_state.is_recording = False
    st.session_state.live_preview = None
    st.session_state.live_preview_source = None
    st.session_state.live_snapshot_pending = False
    st.session_state.phase = "enrollment"
    st.session_state.view = "tester"


def _set_work_mode(mode: str) -> None:
    if mode != st.session_state.get("work_mode"):
        st.session_state.live_preview = None
        st.session_state.live_preview_source = None
        st.session_state.is_recording = False
    st.session_state.work_mode = mode


def render_sidebar(*, record: str | None = None) -> None:
    with st.sidebar:
        name = st.session_state.get("profile_name") or "—"
        st.header(name)
        if st.session_state.phase == "enrollment":
            idx = st.session_state.enrollment.get("index", 0)
            st.caption(
                f"Phrase {min(idx + 1, phrase_count())} of {phrase_count()}"
            )

        if record and st.session_state.phase != "enrollment" and st.session_state.baseline is not None:
            if record == "Enroll":
                state = st.session_state.get("enroll_state")
                if state:
                    data = capture_audio_clip(
                        key=f"enroll_mode_mic_{state}",
                        start_label="Start recording",
                        stop_hint=(
                            f"Speak in a {state} voice — press Stop recording when finished"
                        ),
                    )
                    if data is not None:
                        st.session_state.pending_enroll_clip = data
            elif record == "Test":
                data = capture_audio_clip(
                    key="test_mode_mic",
                    start_label="Start recording",
                    stop_hint="Speak, then press Stop recording",
                )
                if data is not None:
                    st.session_state.pending_test_clip = data

            render_take_history()

        from store import hosted_mode

        if st.button(
            "Sign out" if hosted_mode() else "Switch profile",
            icon=":material/logout:" if hosted_mode() else ":material/group:",
            width="stretch",
        ):
            switch_profile()
            st.session_state.signed_in_name = None
            st.rerun()

        settings = st.expander("Settings", on_change="rerun")
        if settings.open:
            with settings:
                st.caption(f"Profile · {st.session_state.get('profile_id')}")
                phase_labels = {
                    "enrollment": "First-run baseline",
                    "live": st.session_state.get("work_mode") or "Test",
                }
                st.caption(
                    f"Phase: {phase_labels.get(st.session_state.phase, st.session_state.phase)}"
                )
                ok, backend = whisper_available()
                st.session_state.transcribe_enabled = st.toggle(
                    "Transcribe with Whisper",
                    value=st.session_state.transcribe_enabled and ok,
                    disabled=not ok,
                    help=f"Backend: {backend}" if ok else "Install faster-whisper first.",
                )
                if ok:
                    st.session_state.whisper_model_size = st.selectbox(
                        "Whisper model",
                        ["tiny", "base", "small"],
                        index=["tiny", "base", "small"].index(
                            st.session_state.whisper_model_size
                            if st.session_state.whisper_model_size
                            in ("tiny", "base", "small")
                            else "base"
                        ),
                    )
                st.caption(f"Takes logged: {len(load_history())}")
                if st.button(
                    "Re-enroll baseline",
                    icon=":material/restart_alt:",
                    width="stretch",
                    help="Clears this profile’s baseline and walks first-run enrollment again.",
                ):
                    start_re_enroll()
                    st.rerun()

        render_admin_gate_controls()
        if st.session_state.get("admin_unlocked"):
            view = st.segmented_control(
                "View",
                options=["tester", "admin"],
                default=st.session_state.get("view") or "tester",
                key="view_toggle",
            )
            if view:
                st.session_state.view = view


def _consume_live_snapshot_if_pending() -> None:
    """Turn a CCv2 trailing-window WAV into live monitor metrics while recording."""
    if not st.session_state.get("live_snapshot_pending"):
        return
    audio = st.session_state.get("live_snapshot_bytes")
    st.session_state.live_snapshot_pending = False
    if not audio or not st.session_state.get("is_recording"):
        return
    if st.session_state.baseline is None:
        return
    try:
        process_live_snapshot(audio)
    except Exception:
        # Live preview is best-effort — never block Stop recording.
        pass


@st.fragment(run_every=timedelta(seconds=1))
def render_live_monitor_fragment() -> None:
    """Refresh badge/metrics/chart ~1 Hz while a recording may be in progress."""
    _consume_live_snapshot_if_pending()
    render_monitor(live_preview=st.session_state.get("live_preview"))


def _render_new_mic_note() -> None:
    """Ask for a neutral sample when this microphone has no volume baseline yet."""
    last = st.session_state.get("last_result") or {}
    result = last.get("result") if isinstance(last, dict) else None
    preview = st.session_state.get("live_preview") or {}
    source = None
    if isinstance(result, dict) and result.get("mic_ready") is False:
        source = result
    elif isinstance(preview, dict):
        preview_result = preview.get("result")
        if isinstance(preview_result, dict) and preview_result.get("mic_ready") is False:
            source = preview_result
    if not source:
        return
    label = source.get("mic_label") or "this microphone"
    st.info(
        f"Record a neutral take on {label} to finish its volume baseline.",
        icon=":material/mic:",
    )


def _shown_transcript(last: dict[str, Any] | None) -> str:
    """Full take wording for the caption. Captions wrap, so the text can stay complete."""
    if not last:
        return ""
    return fullest_transcript(
        last.get("transcript_snippet") or "",
        list(last.get("words") or []),
    )


def _format_state_label(state: str) -> str:
    return display_state_label(state)


def render_enroll_state_pills() -> str | None:
    """
    Equal-size state tags in a fixed grid.

    Always render a full row of columns so the last row
    stays the same width as every other pill — never half-row stretch.
    """
    # Fixed cells + wrap so longer family labels (Frustrated, Fatigued) match.
    st.html(
        """
<style>
div[class*="st-key-enroll_pill_"] button {
  min-height: 2.85rem;
  white-space: normal;
  font-size: 0.82rem;
  line-height: 1.15;
  padding: 0.35rem 0.3rem;
}
</style>
"""
    )
    st.markdown("**States to enroll**")
    states = list(DESIGN_STATES)
    current = st.session_state.get("enroll_state")
    if current:
        current = canonicalize_state(str(current))
        if current not in DESIGN_STATES:
            current = None
        st.session_state.enroll_state = current
    picked: str | None = None

    for row_start in range(0, len(states), ENROLL_PILL_COLS):
        chunk = states[row_start : row_start + ENROLL_PILL_COLS]
        cols = st.columns(ENROLL_PILL_COLS, gap="small")
        for i, col in enumerate(cols):
            with col:
                if i >= len(chunk):
                    st.empty()
                    continue
                state = chunk[i]
                label = _format_state_label(state)
                is_on = current == state
                if st.button(
                    label,
                    key=f"enroll_pill_{state}",
                    type="primary" if is_on else "secondary",
                    width="stretch",
                    help=f"Enroll a take as {label.lower()}",
                ):
                    picked = state

    if picked is not None:
        st.session_state.enroll_state = (
            None if picked == current else picked
        )
        st.rerun()
    return st.session_state.get("enroll_state")


def render_enroll_mode() -> None:
    """Calibrate by intentionally recording labeled states — not a blind test."""
    st.subheader("Enroll a state", anchor=False)
    with st.expander("About enroll", on_change="rerun") as about:
        if about.open:
            st.caption(
                "Tap a state, then record a take that sounds like it. "
                "This enrolls the take as that label."
            )

    state = render_enroll_state_pills()
    if not state:
        st.info(
            "Pick a state above, then Start recording.",
            icon=":material/touch_app:",
        )
        render_live_monitor_fragment()
        return

    notes = ENROLL_NOTES.get(state) or {
        "sounds_like": f"A clearly {_format_state_label(state).lower()} voice.",
        "aim_for": f"Sound {_format_state_label(state).lower()} on purpose.",
    }

    st.markdown(f"# Speak: {_format_state_label(state)}")
    with st.expander("How this state sounds", on_change="rerun") as how:
        if how.open:
            st.write(notes["sounds_like"])
            st.write(notes["aim_for"])

    data = st.session_state.pop("pending_enroll_clip", None)
    _render_new_mic_note()
    _consume_live_snapshot_if_pending()

    if data is not None:
        with st.spinner(f"Enrolling as {state}…"):
            # Label wins: calibrate against the tapped state; no "was that right?"
            # prompt — Scott already said what this take is.
            process_clip(data, labeled=state, calibrate=True)
        st.rerun()

    render_live_monitor_fragment()

    last = st.session_state.last_result
    if last and last.get("labeled"):
        enrolled_key = canonicalize_state(str(last["labeled"]))
        enrolled = _format_state_label(enrolled_key)
        predicted = (last.get("result") or {}).get("state")
        if predicted:
            predicted = canonicalize_state(str(predicted))
        st.success(
            f"**Enrolled as: {enrolled}** — this take is stored and calibrated "
            f"as {enrolled.lower()}.",
            icon=":material/school:",
        )
        if predicted and str(predicted) != enrolled_key:
            st.caption(
                f"Model would have said: **{_format_state_label(str(predicted))}** "
                "(debug only — not what was enrolled)."
            )
        elif predicted:
            st.caption(
                f"Model agreed: **{_format_state_label(str(predicted))}**."
            )
    shown = _shown_transcript(last)
    if shown:
        st.caption(f"Words: “{shown}”")


def render_test_mode() -> None:
    """Blind soundbite — see the model’s prediction. Correction lives here."""
    data = st.session_state.pop("pending_test_clip", None)
    _render_new_mic_note()
    _consume_live_snapshot_if_pending()

    if data is not None:
        with st.spinner("Scoring…"):
            process_clip(data, labeled=None, calibrate=False)
        st.rerun()

    last = st.session_state.last_result
    if last and last.get("result") and not last.get("labeled"):
        predicted = canonicalize_state(str(last["result"].get("state", "?")))
        level = str((last["result"] or {}).get("intensity_label") or "")
        heard = display_states_label(states_from_result(last.get("result") or {}))
        if level:
            heard = f"{heard} · {level}"
        st.markdown(f"### Heard: {heard}")
        if (last["result"] or {}).get("directed_at_agent"):
            st.caption("Aimed at the agent")
    shown = _shown_transcript(last) if last and not last.get("labeled") else ""
    if shown:
        st.caption(f"“{shown}”")

    # Feedback comes first after a take, before charts and debug detail.
    if last and not last.get("labeled"):
        render_take_feedback_question(
            apply_correction=apply_take_correction,
            apply_intensity=apply_intensity_feedback,
            apply_confirmation=apply_confirmed_reading,
        )

    render_live_monitor_fragment()


def _needs_baseline() -> bool:
    return st.session_state.phase == "enrollment" or st.session_state.baseline is None


def _show_admin() -> bool:
    return bool(
        st.session_state.get("admin_unlocked") and st.session_state.get("view") == "admin"
    )


def render_page_nav() -> None:
    """Page links in the main column, so Get started, Enroll, and Test stay visible."""
    links = (
        ("get_started", "Get started", ":material/menu_book:"),
        ("enroll", "Enroll", ":material/school:"),
        ("test", "Test", ":material/graphic_eq:"),
    )
    row = st.container(horizontal=True)
    with row:
        for key, label, icon in links:
            page = _PAGES.get(key)
            if page is not None:
                st.page_link(page, label=label, icon=icon)


def render_get_started() -> None:
    """Short tutorial for a friend who is testing this profile."""
    st.title("Get started", anchor=False)
    st.write(
        "This app listens to a short recording and compares it with your own voice. "
        "Use Get started, Enroll, and Test in this order."
    )
    st.markdown("**1. Record your baseline**")
    st.write(
        "The first time, read the short lines that appear below. "
        "Speak in your everyday voice unless a line asks for a style. "
        "Those takes become the baseline for this profile."
    )
    st.markdown("**2. Enroll a state**")
    st.write(
        "Open Enroll, tap a state, then record a take that sounds like that state. "
        "The take is saved as the state you tapped."
    )
    st.markdown("**3. Test a sentence**")
    st.write(
        "Open Test and say a sentence the way you normally would. "
        "Afterward, say whether the reading and the level were right. "
        "That feedback adjusts later readings for you."
    )
    st.caption(
        "Stay on the same microphone when you can. "
        "A new microphone asks for one neutral take before its volume counts fully."
    )

    if _needs_baseline():
        st.info(
            "Record the baseline lines below before you enroll or test.",
            icon=":material/record_voice_over:",
        )
        render_enrollment_wizard(
            extract_and_optional_transcribe=extract_and_optional_transcribe,
        )
        return

    st.success("Your baseline is ready.", icon=":material/check_circle:")
    links = st.container(horizontal=True)
    with links:
        if _PAGES.get("enroll") is not None:
            st.page_link(_PAGES["enroll"], label="Go to enroll", icon=":material/school:")
        if _PAGES.get("test") is not None:
            st.page_link(_PAGES["test"], label="Go to test", icon=":material/graphic_eq:")


def _baseline_gate(next_step: str) -> bool:
    if not _needs_baseline():
        return False
    st.info(
        f"Finish the baseline on Get started before you {next_step}.",
        icon=":material/record_voice_over:",
    )
    if _PAGES.get("get_started") is not None:
        st.page_link(
            _PAGES["get_started"],
            label="Go to get started",
            icon=":material/menu_book:",
        )
    return True


def get_started_page() -> None:
    pending = st.session_state.pop("gate_page", None)
    if pending == "Enroll" and _PAGES.get("enroll") is not None:
        st.switch_page(_PAGES["enroll"])
    if pending == "Test" and _PAGES.get("test") is not None:
        st.switch_page(_PAGES["test"])
    render_sidebar()
    if _show_admin():
        st.title("Wingman Voice Lab", anchor=False)
        render_admin_view()
        return
    render_page_nav()
    render_get_started()
    render_feedback_prompt()


def enroll_page() -> None:
    _set_work_mode("Enroll")
    render_sidebar(record="Enroll")
    if _show_admin():
        st.title("Wingman Voice Lab", anchor=False)
        render_admin_view()
        return
    render_page_nav()
    st.title("Enroll", anchor=False)
    if _baseline_gate("enroll a state"):
        return
    render_enroll_mode()
    render_feedback_prompt()


def test_page() -> None:
    _set_work_mode("Test")
    render_sidebar(record="Test")
    if _show_admin():
        st.title("Wingman Voice Lab", anchor=False)
        render_admin_view()
        return
    render_page_nav()
    st.title("Test", anchor=False)
    if _baseline_gate("test a sentence"):
        return
    render_test_mode()
    render_feedback_prompt()


_PAGES: dict[str, Any] = {}


def run_tester_navigation() -> None:
    get_started = st.Page(
        get_started_page,
        title="Get started",
        icon=":material/menu_book:",
        url_path="get-started",
        default=True,
        help=(
            "How to use this profile: record a baseline, enroll a state, "
            "then test a sentence and say whether the reading was right."
        ),
    )
    enroll = st.Page(
        enroll_page,
        title="Enroll",
        icon=":material/school:",
        url_path="enroll",
        help=(
            "Teach a state on purpose. Tap a state, then record a take that sounds like it."
        ),
    )
    test = st.Page(
        test_page,
        title="Test",
        icon=":material/graphic_eq:",
        url_path="test",
        help=(
            "Record a sentence and see the reading. Say whether the state and the level were right."
        ),
    )
    _PAGES["get_started"] = get_started
    _PAGES["enroll"] = enroll
    _PAGES["test"] = test
    page = st.navigation(
        [get_started, enroll, test],
        position="top",
    )
    page.run()


# --- App ---
init_state()

# Profile gate: no profile selected
if not st.session_state.get("profile_id"):
    # Minimal chrome — admin still reachable for multi-profile insights
    with st.sidebar:
        render_admin_gate_controls()
        if st.session_state.get("admin_unlocked"):
            view = st.segmented_control(
                "View",
                options=["tester", "admin"],
                default=st.session_state.get("view") or "tester",
                key="gate_view_toggle",
            )
            if view:
                st.session_state.view = view
    if _show_admin():
        render_admin_view()
    else:
        render_profile_gate()
else:
    run_tester_navigation()
