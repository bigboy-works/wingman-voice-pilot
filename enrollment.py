"""
Classic voice-enrollment protocol — edit phrases here.

Like speech-recognition training software: read scripted lines aloud.
Most phrases are neutral (personal baseline); 1–2 use an instructed style
for early calibration contrast.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import streamlit as st

from feedback_ui import queue_feedback
from persistence import (
    get_threshold_version,
    load_recent_feedback,
    log_take,
    save_baseline,
    save_thresholds,
)
from record_controls import capture_audio_clip
from state_classifier import (
    classify_state,
    default_thresholds,
    nudge_thresholds_from_label,
)
from mic_volume import (
    annotate_mic,
    apply_unready_mic_caution,
    baseline_for_mic,
    seed_mic_volumes,
)
from voice_features import average_features

# ---------------------------------------------------------------------------
# Editable enrollment script — humans change wording here.
# style: "normal" feeds baseline; other styles feed calibration contrast.
# ---------------------------------------------------------------------------
ENROLLMENT_PHRASES: list[dict[str, str]] = [
    {
        "id": "phrase_1",
        "style": "normal",
        "delivery": "Neutral · everyday pace",
        "title": "Everyday pace",
        "script": (
            "The morning light came through the window as I poured a cup of coffee "
            "and checked the calendar for the day."
        ),
        "coach": "Speak naturally — your usual pace, pitch, and volume. No acting.",
    },
    {
        "id": "phrase_2",
        "style": "normal",
        "delivery": "Neutral · everyday pace",
        "title": "Neutral narration",
        "script": (
            "I walked to the corner store, picked up a loaf of bread, and waved "
            "to a neighbor who was watering the garden."
        ),
        "coach": "Keep reading in a calm, conversational voice.",
    },
    {
        "id": "phrase_3",
        "style": "normal",
        "delivery": "Neutral · everyday pace",
        "title": "Steady read",
        "script": (
            "Later I answered a few emails, scheduled a call for Thursday, and "
            "wrote a short note about what still needed attention."
        ),
        "coach": "Same everyday voice — no performance, just clear speech.",
    },
    {
        "id": "phrase_4",
        "style": "frustrated",
        "delivery": "Frustrated",
        "title": "Frustrated take",
        "script": (
            "I already explained this twice, and it still is not working the way "
            "it was supposed to — this is wasting the whole afternoon."
        ),
        "coach": (
            "Before you press Start: sound frustrated — clipped pace, a bit louder, "
            "pitch that rises or tightens. Not shouting — clearly annoyed."
        ),
    },
    {
        "id": "phrase_5",
        "style": "rushed",
        "delivery": "Rushed / impatient",
        "title": "Rushed take",
        "script": (
            "I need that update before the meeting starts, so please send it now "
            "and call me as soon as you have the numbers."
        ),
        "coach": (
            "Before you press Start: sound rushed or impatient — faster pace, "
            "urgency, slightly elevated volume."
        ),
    },
]

MIN_NORMAL_FOR_BASELINE = 2

# Styles that were labeled up front and may ask post-take feedback.
FEEDBACK_STYLES = frozenset({"frustrated", "rushed"})


def phrase_count() -> int:
    return len(ENROLLMENT_PHRASES)


def get_phrase(index: int) -> dict[str, str] | None:
    if index < 0 or index >= len(ENROLLMENT_PHRASES):
        return None
    return ENROLLMENT_PHRASES[index]


def empty_enrollment_state() -> dict[str, Any]:
    return {
        "index": 0,
        "takes": [],  # one entry per completed/skipped phrase slot
        "attempt": 0,  # bumps recorder key on retry
    }


def normal_feature_samples(takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        t["features"]
        for t in takes
        if t.get("status") == "recorded"
        and t.get("style") == "normal"
        and t.get("features")
    ]


def contrast_takes(takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        t
        for t in takes
        if t.get("status") == "recorded"
        and t.get("style") not in (None, "normal")
        and t.get("features")
    ]


def can_finish_enrollment(takes: list[dict[str, Any]], index: int) -> bool:
    """True when the wizard index is past the last phrase and baseline is viable."""
    return index >= phrase_count() and len(normal_feature_samples(takes)) >= MIN_NORMAL_FOR_BASELINE


def finish_enrollment(
    takes: list[dict[str, Any]],
    thresholds: dict[str, float] | None = None,
    *,
    session_id: str,
) -> dict[str, Any]:
    """
    Lock baseline from normal phrases; nudge thresholds from contrast takes.

    Returns baseline, updated thresholds, and summary notes.
    """
    normals = normal_feature_samples(takes)
    if len(normals) < MIN_NORMAL_FOR_BASELINE:
        raise ValueError(
            f"Need at least {MIN_NORMAL_FOR_BASELINE} normal enrollment takes "
            "to lock a baseline."
        )

    baseline = average_features(normals)
    baseline = seed_mic_volumes(baseline, normals)
    th = deepcopy(thresholds or default_thresholds())
    notes: list[str] = [
        f"Baseline from {len(normals)} normal enrollment phrase(s)",
    ]

    for take in contrast_takes(takes):
        # Predictions + feedback already captured during the wizard when possible.
        # Still nudge thresholds from the locked baseline at finish.
        expected = str(take["style"])
        feats = take["features"]
        compare_base, mic_ready, mic_label = baseline_for_mic(
            baseline,
            feats.get("mic_id"),
            feats.get("mic_label"),
            take_volume=float(feats.get("volume") or 0.0),
        )
        result = classify_state(
            feats,
            compare_base,
            th,
            transcript=take.get("transcript_snippet"),
            scenario="enrollment",
            recent_feedback=load_recent_feedback(),
        )
        if not mic_ready:
            result = apply_unready_mic_caution(result, mic_label)
        annotate_mic(
            result,
            label=mic_label,
            ready=mic_ready,
            mic_id=feats.get("mic_id"),
        )
        predicted = result["state"]
        th, nudge_notes = nudge_thresholds_from_label(
            th,
            expected=expected,
            predicted=predicted,
            features=take["features"],
            baseline=compare_base,
        )
        notes.extend(nudge_notes)
        # Telemetry row for the nudge event (links prior take_id when present).
        log_take(
            session_id=session_id,
            phase="enrollment",
            source="enrollment_nudge",
            features=take["features"],
            predicted_state=predicted,
            expected_style=expected,
            deviations=result["deviations"],
            transcript_snippet=take.get("transcript_snippet"),
            phrase_id=take.get("phrase_id"),
            cues=result.get("cues"),
            score=result.get("score"),
            notes=nudge_notes,
            threshold_version=get_threshold_version() + 1,
            extra={"prior_take_id": take.get("take_id"), "event": "threshold_nudge"},
        )

    save_baseline(
        baseline,
        meta={
            "source": "enrollment_wizard",
            "normal_takes": len(normals),
            "contrast_takes": len(contrast_takes(takes)),
            "phrase_count": phrase_count(),
            "session_id": session_id,
        },
    )
    save_thresholds(th, bump=True)

    return {
        "baseline": baseline,
        "thresholds": th,
        "notes": notes,
        "normal_count": len(normals),
        "contrast_count": len(contrast_takes(takes)),
    }


def _session_id() -> str:
    return str(st.session_state.get("session_id") or "sess_unknown")


def render_enrollment_wizard(
    *,
    extract_and_optional_transcribe: Callable[
        [bytes],
        tuple[dict[str, Any], str | None, list[dict[str, Any]]],
    ],
) -> None:
    """
    Guided Phrase N of 5 enrollment UI.

    `extract_and_optional_transcribe(audio_bytes) -> (features, snippet, words)`
    is provided by the app so Whisper stays wired in one place.
    """
    enroll = st.session_state.enrollment
    idx = int(enroll["index"])
    total = phrase_count()

    st.subheader("Voice enrollment", anchor=False)
    st.caption(
        "First you’ll record a few **neutral** lines to build your personal "
        "baseline. Later lines ask for a specific style (frustrated, rushed) — "
        "that style is shown in large type before you record."
    )

    # Already past the end: finish if possible.
    if idx >= total:
        normals = normal_feature_samples(enroll["takes"])
        if len(normals) < MIN_NORMAL_FOR_BASELINE:
            st.error(
                f"Not enough neutral takes ({len(normals)}). "
                f"Need at least {MIN_NORMAL_FOR_BASELINE}. Re-run enrollment "
                "and record the everyday phrases.",
                icon=":material/error:",
            )
            if st.button(
                "Restart enrollment",
                icon=":material/restart_alt:",
                type="primary",
            ):
                st.session_state.enrollment = empty_enrollment_state()
                st.rerun()
            return

        with st.spinner("Locking baseline and applying contrast calibration…"):
            outcome = finish_enrollment(
                enroll["takes"],
                st.session_state.thresholds,
                session_id=_session_id(),
            )
        st.session_state.baseline = outcome["baseline"]
        st.session_state.thresholds = outcome["thresholds"]
        st.session_state.phase = "live"
        st.session_state.work_mode = "Test"
        st.session_state.enroll_state = None
        st.session_state.trace = []
        st.session_state.last_result = None
        st.success(
            f"Baseline locked from {outcome['normal_count']} neutral phrase(s). "
            "Next: choose **Enroll** to teach states, or **Test** for a soundbite.",
            icon=":material/verified:",
        )
        st.rerun()
        return

    phrase = get_phrase(idx)
    assert phrase is not None
    step = idx + 1
    style = phrase["style"]
    delivery = phrase.get("delivery") or style
    is_neutral = style == "normal"

    st.progress(
        idx / total,
        text=(
            f"Phrase {step} of {total} · "
            + ("neutral baseline sample" if is_neutral else f"styled take: {delivery}")
        ),
    )

    # Hero-level delivery cue — must be unmistakable before Start recording.
    if is_neutral:
        st.markdown(f"# Speak: {delivery}")
        st.badge(
            "Builds your personal baseline",
            icon=":material/record_voice_over:",
            color="green",
        )
    else:
        st.markdown(f"# Speak: {delivery}")
        st.badge(
            "Not a baseline sample — match this style on purpose",
            icon=":material/theater_comedy:",
            color="orange",
        )

    st.markdown(f"**How to deliver it:** {phrase['coach']}")

    with st.container(border=True):
        st.markdown(f"**Read this aloud — in a {delivery.lower()} voice**")
        st.markdown(f"## {phrase['script']}")

    with st.container(horizontal=True, vertical_alignment="center"):
        retry = st.button("Retry", icon=":material/replay:", key=f"enroll_retry_{idx}")
        skip = st.button(
            "Skip phrase",
            icon=":material/skip_next:",
            key=f"enroll_skip_{idx}",
        )

    if retry:
        enroll["attempt"] = int(enroll["attempt"]) + 1
        st.session_state.pop(f"_rec_armed_enroll_mic_{idx}_{enroll['attempt'] - 1}", None)
        st.rerun()

    if skip:
        take_id = log_take(
            session_id=_session_id(),
            phase="enrollment",
            expected_style=style if style != "normal" else None,
            phrase_id=phrase["id"],
            phrase_index=step,
            status="skipped",
            notes=[f"enrollment skipped: phrase {step} ({style})"],
        )
        enroll["takes"].append(
            {
                "phrase_id": phrase["id"],
                "style": style,
                "status": "skipped",
                "features": None,
                "take_id": take_id,
            }
        )
        enroll["index"] = idx + 1
        enroll["attempt"] = 0
        st.rerun()

    stop_hint = (
        f"Speak in a {delivery.lower()} voice — press Stop recording when finished"
    )
    data = capture_audio_clip(
        key=f"enroll_mic_{idx}_{enroll['attempt']}",
        start_label="Start recording",
        stop_hint=stop_hint,
    )
    if data is not None:
        with st.spinner("Capturing acoustic features…"):
            features, snippet, _words = extract_and_optional_transcribe(data)
        features["mic_id"] = str(st.session_state.get("last_clip_mic_id") or "")
        features["mic_label"] = str(
            st.session_state.get("last_clip_mic_label") or "Unknown microphone"
        )

        predicted = None
        predicted_states: list[str] = []
        deviations = None
        cues = None
        score = None
        normals_so_far = normal_feature_samples(enroll["takes"])
        # Only classify styled takes that were labeled up front.
        if style in FEEDBACK_STYLES and len(normals_so_far) >= MIN_NORMAL_FOR_BASELINE:
            provisional = average_features(normals_so_far)
            provisional = seed_mic_volumes(provisional, normals_so_far)
            compare_base, mic_ready, mic_label = baseline_for_mic(
                provisional,
                features.get("mic_id"),
                features.get("mic_label"),
                take_volume=float(features.get("volume") or 0.0),
            )
            result = classify_state(
                features,
                compare_base,
                st.session_state.thresholds,
                transcript=snippet,
                scenario="enrollment",
                recent_feedback=load_recent_feedback(),
            )
            if not mic_ready:
                result = apply_unready_mic_caution(result, mic_label)
            annotate_mic(
                result,
                label=mic_label,
                ready=mic_ready,
                mic_id=features.get("mic_id"),
            )
            predicted = result["state"]
            predicted_states = list(result.get("states") or [predicted])
            deviations = result["deviations"]
            cues = result.get("cues")
            score = result.get("score")

        take_id = log_take(
            session_id=_session_id(),
            phase="enrollment",
            features=features,
            predicted_state=predicted,
            # Neutrals are baseline samples — not "expected frustrated".
            expected_style=style if style != "normal" else "normal",
            deviations=deviations,
            transcript_snippet=snippet,
            phrase_id=phrase["id"],
            phrase_index=step,
            status="recorded",
            cues=cues,
            score=score,
            notes=[
                f"enrollment recorded: phrase {step} "
                f"(delivery={delivery}, style={style})"
            ],
            extra={
                "delivery_label": delivery,
                "style_prelabeled": True,
                "predicted_states": predicted_states,
            },
        )
        enroll["takes"].append(
            {
                "phrase_id": phrase["id"],
                "style": style,
                "delivery": delivery,
                "status": "recorded",
                "features": features,
                "transcript_snippet": snippet,
                "take_id": take_id,
                "predicted": predicted,
            }
        )
        # Feedback only when the line was labeled a contrast style up front.
        if predicted and style in FEEDBACK_STYLES:
            queue_feedback(
                {
                    "take_id": take_id,
                    "expected": style,
                    "predicted": predicted,
                    "delivery": delivery,
                    "title": f"You were asked to sound {delivery.lower()}",
                    "style_prelabeled": True,
                }
            )
        enroll["index"] = idx + 1
        enroll["attempt"] = 0
        st.rerun()

    done = sum(1 for t in enroll["takes"] if t.get("status") == "recorded")
    skipped = sum(1 for t in enroll["takes"] if t.get("status") == "skipped")
    st.caption(f"Recorded {done} · skipped {skipped} · remaining {total - idx}")
