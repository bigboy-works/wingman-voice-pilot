"""Feedback + correction prompts after takes."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from persistence import update_take_feedback
from state_classifier import (
    DESIGN_STATES,
    INTENSITY_LEVELS,
    canonicalize_state,
    display_state_label,
    display_states_label,
    normalize_states,
    states_from_result,
)


def queue_feedback(item: dict[str, Any]) -> None:
    """
    Push a pending feedback item.

    Required: take_id, expected, predicted.
    Optional: title, delivery, style_prelabeled (must be True to show).
    """
    # Never prompt unless the style was clearly labeled before recording.
    if not item.get("style_prelabeled", False):
        return
    pending = list(st.session_state.get("pending_feedback") or [])
    # Avoid duplicate prompts for the same take.
    if any(p.get("take_id") == item.get("take_id") for p in pending):
        return
    pending.append(item)
    st.session_state.pending_feedback = pending


def render_feedback_prompt() -> None:
    """
    Compact Yes / No / Skip after a pre-labeled styled take.

    Copy reminds the tester what they were asked to sound like — not
    "was this a frustrated baseline?"
    """
    pending: list[dict[str, Any]] = list(st.session_state.get("pending_feedback") or [])
    # Drop any stale items that were queued without a pre-label.
    pending = [p for p in pending if p.get("style_prelabeled")]
    st.session_state.pending_feedback = pending
    if not pending:
        return

    item = pending[0]
    expected = item.get("expected") or "?"
    predicted = item.get("predicted") or "?"
    delivery = item.get("delivery") or expected
    title = item.get("title") or f"You were asked to sound {delivery}"

    with st.container(border=True):
        st.markdown(f"**Did we hear that right?** · {title}")
        st.caption(
            f"Instructed style: **{delivery}** · we classified: **{predicted}**"
        )
        with st.container(horizontal=True, vertical_alignment="center"):
            yes = st.button(
                "Yes",
                icon=":material/thumb_up:",
                key=f"fb_yes_{item.get('take_id')}",
                type="primary",
            )
            no = st.button(
                "No",
                icon=":material/thumb_down:",
                key=f"fb_no_{item.get('take_id')}",
            )
            skip = st.button(
                "Skip",
                icon=":material/skip_next:",
                key=f"fb_skip_{item.get('take_id')}",
            )

    feedback: str | None = None
    if yes:
        feedback = "correct"
    elif no:
        feedback = "incorrect"
    elif skip:
        feedback = "skipped"

    if feedback:
        take_id = item.get("take_id")
        if take_id:
            update_take_feedback(str(take_id), feedback)
        st.session_state.pending_feedback = pending[1:]
        st.rerun()


def render_intensity_question(
    *,
    apply_intensity: Callable[..., None] | None,
) -> None:
    """
    After the state is settled, ask whether the level was right.

    Optional: the tester can leave the predicted level as it is.
    """
    if apply_intensity is None:
        return
    last = st.session_state.get("last_result")
    if not last or not last.get("take_id"):
        return
    if last.get("intensity_reviewed"):
        corrected = last.get("corrected_intensity")
        if corrected:
            st.success(
                f"Level saved as **{corrected}**.",
                icon=":material/verified:",
            )
        else:
            st.success(
                "Level saved: that intensity was right.",
                icon=":material/verified:",
            )
        return
    if st.session_state.get("is_recording"):
        return

    result = last.get("result") or {}
    take_id = str(last["take_id"])
    label = str(result.get("intensity_label") or result.get("intensity") or "settled")
    with st.container(border=True):
        st.markdown(f"**Was the level right?** · {label}")
        st.caption("The state can be right while the level is too high or too low.")
        with st.container(horizontal=True, vertical_alignment="center"):
            yes = st.button(
                "Yes, that level",
                icon=":material/thumb_up:",
                type="primary",
                key=f"level_yes_{take_id}",
                width="stretch",
            )
            no = st.button(
                "The level was different",
                icon=":material/tune:",
                key=f"level_no_{take_id}",
                width="stretch",
            )
            skip = st.button(
                "Skip level",
                icon=":material/skip_next:",
                key=f"level_skip_{take_id}",
                width="stretch",
            )
        if last.get("intensity_rejected") or no:
            choice = st.segmented_control(
                "The level was actually",
                options=list(INTENSITY_LEVELS),
                format_func=lambda value: "settled" if value == "none" else str(value),
                key=f"level_choice_{take_id}",
            )
            save = st.button(
                "Save level",
                icon=":material/check:",
                type="primary",
                key=f"level_save_{take_id}",
            )
            if save and choice:
                apply_intensity(confirmed=False, corrected=str(choice))
                st.rerun()
    if yes:
        apply_intensity(confirmed=True)
        st.rerun()
    elif skip:
        last["intensity_reviewed"] = True
        last["intensity_confirmed"] = False
        st.rerun()
    elif no:
        last["intensity_rejected"] = True
        st.rerun()


def render_take_feedback_question(
    *,
    apply_correction: Callable[[str], None],
    apply_intensity: Callable[..., None] | None = None,
    apply_confirmation: Callable[[], None] | None = None,
) -> None:
    """Ask whether the predicted state was right, then take the correction."""
    last = st.session_state.get("last_result")
    if not last or not last.get("take_id"):
        return
    if last.get("correction_applied"):
        render_take_correction(
            apply_correction=apply_correction,
            apply_intensity=apply_intensity,
        )
        return
    if last.get("feedback_confirmed"):
        st.success(
            "Feedback saved: that reading was right, and it was used to calibrate.",
            icon=":material/verified:",
        )
        render_intensity_question(apply_intensity=apply_intensity)
        return
    if st.session_state.get("is_recording"):
        return
    if last.get("feedback_rejected"):
        render_take_correction(
            apply_correction=apply_correction,
            apply_intensity=apply_intensity,
        )
        return

    predicted = canonicalize_state(
        str((last.get("result") or {}).get("state") or "neutral")
    )
    take_id = str(last["take_id"])
    heard = display_states_label(states_from_result(last.get("result") or {}))
    level = str((last.get("result") or {}).get("intensity_label") or "")
    heading = f"{heard} · {level}" if level else heard
    with st.container(border=True):
        st.markdown(f"**Did I hear that right?** · {heading}")
        with st.container(horizontal=True, vertical_alignment="center"):
            yes = st.button(
                "Yes",
                icon=":material/thumb_up:",
                type="primary",
                key=f"heard_yes_{take_id}",
                width="stretch",
            )
            no = st.button(
                "No",
                icon=":material/thumb_down:",
                key=f"heard_no_{take_id}",
                width="stretch",
            )
    if yes:
        update_take_feedback(take_id, "correct")
        last["feedback_confirmed"] = True
        if apply_confirmation is not None:
            apply_confirmation()
        st.rerun()
    elif no:
        update_take_feedback(take_id, "incorrect")
        last["feedback_rejected"] = True
        st.rerun()


def render_take_correction(
    *,
    apply_correction: Callable[[str | list[str]], None],
    apply_intensity: Callable[..., None] | None = None,
) -> None:
    """
    After a prediction: let the person say the take was actually neutral / another state.

    `apply_correction(corrected_state)` updates baseline (neutral) or calibration.
    """
    last = st.session_state.get("last_result")
    if not last or not last.get("take_id"):
        return
    if last.get("correction_applied"):
        corrected = last.get("corrected_states") or last.get("corrected_state") or "?"
        corrected_states = normalize_states(corrected) if corrected != "?" else []
        st.success(
            f"Correction saved as **{display_states_label(corrected) if corrected != '?' else '?'}**"
            + (
                " — baseline blended toward this take."
                if corrected_states == ["neutral"]
                else " — labeled calibration updated."
            ),
            icon=":material/verified:",
        )
        render_intensity_question(apply_intensity=apply_intensity)
        return
    if st.session_state.get("is_recording"):
        return

    heard_states = states_from_result(last.get("result") or {})
    take_id = last["take_id"]

    with st.container(border=True):
        st.markdown("**What was it?**")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            choice = st.multiselect(
                "That was actually…",
                options=list(DESIGN_STATES),
                default=heard_states,
                format_func=display_state_label,
                key=f"correct_state_{take_id}",
            )
            apply = st.button(
                "Apply correction",
                icon=":material/tune:",
                type="primary",
                key=f"correct_apply_{take_id}",
            )
            quick_normal = st.button(
                "That was neutral",
                icon=":material/check_circle:",
                key=f"correct_normal_{take_id}",
            )

    if quick_normal:
        apply_correction("neutral")
        st.rerun()
    elif apply and choice:
        apply_correction(choice)
        st.rerun()
