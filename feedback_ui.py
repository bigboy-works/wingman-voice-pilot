"""Feedback + correction prompts after takes."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from persistence import update_take_feedback
from state_classifier import DESIGN_STATES, canonicalize_state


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


def render_take_feedback_question(
    *,
    apply_correction: Callable[[str], None],
) -> None:
    """Ask whether the predicted state was right, then take the correction."""
    last = st.session_state.get("last_result")
    if not last or not last.get("take_id"):
        return
    if last.get("correction_applied"):
        render_take_correction(apply_correction=apply_correction)
        return
    if last.get("feedback_confirmed"):
        st.success(
            "Feedback saved: that reading was right.",
            icon=":material/verified:",
        )
        return
    if st.session_state.get("is_recording"):
        return
    if last.get("feedback_rejected"):
        render_take_correction(apply_correction=apply_correction)
        return

    predicted = canonicalize_state(
        str((last.get("result") or {}).get("state") or "normal")
    )
    take_id = str(last["take_id"])
    with st.container(border=True):
        st.markdown("**Did I hear that right?**")
        st.caption(f"I heard **{predicted.replace('_', ' ')}**. Your feedback teaches the next takes.")
        with st.container(horizontal=True, vertical_alignment="center"):
            yes = st.button(
                "Yes, that was right",
                icon=":material/thumb_up:",
                type="primary",
                key=f"heard_yes_{take_id}",
            )
            no = st.button(
                "No, ask me what it was",
                icon=":material/thumb_down:",
                key=f"heard_no_{take_id}",
            )
    if yes:
        update_take_feedback(take_id, "correct")
        last["feedback_confirmed"] = True
        st.rerun()
    elif no:
        update_take_feedback(take_id, "incorrect")
        last["feedback_rejected"] = True
        st.rerun()


def render_take_correction(
    *,
    apply_correction: Callable[[str], None],
) -> None:
    """
    After a prediction: let Scott say the take was actually normal / another state.

    `apply_correction(corrected_state)` updates baseline (normal) or calibration.
    """
    last = st.session_state.get("last_result")
    if not last or not last.get("take_id"):
        return
    if last.get("correction_applied"):
        corrected = last.get("corrected_state") or "?"
        st.success(
            f"Correction saved as **{corrected}**"
            + (
                " — baseline blended toward this take."
                if corrected == "normal"
                else " — labeled calibration updated."
            ),
            icon=":material/verified:",
        )
        return
    if st.session_state.get("is_recording"):
        return

    predicted = canonicalize_state(
        str((last.get("result") or {}).get("state") or "normal")
    )
    take_id = last["take_id"]

    with st.container(border=True):
        st.markdown("**Correct this take**")
        st.caption(
            f"We heard **{predicted}**. If that was wrong, pick what it actually was — "
            "**normal** blends into your baseline; other states calibrate labels."
        )
        with st.container(horizontal=True, vertical_alignment="bottom"):
            choice = st.selectbox(
                "That was actually…",
                options=list(DESIGN_STATES),
                index=list(DESIGN_STATES).index("normal")
                if "normal" in DESIGN_STATES
                else 0,
                key=f"correct_state_{take_id}",
            )
            apply = st.button(
                "Apply correction",
                icon=":material/tune:",
                type="primary",
                key=f"correct_apply_{take_id}",
            )
            quick_normal = st.button(
                "That was normal",
                icon=":material/check_circle:",
                key=f"correct_normal_{take_id}",
            )

    if quick_normal:
        apply_correction("normal")
        st.rerun()
    elif apply and choice:
        apply_correction(str(choice))
        st.rerun()
