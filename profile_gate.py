"""First-screen profile picker — no sidebar hunting."""

from __future__ import annotations

import streamlit as st

from profiles import create_profile, list_profiles, profile_has_baseline


def render_profile_gate() -> None:
    """Pick or create a profile. Sets session profile_id on success and reruns."""
    st.title("Wingman Voice Pilot", anchor=False)
    st.markdown("### Who’s testing?")
    st.caption(
        "Pick your profile on this computer. Each person gets their own baseline "
        "and history."
    )

    profiles = list_profiles()
    if profiles:
        st.markdown("**Continue as**")
        for p in profiles:
            label = p["name"]
            badge = "baseline ready" if p.get("has_baseline") else "needs baseline"
            cols = st.container(horizontal=True, vertical_alignment="center")
            with cols:
                if st.button(
                    label,
                    key=f"pick_{p['id']}",
                    type="primary",
                    width="stretch",
                    icon=":material/person:",
                ):
                    st.session_state.profile_id = p["id"]
                    st.session_state.profile_name = p["name"]
                    st.session_state.hydrated = False
                    st.rerun()
                st.caption(badge)

    st.divider()
    st.markdown("**Create a profile**")
    with st.form("create_profile"):
        name = st.text_input(
            "Your name",
            placeholder="e.g. Scott",
            max_chars=40,
        )
        submitted = st.form_submit_button(
            "Create and continue",
            type="primary",
            width="stretch",
            icon=":material/person_add:",
        )
    if submitted:
        try:
            created = create_profile(name)
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
            return
        st.session_state.profile_id = created["id"]
        st.session_state.profile_name = created["name"]
        st.session_state.hydrated = False
        st.rerun()

    if not profiles:
        st.info(
            "No profiles yet. Enter a name above to start — we’ll walk you through "
            "baseline enrollment next.",
            icon=":material/waving_hand:",
        )


def route_after_profile_select() -> str:
    """
    Return next phase for the active profile: enrollment | live.

    Caller must already have set persistence profile context.
    """
    pid = st.session_state.get("profile_id")
    if not pid:
        return "gate"
    if profile_has_baseline(str(pid)):
        return "live"
    return "enrollment"
