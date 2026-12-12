"""First-screen profile picker — no sidebar hunting."""

from __future__ import annotations

import streamlit as st

from access import bind_invite, find_invite
from profiles import create_profile, get_profile, list_profiles, profile_has_baseline
from store import hosted_mode


def _enter_profile(profile_id: str, name: str) -> None:
    st.session_state.profile_id = profile_id
    st.session_state.profile_name = name
    st.session_state.hydrated = False
    st.rerun()


def render_hosted_gate() -> None:
    """Invite-only entry. A tester sees only the profile bound to their code."""
    st.title("Wingman Voice Pilot", anchor=False)
    st.markdown("### Enter your invite")
    st.caption("Your invite opens only your own baseline and history.")

    accepted = st.session_state.get("accepted_invite")
    invite = find_invite(accepted) if accepted else None
    if accepted and invite is None:
        st.session_state.accepted_invite = None
        accepted = None

    if not accepted or invite is None:
        with st.form("invite_entry_form"):
            code = st.text_input("Invite code", type="password", max_chars=80)
            submitted = st.form_submit_button(
                "Continue",
                type="primary",
                width="stretch",
                icon=":material/key:",
            )
        if submitted:
            found = find_invite(code)
            if found is None:
                st.error("That invite code was not recognized.", icon=":material/error:")
                return
            st.session_state.accepted_invite = code.strip()
            bound = found.get("profile_id")
            if bound:
                profile = get_profile(str(bound))
                if profile:
                    _enter_profile(str(bound), str(profile.get("name") or "Tester"))
                    return
            st.rerun()
        return

    bound = invite.get("profile_id")
    if bound:
        profile = get_profile(str(bound))
        if profile:
            _enter_profile(str(bound), str(profile.get("name") or "Tester"))
            return
        st.error("This invite’s profile is missing. Ask for a new invite.", icon=":material/error:")
        return

    st.markdown("**Create your profile**")
    with st.form("hosted_create_profile"):
        name = st.text_input("Your name", placeholder="e.g. Alex", max_chars=40)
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
        bound_invite = bind_invite(str(accepted), str(created["id"]))
        profile_id = str((bound_invite or {}).get("profile_id") or created["id"])
        profile = get_profile(profile_id) or created
        _enter_profile(profile_id, str(profile.get("name") or created["name"]))


def render_profile_gate() -> None:
    """Pick or create a profile. Sets session profile_id on success and reruns."""
    if hosted_mode():
        render_hosted_gate()
        return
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
