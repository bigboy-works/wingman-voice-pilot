"""First-screen profile picker — no sidebar hunting."""

from __future__ import annotations

import streamlit as st

from accounts import authenticate, create_account, redeem_login_link, validate_new_account
from profiles import create_profile, get_profile, list_profiles, profile_has_baseline
from store import hosted_mode


def _enter_profile(profile_id: str, name: str) -> None:
    st.session_state.profile_id = profile_id
    st.session_state.profile_name = name
    st.session_state.hydrated = False
    st.rerun()


def _query_login_token() -> str:
    raw = st.query_params.get("login")
    if raw is None:
        return ""
    if isinstance(raw, list):
        raw = raw[-1] if raw else ""
    return str(raw).strip()


def accept_login_link() -> None:
    """Sign in from a personal link. Opening the link is enough to enter that profile."""
    if st.session_state.get("profile_id"):
        return
    token = _query_login_token()
    if not token:
        return
    opened = redeem_login_link(token)
    try:
        del st.query_params["login"]
    except (KeyError, TypeError):
        pass
    if opened is None or not opened.get("profile_id"):
        st.session_state.login_link_error = "That login link was not recognized."
        return
    profile = get_profile(str(opened["profile_id"]))
    if profile is None:
        st.session_state.login_link_error = "This login link’s profile is missing. Ask for a new link."
        return
    st.session_state.login_link_error = None
    st.session_state.signed_in_name = str(profile.get("name") or opened.get("name") or "")
    _enter_profile(str(opened["profile_id"]), str(profile.get("name") or opened.get("name") or "Tester"))


def render_hosted_gate() -> None:
    """Login screen. A personal link signs the tester in as that person."""
    accept_login_link()
    st.title("Wingman Voice Pilot", anchor=False)
    st.markdown("### Sign in")
    st.caption("Open the personal link you were sent. It signs you in as you, and the same link opens this profile again later.")
    link_error = st.session_state.get("login_link_error")
    if link_error:
        st.error(str(link_error), icon=":material/error:")
        st.session_state.login_link_error = None

    st.markdown("**Or sign in with your name and password**")

    with st.form("login_form"):
        name = st.text_input("Your name", placeholder="e.g. Alex", max_chars=40, key="login_name")
        password = st.text_input("Password", type="password", max_chars=80, key="login_password")
        signed_in = st.form_submit_button(
            "Sign in",
            type="primary",
            width="stretch",
            icon=":material/login:",
        )
    if signed_in:
        account = authenticate(name, password)
        if account is None or not account.get("profile_id"):
            st.error("That name or password did not match.", icon=":material/error:")
        else:
            profile = get_profile(str(account["profile_id"]))
            if profile is None:
                st.error("This account’s profile is missing. Create the account again.", icon=":material/error:")
            else:
                _enter_profile(str(account["profile_id"]), str(profile.get("name") or account["name"]))

    st.divider()
    st.markdown("### Create an account")
    st.caption("Use this the first time. Your name and password open this profile later.")
    with st.form("create_account_form"):
        new_name = st.text_input("Your name", placeholder="e.g. Alex", max_chars=40, key="new_account_name")
        new_password = st.text_input(
            "Password",
            type="password",
            max_chars=80,
            key="new_account_password",
        )
        created_submit = st.form_submit_button(
            "Create account",
            type="primary",
            width="stretch",
            icon=":material/person_add:",
        )
    if created_submit:
        try:
            validate_new_account(new_name, new_password)
            created = create_profile(new_name)
            create_account(new_name, new_password, str(created["id"]))
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
            return
        _enter_profile(str(created["id"]), str(created["name"]))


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
