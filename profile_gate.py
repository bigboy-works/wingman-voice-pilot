"""First-screen profile picker — no sidebar hunting."""

from __future__ import annotations

import os
from urllib.parse import urlsplit, urlunsplit

import streamlit as st

from accounts import (
    authenticate,
    create_account,
    create_login_link,
    display_name,
    link_created_recently,
    profile_id_for_email,
    redeem_login_link,
    validate_new_account,
    valid_email,
)
from mailer import mail_configured, send_magic_link
from profiles import create_profile, get_profile, list_profiles, profile_has_baseline
from store import hosted_mode


def _enter_profile(profile_id: str, name: str) -> None:
    st.session_state.profile_id = profile_id
    st.session_state.profile_name = name
    st.session_state.hydrated = False
    st.rerun()


def _public_login_url(token: str) -> str:
    explicit = os.environ.get("WINGMAN_PUBLIC_URL", "").strip().rstrip("/")
    if explicit:
        return f"{explicit}/?login={token}"
    domain = os.environ.get("RAILWAY_PUBLIC_DOMAIN", "").strip()
    if domain:
        return f"https://{domain}/?login={token}"
    try:
        base = str(st.context.url or "")
    except Exception:
        base = ""
    if base:
        parts = urlsplit(base)
        return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", f"login={token}", ""))
    return f"?login={token}"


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


def render_gate_nav() -> None:
    """Keep Get started, Enroll, and Test at the top of the sign-in screen."""
    current = st.session_state.get("gate_page") or "Get started"
    row = st.container(horizontal=True)
    with row:
        for label, icon in (
            ("Get started", ":material/menu_book:"),
            ("Enroll", ":material/school:"),
            ("Test", ":material/graphic_eq:"),
        ):
            if st.button(
                label,
                icon=icon,
                type="primary" if label == current else "secondary",
                key=f"gate_nav_{label}",
            ):
                st.session_state.gate_page = label
                st.rerun()
    if current != "Get started":
        st.info(f"Sign in to open {current}.", icon=":material/login:")


def render_hosted_gate() -> None:
    """Login screen. A personal link signs the tester in as that person."""
    accept_login_link()
    render_gate_nav()
    st.title("Wingman Voice Pilot", anchor=False)
    st.markdown("### Get started")
    st.write(
        "Create an account, or sign in, to open Get started. "
        "That screen walks through the first baseline recording, then Enroll, then Test."
    )
    st.markdown("### Sign in")
    st.caption("Open the personal link you were sent. It signs you in as you, and the same link opens this profile again later.")
    link_error = st.session_state.get("login_link_error")
    if link_error:
        st.error(str(link_error), icon=":material/error:")
        st.session_state.login_link_error = None

    st.markdown("**Or email yourself a sign-in link**")
    st.caption("Use the email address that was added for you. The link signs you in without a password.")
    with st.form("request_login_link"):
        request_email = st.text_input(
            "Email address",
            placeholder="e.g. alex@example.com",
            max_chars=120,
            key="request_login_email",
        )
        requested = st.form_submit_button(
            "Email me a sign-in link",
            width="stretch",
            icon=":material/mail:",
        )
    if requested:
        email = request_email.strip().lower()
        if not valid_email(email):
            st.error("Enter an email address.", icon=":material/error:")
        elif profile_id_for_email(email) is None:
            st.error("That email has not been added yet.", icon=":material/error:")
        elif link_created_recently(email):
            st.info("A sign-in link was just sent. Check your email, or wait a minute to send another.", icon=":material/mail:")
        elif not mail_configured():
            st.error("Sign-in email is not available right now. Ask for a personal link.", icon=":material/error:")
        else:
            profile_id = profile_id_for_email(email)
            profile = get_profile(str(profile_id)) if profile_id else None
            if profile is None:
                st.error("That email’s profile is missing. Ask to be added again.", icon=":material/error:")
            else:
                token = create_login_link(str(profile.get("name") or email), str(profile_id), email=email)
                link = _public_login_url(token)
                try:
                    send_magic_link(email, link)
                    st.success("Check your email for the sign-in link.", icon=":material/mark_email_read:")
                except RuntimeError as exc:
                    st.error(str(exc), icon=":material/error:")

    st.markdown("**Or sign in with your email address and password**")

    with st.form("login_form"):
        email = st.text_input(
            "Email address",
            placeholder="e.g. alex@example.com",
            max_chars=120,
            key="login_email",
        )
        password = st.text_input("Password", type="password", max_chars=80, key="login_password")
        signed_in = st.form_submit_button(
            "Sign in",
            type="primary",
            width="stretch",
            icon=":material/login:",
        )
    if signed_in:
        account = authenticate(email, password)
        if account is None or not account.get("profile_id"):
            st.error("That email or password did not match.", icon=":material/error:")
        else:
            profile = get_profile(str(account["profile_id"]))
            if profile is None:
                st.error("This account’s profile is missing. Create the account again.", icon=":material/error:")
            else:
                _enter_profile(str(account["profile_id"]), str(profile.get("name") or account["name"]))

    st.divider()
    st.markdown("### Create an account")
    st.caption("Use this the first time. Your email address and password open this profile later.")
    with st.form("create_account_form"):
        first_name = st.text_input("First name", placeholder="e.g. Alex", max_chars=40, key="new_account_first")
        last_name = st.text_input("Last name", placeholder="e.g. Rivera", max_chars=40, key="new_account_last")
        new_email = st.text_input(
            "Email address",
            placeholder="e.g. alex@example.com",
            max_chars=120,
            key="new_account_email",
        )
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
            validate_new_account(first_name, last_name, new_email, new_password)
            existing = profile_id_for_email(new_email)
            if existing and get_profile(existing):
                profile_id = existing
                shown = str(get_profile(existing).get("name") or display_name(first_name, last_name))
            else:
                created = create_profile(display_name(first_name, last_name))
                profile_id = str(created["id"])
                shown = str(created["name"])
            create_account(first_name, last_name, new_email, new_password, profile_id)
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
            return
        _enter_profile(profile_id, shown)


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
        first_name = st.text_input("First name", placeholder="e.g. Scott", max_chars=40)
        last_name = st.text_input("Last name", placeholder="e.g. Stanley", max_chars=40)
        submitted = st.form_submit_button(
            "Create and continue",
            type="primary",
            width="stretch",
            icon=":material/person_add:",
        )
    if submitted:
        try:
            if not " ".join(first_name.split()).strip():
                raise ValueError("First name is required.")
            if not " ".join(last_name.split()).strip():
                raise ValueError("Last name is required.")
            created = create_profile(f"{first_name} {last_name}")
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
            return
        st.session_state.profile_id = created["id"]
        st.session_state.profile_name = created["name"]
        st.session_state.hydrated = False
        st.rerun()

    if not profiles:
        st.info(
            "No profiles yet. Enter a first and last name above to start — we’ll walk you through "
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
