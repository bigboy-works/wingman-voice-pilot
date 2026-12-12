"""
Local admin / telemetry insights (per-profile aware).

Gate (local only — not production auth):
- Query param: ?admin=1  (or ?admin=true)
- Or sidebar password (default wingman; override with WINGMAN_ADMIN_PASSWORD)
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pandas as pd
import streamlit as st

from accounts import create_login_link, list_accounts, list_login_links, profile_id_for_name
from profiles import create_profile, get_profile, list_profiles
from persistence import (
    compute_admin_aggregates,
    load_all_profiles_history,
    load_thresholds,
    set_profile_context,
)
from state_classifier import (
    DEFAULT_THRESHOLDS,
    FAMILY_RULES,
    LEXICAL_BOOST_PER_HIT,
    LEXICAL_CAP,
    LEXICAL_PENALTY,
    LEXICAL_STRONG_BOOST,
    SCENARIO_TEMPERATURE,
    STATES,
    detection_parameter_rows,
)

DEFAULT_ADMIN_PASSWORD = "wingman"


def admin_password() -> str:
    return os.environ.get("WINGMAN_ADMIN_PASSWORD", DEFAULT_ADMIN_PASSWORD)


def sync_admin_gate_from_query() -> None:
    """Honor ?admin=1 / ?admin=true without storing the password in the URL."""
    raw = st.query_params.get("admin")
    if raw is None:
        return
    value = raw if isinstance(raw, str) else str(raw)
    if value.lower() in ("1", "true", "yes"):
        st.session_state.admin_unlocked = True


def render_admin_gate_controls() -> None:
    """Sidebar unlock / lock. Call from the main sidebar."""
    sync_admin_gate_from_query()
    unlocked = bool(st.session_state.get("admin_unlocked"))

    st.divider()
    admin_box = st.expander("Admin", on_change="rerun")
    if not admin_box.open and not unlocked:
        return
    with admin_box:
        st.caption("Admin")
        if unlocked:
            st.badge(
                "Admin unlocked",
                icon=":material/admin_panel_settings:",
                color="orange",
            )
            if st.button("Lock admin", icon=":material/lock:", width="stretch"):
                st.session_state.admin_unlocked = False
                try:
                    del st.query_params["admin"]
                except (KeyError, TypeError):
                    pass
                st.rerun()
            return

        with st.form("admin_unlock", border=False):
            pwd = st.text_input(
                "Admin password",
                type="password",
                help="Default: wingman. Or open with ?admin=1",
            )
            submitted = st.form_submit_button("Unlock admin", width="stretch")
        if submitted:
            if pwd == admin_password():
                st.session_state.admin_unlocked = True
                st.rerun()
            else:
                st.error("Wrong password.", icon=":material/error:")


def _take_rows(history: list[dict[str, Any]]) -> pd.DataFrame:
    from state_classifier import canonicalize_state

    name_by_id = {p["id"]: p["name"] for p in list_profiles()}
    rows = []
    for r in reversed(history[-300:]):
        expected = r.get("expected_style") or r.get("labeled") or r.get("expected")
        predicted = r.get("predicted_state") or r.get("predicted") or r.get("state")
        if expected:
            expected = canonicalize_state(str(expected))
        if predicted:
            predicted = canonicalize_state(str(predicted))
        feats = r.get("features") or {}
        dev = r.get("deviations") or {}
        pid = r.get("profile_id")
        rows.append(
            {
                "ts": str(r.get("ts", ""))[:19],
                "profile": name_by_id.get(pid, pid),
                "session": (r.get("session_id") or "")[-8:],
                "phase": r.get("phase"),
                "phrase": r.get("phrase_id"),
                "expected": expected,
                "predicted": predicted,
                "match": r.get("match"),
                "feedback": r.get("user_feedback"),
                "intensity": r.get("intensity_label") or r.get("intensity"),
                "corrected_intensity": r.get("corrected_intensity"),
                "aimed_at_agent": r.get("directed_at_agent"),
                "rate": feats.get("rate"),
                "pitch": feats.get("pitch"),
                "volume": feats.get("volume"),
                "rate_%": (dev or {}).get("rate_pct"),
                "pitch_%": (dev or {}).get("pitch_pct"),
                "vol_%": (dev or {}).get("volume_pct"),
                "snippet": r.get("transcript_snippet"),
                "th_ver": r.get("threshold_version"),
                "take_id": r.get("take_id"),
            }
        )
    return pd.DataFrame(rows)


def _login_link_url(token: str) -> str:
    base = ""
    try:
        base = str(st.context.url or "")
    except Exception:
        base = ""
    if base:
        parts = urlsplit(base)
        return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", f"login={token}", ""))
    headers = {}
    try:
        headers = dict(st.context.headers or {})
    except Exception:
        headers = {}
    host = headers.get("Host") or headers.get("host") or ""
    if host:
        proto = headers.get("X-Forwarded-Proto") or headers.get("x-forwarded-proto") or "http"
        return f"{proto}://{host}/?login={token}"
    return f"?login={token}"


def render_admin_view() -> None:
    """Full admin page body — only call when unlocked."""
    st.subheader("Admin insights", anchor=False)
    st.caption(
        "Telemetry across profiles in the persistence store. "
        "Features and feedback only — no raw audio."
    )
    st.markdown("**Personal login links**")
    st.caption("Send this link to one friend. Opening it signs them in as that person.")
    with st.form("create_login_link"):
        friend_name = st.text_input("Friend’s name", placeholder="e.g. Alex", max_chars=40)
        made = st.form_submit_button(
            "Create login link",
            type="primary",
            icon=":material/link:",
        )
    if made:
        try:
            clean = " ".join(friend_name.split()).strip()
            if not clean:
                raise ValueError("A name is required for a login link.")
            existing = profile_id_for_name(clean)
            if existing and get_profile(existing):
                profile_id = existing
            else:
                profile_id = str(create_profile(clean)["id"])
            token = create_login_link(clean, profile_id)
            st.session_state.latest_login_link = _login_link_url(token)
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
    latest_link = st.session_state.get("latest_login_link")
    if latest_link:
        st.code(str(latest_link))
        st.caption("Copy this link and send it to that friend. It is shown once.")
    links = list_login_links()
    if links:
        st.dataframe(
            links,
            hide_index=True,
            alt="Personal login links by friend, without the link tokens",
        )

    st.markdown("**Tester accounts**")
    st.caption("Each account opens one profile. Passwords are stored only as hashes.")
    accounts = list_accounts()
    if accounts:
        st.dataframe(
            accounts,
            hide_index=True,
            alt="Tester account names and when each account was created",
        )
    else:
        st.caption("No tester accounts yet. Friends create one on the login screen.")

    profiles = list_profiles()
    history = load_all_profiles_history()

    profile_options = ["All profiles"] + [
        f"{p['name']} ({p['id']})" for p in profiles
    ]
    choice = st.selectbox("Filter profile", profile_options)
    selected_pid: str | None = None
    if choice != "All profiles":
        selected_pid = choice.rsplit("(", 1)[-1].rstrip(")")
        history = [r for r in history if r.get("profile_id") == selected_pid]

    st.markdown("**Detection parameters**")
    st.caption(
        "What each family keys off. Defaults live in `state_classifier.py` "
        "(`DEFAULT_THRESHOLDS`, `FAMILY_RULES`, `LEXICAL_*`). "
        "A selected profile may have nudged values in its thresholds file."
    )
    live_th = dict(DEFAULT_THRESHOLDS)
    if selected_pid:
        set_profile_context(selected_pid)
        stored = load_thresholds()
        if stored:
            live_th.update(stored)
        active = st.session_state.get("profile_id")
        set_profile_context(str(active) if active else None)
    st.dataframe(
        pd.DataFrame(
            [{"threshold": k, "value": live_th.get(k, v)} for k, v in DEFAULT_THRESHOLDS.items()]
        ),
        hide_index=True,
        alt="Current classifier threshold values used for family detection",
    )
    st.caption(
        f"Lexical boosts: {LEXICAL_BOOST_PER_HIT} per hit, cap {LEXICAL_CAP}, "
        f"strong self-label {LEXICAL_STRONG_BOOST}, opposite penalty {LEXICAL_PENALTY}."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {"scenario": name, "base_temperature": value}
                for name, value in SCENARIO_TEMPERATURE.items()
            ]
        ),
        hide_index=True,
        alt="Base temperature by scenario before baseline refinement",
    )
    st.caption(
        "Temperature cools as baseline samples grow. A close call warms it. "
        "Agreement between voice and wording cools it."
    )
    st.dataframe(
        pd.DataFrame(detection_parameter_rows(live_th)),
        hide_index=True,
        alt="Per-family detection rules, folded labels, gates, and thresholds",
    )
    with st.expander("Family rule detail", on_change="rerun") as detail:
        if detail.open:
            for family in STATES:
                rule = FAMILY_RULES[family]
                st.markdown(f"**{family}** — folds: {', '.join(rule['folds'])}")
                st.write(rule["keys_off"])
                st.caption(rule["gates"])

    agg = compute_admin_aggregates(history)

    with st.container(horizontal=True):
        st.metric("Profiles", len(profiles), border=True, height="stretch")
        st.metric("Takes", agg["take_count"], border=True, height="stretch")
        st.metric("Sessions", agg["session_count"], border=True, height="stretch")
        hit = agg["hit_rate"]
        st.metric(
            "Hit rate",
            f"{hit:.0%}" if hit is not None else "—",
            delta=f"{agg['hits']}/{agg['labeled_with_prediction']} labeled",
            border=True,
            height="stretch",
        )

    if profiles:
        st.markdown("**Profiles**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "name": p["name"],
                        "id": p["id"],
                        "baseline": "yes" if p.get("has_baseline") else "no",
                        "updated": str(p.get("updated_at") or "")[:19],
                    }
                    for p in profiles
                ]
            ),
            hide_index=True,
            alt="Local tester profiles and whether each has a baseline",
        )

    if agg.get("by_profile"):
        st.markdown("**Takes by profile**")
        name_by_id = {p["id"]: p["name"] for p in profiles}
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "profile": name_by_id.get(k, k),
                        "takes": v,
                    }
                    for k, v in agg["by_profile"].items()
                ]
            ),
            hide_index=True,
            alt="Take counts grouped by profile",
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**By expected**")
        if agg["by_expected"]:
            st.dataframe(
                pd.DataFrame(
                    [{"expected": k, "count": v} for k, v in agg["by_expected"].items()]
                ),
                hide_index=True,
                alt="Counts of takes by expected label",
            )
        else:
            st.caption("No labeled takes yet.")
    with col2:
        st.markdown("**By predicted**")
        if agg["by_predicted"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"predicted": k, "count": v}
                        for k, v in agg["by_predicted"].items()
                    ]
                ),
                hide_index=True,
                alt="Counts of takes by predicted state",
            )
        else:
            st.caption("No predictions yet.")
    with col3:
        st.markdown("**User feedback**")
        if agg["feedback"]:
            st.dataframe(
                pd.DataFrame(
                    [{"feedback": k, "count": v} for k, v in agg["feedback"].items()]
                ),
                hide_index=True,
                alt="Counts of user correct incorrect or skipped feedback",
            )
        else:
            st.caption("No feedback yet.")

    if agg["confusion"]:
        st.markdown("**Expected → predicted**")
        conf_rows = []
        for expected, preds in agg["confusion"].items():
            for predicted, count in preds.items():
                conf_rows.append(
                    {
                        "expected": expected,
                        "predicted": predicted,
                        "count": count,
                        "ok": expected == predicted,
                    }
                )
        st.dataframe(
            pd.DataFrame(conf_rows),
            hide_index=True,
            alt="Confusion matrix style counts of expected versus predicted",
        )

    st.markdown("**Session / take list**")
    if not history:
        st.info("No takes logged yet.", icon=":material/inbox:")
        return

    df = _take_rows(history)
    st.dataframe(
        df,
        hide_index=True,
        alt="Recent takes with profile expected predicted features and feedback",
    )

    detail_ids = [r.get("take_id") for r in history if r.get("take_id")]
    detail_ids = list(reversed(detail_ids[-50:]))
    if detail_ids:
        chosen = st.selectbox("Inspect take", detail_ids)
        row = next((r for r in history if r.get("take_id") == chosen), None)
        if row:
            st.json(
                {
                    "take_id": row.get("take_id"),
                    "profile_id": row.get("profile_id"),
                    "session_id": row.get("session_id"),
                    "ts": row.get("ts"),
                    "phase": row.get("phase"),
                    "phrase_id": row.get("phrase_id"),
                    "expected_style": row.get("expected_style")
                    or row.get("labeled")
                    or row.get("expected"),
                    "predicted_state": row.get("predicted_state")
                    or row.get("predicted")
                    or row.get("state"),
                    "features": row.get("features"),
                    "deviations": row.get("deviations"),
                    "transcript_snippet": row.get("transcript_snippet"),
                    "user_feedback": row.get("user_feedback"),
                    "threshold_version": row.get("threshold_version"),
                    "cues": row.get("cues"),
                    "match": row.get("match"),
                    "notes": row.get("notes"),
                }
            )
