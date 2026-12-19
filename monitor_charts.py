"""ECG / flight-instrument ECharts monitor — seconds-into-take alignment."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import streamlit as st

from persistence import load_recent_feedback
from state_classifier import (
    STATE_COLORS,
    STATE_ICONS,
    canonicalize_state,
    display_state_label,
    display_states_label,
    states_from_result,
)
from whisper_transcribe import (
    fullest_transcript,
    normalize_word_token,
    split_phrase_tokens,
    words_to_phrase,
)

# Shared left/right grid so ECG + word strip line up visually.
# Left margin fits whole-percent labels without the extra inset.
_GRID_LEFT = 40
_GRID_RIGHT = 12
_WORD_PLOT_WIDTH_PX = 640.0
_WORD_CHAR_PX = 7.2


def format_seconds_label(seconds: float) -> str:
    """Human seconds label — never timedelta / ISO codes."""
    s = max(float(seconds), 0.0)
    if s < 10:
        return f"{s:.1f}s"
    return f"{s:.0f}s"


def _state_band(state: str) -> str:
    return {
        "frustrated": "rgba(220, 38, 38, 0.12)",
        "rushed": "rgba(234, 88, 12, 0.10)",
        "nervous": "rgba(202, 138, 4, 0.10)",
        "thinking": "rgba(37, 99, 235, 0.10)",
        "suppressed": "rgba(100, 116, 139, 0.12)",
        "sad": "rgba(124, 58, 237, 0.08)",
        "happy": "rgba(250, 204, 21, 0.12)",
        "neutral": "rgba(13, 148, 136, 0.06)",
        "warming_up": "rgba(148, 163, 184, 0.06)",
    }.get(canonicalize_state(state), "rgba(13, 148, 136, 0.06)")


def take_series_dataframe(points: list[dict[str, Any]]) -> pd.DataFrame:
    """Wide frame: seconds into take → Rate/Pitch/Volume %."""
    rows = []
    for p in points:
        rows.append(
            {
                "t_s": float(p.get("t_s") or 0.0),
                "Rate %": float(p.get("rate_pct") or 0.0),
                "Pitch %": float(p.get("pitch_pct") or 0.0),
                "Volume %": float(p.get("volume_pct") or 0.0),
            }
        )
    return pd.DataFrame(rows)


def monitor_option_seconds(
    df: pd.DataFrame,
    state: str,
    *,
    duration_s: float,
) -> dict[str, Any]:
    """ECG traces on a continuous 0…duration seconds axis."""
    n = len(df)
    show_symbol = n < 4
    symbol_size = 9 if n < 4 else 4

    y_values: list[float] = []
    if not df.empty:
        for col in ("Rate %", "Pitch %", "Volume %"):
            if col in df.columns:
                y_values.extend(float(v) for v in df[col].tolist())
    y_min = min(y_values) if y_values else -10.0
    y_max = max(y_values) if y_values else 10.0
    pad = max(8.0, (y_max - y_min) * 0.18)
    span = max(float(duration_s), float(df["t_s"].max()) if not df.empty else 0.5, 0.5)
    # Explicit [seconds, value] pairs — shared value axis with the word strip.
    xs = [float(v) for v in df["t_s"].tolist()] if not df.empty else []
    rate = [[xs[i], float(df["Rate %"].iloc[i])] for i in range(len(xs))]
    pitch = [[xs[i], float(df["Pitch %"].iloc[i])] for i in range(len(xs))]
    volume = [[xs[i], float(df["Volume %"].iloc[i])] for i in range(len(xs))]

    return {
        "animation": False,
        "backgroundColor": "transparent",
        "legend": {
            "data": ["Rate %", "Pitch %", "Volume %"],
            "top": 4,
            "textStyle": {"fontFamily": "IBM Plex Mono, monospace", "fontSize": 11},
        },
        "tooltip": {
            "trigger": "axis",
            "valueFormatter": "%.1f",
        },
        "grid": {
            "left": _GRID_LEFT,
            "right": _GRID_RIGHT,
            "top": 36,
            "bottom": 40,
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": round(span, 2),
            "name": "seconds into take",
            "nameLocation": "middle",
            "nameGap": 28,
            "nameTextStyle": {"fontFamily": "IBM Plex Mono, monospace", "fontSize": 11},
            "axisLine": {"lineStyle": {"color": "#94a3b8"}},
            "axisLabel": {
                "formatter": "{value}s",
                "fontFamily": "IBM Plex Mono, monospace",
                "fontSize": 10,
            },
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "name": "% vs baseline",
            "nameLocation": "end",
            "nameGap": 8,
            "nameTextStyle": {
                "fontFamily": "IBM Plex Mono, monospace",
                "fontSize": 11,
                "align": "left",
            },
            "splitLine": {"lineStyle": {"color": "#cbd5e1", "type": "dashed"}},
            "axisLabel": {
                "formatter": "{value}%",
                "fontFamily": "IBM Plex Mono, monospace",
                "fontSize": 10,
                "margin": 6,
            },
            "min": math.floor(y_min - pad),
            "max": math.ceil(y_max + pad * 0.5),
            "minInterval": 1,
            "scale": True,
        },
        "series": [
            {
                "name": "Rate %",
                "type": "line",
                "showSymbol": show_symbol,
                "symbolSize": symbol_size,
                "smooth": False,
                "data": rate,
                "lineStyle": {"width": 2, "color": "#0d9488"},
                "itemStyle": {"color": "#0d9488"},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": "baseline", "position": "insideEndTop"},
                    "lineStyle": {"type": "solid", "color": "#64748b", "width": 1},
                    "data": [{"yAxis": 0}],
                },
                "markArea": {
                    "silent": True,
                    "itemStyle": {"color": _state_band(state)},
                    "data": [[{"yAxis": -80}, {"yAxis": 80}]],
                },
            },
            {
                "name": "Pitch %",
                "type": "line",
                "showSymbol": show_symbol,
                "symbolSize": symbol_size,
                "smooth": False,
                "data": pitch,
                "lineStyle": {"width": 2, "color": "#0369a1"},
                "itemStyle": {"color": "#0369a1"},
            },
            {
                "name": "Volume %",
                "type": "line",
                "showSymbol": show_symbol,
                "symbolSize": symbol_size,
                "smooth": False,
                "data": volume,
                "lineStyle": {"width": 2, "color": "#b45309"},
                "itemStyle": {"color": "#b45309"},
            },
        ],
    }


def _clean_timed_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for w in words:
        token = normalize_word_token(w.get("word"))
        if not token:
            continue
        try:
            start = float(w.get("start") or 0.0)
            end = float(w.get("end") or start)
        except (TypeError, ValueError):
            start, end = 0.0, 0.0
        cleaned.append({"word": token, "start": start, "end": max(end, start)})
    return cleaned


def _label_width_seconds(word: str, span: float) -> float:
    """Approximate label width on the shared seconds axis."""
    return (max(len(word), 1) * _WORD_CHAR_PX + 10.0) / _WORD_PLOT_WIDTH_PX * span


def place_word_labels(
    words: list[dict[str, Any]],
    *,
    span: float,
) -> tuple[list[dict[str, Any]], int]:
    """
    Keep each word at its spoken second, and move the label to the lowest
    row where it does not cover a neighbor.
    """
    rows: list[list[tuple[float, float]]] = []
    points: list[dict[str, Any]] = []
    ordered = sorted(words, key=lambda item: float(item["start"]))
    for word in ordered:
        start = float(word["start"])
        width = _label_width_seconds(str(word["word"]), span)
        left = start - width / 2.0
        right = start + width / 2.0
        if left < 0:
            right -= left
            left = 0.0
        if right > span:
            left -= right - span
            right = span
            left = max(left, 0.0)
        chosen = None
        for index, occupied in enumerate(rows):
            gap = 0.04 * span / 17.0
            if all(
                right + gap <= other_left or left >= other_right + gap
                for other_left, other_right in occupied
            ):
                chosen = index
                break
        if chosen is None:
            rows.append([])
            chosen = len(rows) - 1
        rows[chosen].append((left, right))
        points.append(
            {
                "value": [start, chosen],
                "name": word["word"],
            }
        )
    return points, max(len(rows), 1)


def word_timeline_option(
    words: list[dict[str, Any]],
    *,
    duration_s: float,
) -> dict[str, Any] | None:
    """
    Word strip on the SAME 0…duration value axis as the ECG.

    Looking straight up from a word hits rate/pitch/volume at that second.
    Nearby labels move onto another row so each word stays readable.
    """
    cleaned = _clean_timed_words(words)
    if not cleaned:
        return None

    span = max(float(duration_s), max(float(w["end"]) for w in cleaned), 0.5)
    points, row_count = place_word_labels(cleaned, span=span)

    return {
        "animation": False,
        "backgroundColor": "transparent",
        "grid": {
            "left": _GRID_LEFT,
            "right": _GRID_RIGHT,
            "top": 22,
            "bottom": 36,
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": round(span, 2),
            "name": "seconds into take",
            "nameLocation": "middle",
            "nameGap": 28,
            "nameTextStyle": {"fontFamily": "IBM Plex Mono, monospace", "fontSize": 11},
            "axisLine": {"lineStyle": {"color": "#94a3b8"}},
            "axisLabel": {
                "formatter": "{value}s",
                "fontFamily": "IBM Plex Mono, monospace",
                "fontSize": 10,
            },
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "min": -0.45,
            "max": row_count - 0.15,
            "inverse": True,
            "show": False,
        },
        "tooltip": {"trigger": "item", "formatter": "{b}"},
        "series": [
            {
                "type": "scatter",
                "name": "word",
                "symbolSize": 9,
                "data": points,
                "itemStyle": {"color": "#475569"},
                "label": {
                    "show": True,
                    "formatter": "{b}",
                    "position": "top",
                    "color": "#0f172a",
                    "fontFamily": "IBM Plex Sans, sans-serif",
                    "fontSize": 12,
                    "distance": 4,
                },
                "labelLayout": {"moveOverlap": "shiftY", "hideOverlap": False},
            }
        ],
        "_row_count": row_count,
    }


def render_aligned_take_monitor(
    *,
    series_points: list[dict[str, Any]],
    duration_s: float,
    words: list[dict[str, Any]],
    state: str,
    phrase: str | None = None,
) -> None:
    """ECG + word strip sharing one 0…duration seconds domain."""
    if not series_points and not words:
        return

    span = max(
        float(duration_s or 0.0),
        max((float(p.get("t_s") or 0.0) for p in series_points), default=0.0),
        max((float(w.get("end") or w.get("start") or 0.0) for w in words), default=0.0),
        0.5,
    )

    if series_points:
        df = take_series_dataframe(series_points)
        takeaway = (
            f"Take traces over {span:.1f}s; "
            f"rate {df['Rate %'].iloc[-1]:+.0f}%, "
            f"pitch {df['Pitch %'].iloc[-1]:+.0f}%, "
            f"volume {df['Volume %'].iloc[-1]:+.0f}% vs baseline"
        )
        st.echarts_chart(
            monitor_option_seconds(df, state, duration_s=span),
            height=300,
            key="voice_monitor_chart",
            alt=takeaway,
        )
    else:
        st.caption("Acoustic traces will fill in for this take.")

    cleaned = _clean_timed_words(words)
    display_phrase = phrase or words_to_phrase(cleaned)
    if display_phrase:
        st.caption(f"Words · {display_phrase}")
    if cleaned:
        strip = word_timeline_option(cleaned, duration_s=span)
        if strip:
            row_count = int(strip.pop("_row_count", 1) or 1)
            st.echarts_chart(
                strip,
                height=max(120, 72 + row_count * 28),
                key="voice_word_strip",
                alt=f"Words aligned to seconds into the take: {display_phrase}",
            )


def render_decision_debug(result: dict[str, Any] | None) -> None:
    """Visual debug of temperature, confidence, and family scores."""
    if not result or result.get("temperature") is None:
        return
    with st.expander("What the model is doing", expanded=False, on_change="rerun") as panel:
        if not panel.open:
            return
        held = bool(result.get("held_for_confidence"))
        with st.container(horizontal=True):
            st.metric(
                "Scenario",
                str(result.get("scenario") or "test").replace("_", " "),
                border=True,
                height="stretch",
            )
            st.metric(
                "Temperature",
                f"{float(result.get('temperature') or 0.0):.2f}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Confidence",
                f"{float(result.get('confidence') or 0.0):.0%}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Recent feedback",
                str(len(load_recent_feedback())),
                border=True,
                height="stretch",
            )
            st.metric(
                "Intensity",
                str(result.get("intensity_label") or result.get("intensity") or "—"),
                border=True,
                height="stretch",
            )
            st.metric(
                "Baseline samples",
                f"{float(result.get('baseline_samples') or 0.0):.0f}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Microphone",
                str(result.get("mic_label") or "Unknown microphone"),
                border=True,
                height="stretch",
            )
        mic_ready = result.get("mic_ready")
        if mic_ready is False:
            st.caption(
                "This microphone has no volume baseline yet, so mean volume is "
                "held steady and confidence is lower."
            )
        elif mic_ready is True:
            st.caption("Mean volume is compared with this microphone’s own baseline.")
        st.caption(
            "Warmer temperature means a less settled baseline, a live partial take, "
            "or a close call, so the model needs a clearer lead before it commits. "
            f"Baseline confidence {float(result.get('baseline_confidence') or 0.0):.0%}. "
            f"Lead margin {float(result.get('margin') or 0.0):.2f}."
            + (
                f" Held at neutral; the lead was {display_state_label(str(result.get('lead_state') or ''))}."
                if held
                else " The lead was clear enough to commit."
            )
        )
        scores = result.get("scores") or {}
        probs = result.get("probabilities") or {}
        if scores:
            rows = [
                {
                    "family": display_state_label(name),
                    "score": float(scores.get(name) or 0.0),
                    "share": float(probs.get(name) or 0.0),
                }
                for name in scores
            ]
            frame = pd.DataFrame(rows)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {},
                    "dataset": {"source": frame},
                    "xAxis": {"type": "category"},
                    "yAxis": {"name": "score"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "score",
                            "encode": {"x": "family", "y": "score"},
                        }
                    ],
                },
                height=240,
                alt="Family scores for this take, higher bars are stronger matches",
            )
            st.dataframe(
                frame,
                hide_index=True,
                alt="Family scores and temperature-scaled shares for this take",
                column_config={
                    "family": "Family",
                    "score": st.column_config.NumberColumn("Score", format="%.2f"),
                    "share": st.column_config.NumberColumn("Share", format="percent"),
                },
            )
        indicators = result.get("word_indicators") or []
        if indicators:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "words": row.get("words"),
                            "indicates": display_state_label(str(row.get("indicates") or "")),
                            "category": row.get("category"),
                            "agrees": "yes" if row.get("agrees") else "no",
                        }
                        for row in indicators
                        if isinstance(row, dict)
                    ]
                ),
                hide_index=True,
                alt="Words on this take and the family each one indicates",
                column_config={
                    "words": "Word indicators",
                    "indicates": "Indicates",
                    "category": "Category",
                    "agrees": "Agrees with delivery",
                },
            )
        intensity_cues = result.get("intensity_cues") or []
        if intensity_cues:
            st.caption(
                "Intensity · "
                + str(result.get("intensity_label") or "")
                + " · "
                + " · ".join(str(c) for c in intensity_cues)
            )
        cues = result.get("cues") or []
        if cues:
            st.caption("Cues · " + " · ".join(str(c) for c in cues))


def render_take_history() -> None:
    """Prior takes, shown in the sidebar under the recording controls."""
    history = list(st.session_state.get("trace") or [])
    with st.expander(
        "History",
        expanded=False,
        on_change="rerun",
        key="take_history",
    ) as panel:
        if not panel.open:
            return
        if not history:
            st.caption("Recorded takes will show here.")
            return
        for point in reversed(history[-12:]):
            state = display_states_label(point.get("states") or point.get("state") or "neutral")
            if point.get("intensity_label"):
                state = f"{state} · {point.get('intensity_label')}"
            words = str(point.get("transcript") or "").strip()
            stamp = str(point.get("t") or "").strip()
            heading = (
                state if not stamp or stamp.startswith("take ") else f"{stamp} · {state}"
            )
            st.caption(heading if not words else f"{heading} · {words}")


def render_monitor(*, live_preview: dict[str, Any] | None = None) -> None:
    last = st.session_state.last_result
    preview = live_preview or st.session_state.get("live_preview")
    recording = bool(st.session_state.get("is_recording"))

    enrolled_label: str | None = None
    model_state = "warming_up"
    model_states: list[str] = ["neutral"]
    intensity_result: dict[str, Any] = {}

    if recording and preview:
        model_state = (preview.get("result") or {}).get("state", "warming_up")
        model_states = states_from_result(preview.get("result") or {})
        score = (preview.get("result") or {}).get("score")
        cues = (preview.get("result") or {}).get("cues") or []
        deviations = (preview.get("result") or {}).get("deviations")
        series_points = list(preview.get("series_points") or [])
        duration_s = float(preview.get("duration_s") or 0.0)
        words: list[dict[str, Any]] = []
        phrase = None
        intensity_result = (preview.get("result") or {})
    else:
        model_state = (last or {}).get("result", {}).get("state", "warming_up")
        model_states = states_from_result((last or {}).get("result") or {})
        score = (last or {}).get("result", {}).get("score")
        cues = (last or {}).get("result", {}).get("cues") or []
        deviations = (last or {}).get("result", {}).get("deviations") if last else None
        series_points = list((last or {}).get("series_points") or [])
        duration_s = float(
            ((last or {}).get("features") or {}).get("duration_s")
            or (last or {}).get("duration_s")
            or 0.0
        )
        words = list((last or {}).get("words") or [])
        intensity_result = (last or {}).get("result") or {}
        phrase = fullest_transcript(
            (last or {}).get("transcript_snippet") or "",
            words,
        ) or None
        # Intentional Enroll takes: tapped label wins the badge, not the model.
        raw_label = (last or {}).get("labeled")
        if raw_label:
            enrolled_label = str(raw_label)
        if not words and phrase:
            tokens = split_phrase_tokens(str(phrase))
            n = max(len(tokens), 1)
            dur = duration_s or float(n)
            words = [
                {
                    "word": tok,
                    "start": round(i * dur / n, 2),
                    "end": round((i + 1) * dur / n, 2),
                }
                for i, tok in enumerate(tokens)
            ]

    if st.session_state.baseline is None:
        model_state = "warming_up"
        enrolled_label = None

    # Badge / chart band: enrolled label when present; else model prediction.
    # Canonicalize so folded / legacy labels display as their family.
    display_state = canonicalize_state(enrolled_label or model_state)
    if enrolled_label:
        enrolled_label = canonicalize_state(enrolled_label)
    model_state = canonicalize_state(model_state)
    color = STATE_COLORS.get(display_state, "gray")
    icon = STATE_ICONS.get(display_state, ":material/monitor_heart:")

    has_take = bool(series_points or words or last)
    if not has_take and not recording:
        st.markdown("**Voice monitor**")
        st.caption("The voice monitor appears here once you record.")
        return

    if recording:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge("Recording", icon=":material/fiber_manual_record:", color="red")
            if display_state and display_state != "warming_up":
                st.badge(display_states_label(model_states), icon=icon, color=color)
    elif enrolled_label:
        st.badge(
            f"Enrolled as: {display_states_label(enrolled_label)}",
            icon=icon,
            color=color,
        )

    with st.container():
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Voice monitor**")
            if enrolled_label:
                st.badge(
                    f"Enrolled as: {display_states_label(enrolled_label)}",
                    icon=icon,
                    color=color,
                )
                if model_state and model_state not in ("warming_up", enrolled_label):
                    guess_color = STATE_COLORS.get(model_state, "gray")
                    guess_icon = STATE_ICONS.get(model_state, ":material/psychology:")
                    st.badge(
                        f"Model would have said: {display_states_label(model_states)}",
                        icon=guess_icon,
                        color=guess_color,
                    )
            elif display_state and display_state != "warming_up":
                st.badge(display_states_label(model_states), icon=icon, color=color)
            level = str(intensity_result.get("intensity_label") or "")
            if level and display_state != "warming_up":
                level_color = {
                    "settled": "green",
                    "low": "blue",
                    "moderate": "orange",
                    "high": "red",
                    "mild agitation": "yellow",
                }.get(level, "gray")
                st.badge(level, icon=":material/speed:", color=level_color)
            if intensity_result.get("directed_at_agent") and display_state != "warming_up":
                st.badge(
                    "aimed at the agent",
                    icon=":material/record_voice_over:",
                    color="red",
                )
            if recording:
                st.badge("live", icon=":material/fiber_manual_record:", color="red")
            if score is not None and not enrolled_label and display_state != "warming_up":
                st.caption(f"Score {score} · " + ", ".join(cues))
            elif enrolled_label and score is not None:
                st.caption(
                    f"Model score {score} · " + (", ".join(cues) if cues else "no cues")
                )

        show_dev = deviations if (st.session_state.baseline and deviations) else None
        if show_dev:
            with st.container(horizontal=True):
                st.metric(
                    "Rate vs baseline",
                    f"{show_dev['rate_pct']:+.1f}%",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Pitch vs baseline",
                    f"{show_dev['pitch_pct']:+.1f}%",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Volume vs baseline",
                    f"{show_dev['volume_pct']:+.1f}%",
                    border=True,
                    height="stretch",
                )

        render_aligned_take_monitor(
            series_points=series_points,
            duration_s=duration_s,
            words=words,
            state=display_state,
            phrase=phrase,
        )

        debug_result = None
        if recording and preview:
            debug_result = preview.get("result")
        elif last:
            debug_result = last.get("result")
        render_decision_debug(debug_result if isinstance(debug_result, dict) else None)
