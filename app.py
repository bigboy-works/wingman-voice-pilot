import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(page_title="Wingman Voice Pilot", layout="wide")

st.title("Wingman Voice Pilot")
st.caption("Live rate / pitch / volume → baseline → state → calibration loop")

# --- Session state ---
if "baseline" not in st.session_state:
    st.session_state.baseline = None
if "log" not in st.session_state:
    st.session_state.log = []
if "history" not in st.session_state:
    st.session_state.history = []

# --- Sidebar ---
st.sidebar.header("Controls")
mode = st.sidebar.radio("Input", ["Upload file", "Simulate"])
expected = st.sidebar.selectbox("Expected state (for logging)", ["normal", "rushed", "nervous", "flat"])
note = st.sidebar.text_input("Note")

def extract_features(y, sr):
    # Placeholder — replace with real librosa extraction
    rate = np.random.uniform(120, 180)          # words/min proxy
    pitch = np.random.uniform(80, 220)          # Hz
    volume = np.random.uniform(0.1, 0.8)        # RMS
    return {"rate": rate, "pitch": pitch, "volume": volume}

def classify(features, baseline):
    if baseline is None:
        return "baseline"
    # Simple deviation rules (tune later)
    r_dev = (features["rate"] - baseline["rate"]) / baseline["rate"]
    p_dev = (features["pitch"] - baseline["pitch"]) / baseline["pitch"]
    v_dev = (features["volume"] - baseline["volume"]) / baseline["volume"]
    if r_dev > 0.25 and v_dev > 0.15:
        return "rushed"
    if p_dev > 0.2 and r_dev > 0.1:
        return "nervous"
    if v_dev < -0.2 and r_dev < -0.1:
        return "flat"
    return "normal"

# --- Main ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("User Signals")
    if mode == "Upload file":
        uploaded = st.file_uploader("Audio clip", type=["wav", "mp3", "m4a"])
        if uploaded:
            # In real version: load with librosa / soundfile
            features = extract_features(None, 16000)
            state = classify(features, st.session_state.baseline)
            st.session_state.history.append(features)
            st.metric("State", state)
            st.json(features)
    else:
        if st.button("Generate sample"):
            features = extract_features(None, 16000)
            state = classify(features, st.session_state.baseline)
            st.session_state.history.append(features)
            st.metric("State", state)
            st.json(features)

    # Baseline setter
    if st.button("Set current as baseline") and st.session_state.history:
        st.session_state.baseline = st.session_state.history[-1]
        st.success("Baseline locked")

with col2:
    st.subheader("Agent Call + Calibration")
    if st.session_state.history:
        last = st.session_state.history[-1]
        state = classify(last, st.session_state.baseline)
        st.info(f"Call made: switched style based on {state}")
        st.write("Reaction observed: (next turn)")
        st.write("Calibration: temporary → promote / discard")

# --- Timeline ---
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    fig = go.Figure()
    for col in ["rate", "pitch", "volume"]:
        fig.add_trace(go.Scatter(y=df[col], name=col, mode="lines+markers"))
    st.plotly_chart(fig, use_container_width=True)

# --- Logging ---
if st.button("Log this take"):
    entry = {
        "ts": datetime.now().isoformat(),
        "expected": expected,
        "note": note,
        "features": st.session_state.history[-1] if st.session_state.history else None,
        "state": classify(st.session_state.history[-1], st.session_state.baseline) if st.session_state.history else None,
    }
    st.session_state.log.append(entry)
    pd.DataFrame(st.session_state.log).to_csv("pilot_log.csv", index=False)
    st.success("Logged")

st.sidebar.write(f"Baseline set: {st.session_state.baseline is not None}")
st.sidebar.write(f"Takes logged: {len(st.session_state.log)}")
