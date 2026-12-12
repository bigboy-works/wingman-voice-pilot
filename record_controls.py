"""
Large labeled Start / Stop recording via CCv2 MediaRecorder.

Custom CCv2 recorder — Start and Stop are full-width labeled text buttons
(SVG icon + text). Returns WAV bytes when Stop lands. No ambiguous mic/delete icons.
"""

from __future__ import annotations

import base64
from typing import Any

import streamlit as st

_RECORDER_HTML = """
<div class="wm-rec" part="root">
  <div class="wm-status" id="status">Ready to record</div>
  <button type="button" class="wm-btn wm-primary" id="start" aria-label="Start recording">
    <svg class="wm-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path fill="currentColor" d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2z"/>
    </svg>
    Start recording
  </button>
  <button type="button" class="wm-btn wm-stop" id="stop" hidden aria-label="Stop recording">
    <svg class="wm-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path fill="currentColor" d="M6 6h12v12H6z"/>
    </svg>
    Stop recording
  </button>
  <button type="button" class="wm-btn wm-secondary" id="cancel" hidden aria-label="Cancel recording">
    Cancel
  </button>
  <p class="wm-hint" id="hint"></p>
  <p class="wm-err" id="err" role="alert"></p>
</div>
"""

_RECORDER_CSS = """
.wm-rec {
  display: flex;
  flex-direction: column;
  gap: 0.65rem;
  font-family: var(--st-font, "IBM Plex Sans", system-ui, sans-serif);
  color: var(--st-text-color, #0f172a);
}
.wm-status {
  font-weight: 600;
  font-size: 1rem;
}
.wm-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  width: 100%;
  min-height: 3.25rem;
  padding: 0.85rem 1.1rem;
  border-radius: 0.4rem;
  border: 1px solid #94a3b8;
  font-size: 1.05rem;
  font-weight: 600;
  cursor: pointer;
  line-height: 1.2;
}
.wm-btn:focus-visible {
  outline: 3px solid #0d9488;
  outline-offset: 2px;
}
.wm-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
.wm-primary {
  background: #0d9488;
  border-color: #0f766e;
  color: #ffffff;
}
.wm-primary:hover:not(:disabled) {
  background: #0f766e;
}
.wm-stop {
  background: #be123c;
  border-color: #9f1239;
  color: #ffffff;
}
.wm-stop:hover:not(:disabled) {
  background: #9f1239;
}
.wm-secondary {
  background: #e2e8f0;
  color: #0f172a;
}
.wm-secondary:hover:not(:disabled) {
  background: #cbd5e1;
}
.wm-icon {
  width: 1.25rem;
  height: 1.25rem;
  flex-shrink: 0;
}
.wm-hint {
  margin: 0;
  font-size: 0.9rem;
  color: #475569;
}
.wm-err {
  margin: 0;
  font-size: 0.9rem;
  color: #be123c;
  min-height: 1.2em;
}
.wm-rec[data-recording="true"] .wm-status {
  color: #be123c;
}
"""

_RECORDER_JS = """
export default function (component) {
  const { data, parentElement, setStateValue, setTriggerValue } = component
  const root = parentElement.querySelector(".wm-rec")
  const status = parentElement.querySelector("#status")
  const startBtn = parentElement.querySelector("#start")
  const stopBtn = parentElement.querySelector("#stop")
  const cancelBtn = parentElement.querySelector("#cancel")
  const hint = parentElement.querySelector("#hint")
  const err = parentElement.querySelector("#err")
  if (!root || !status || !startBtn || !stopBtn || !cancelBtn || !hint || !err) return

  const startLabel = (data && data.start_label) || "Start recording"
  const stopLabel = (data && data.stop_label) || "Stop recording"
  const stopHint = (data && data.stop_hint) || "Speak now — press Stop recording when finished"
  const sampleRate = Number((data && data.sample_rate) || 16000)

  const micSvg =
    '<svg class="wm-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path fill="currentColor" d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2z"/></svg>'
  const stopSvg =
    '<svg class="wm-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path fill="currentColor" d="M6 6h12v12H6z"/></svg>'
  startBtn.innerHTML = micSvg + " " + startLabel
  stopBtn.innerHTML = stopSvg + " " + stopLabel
  startBtn.setAttribute("aria-label", startLabel)
  stopBtn.setAttribute("aria-label", stopLabel)

  // Persist across soft re-renders of the same mount host.
  const state = parentElement._wmState || {
    recording: false,
    mediaStream: null,
    audioContext: null,
    processor: null,
    source: null,
    chunks: [],
    liveTimer: null,
    liveSeq: 0,
  }
  parentElement._wmState = state

  function clearLiveTimer() {
    if (state.liveTimer) {
      clearInterval(state.liveTimer)
      state.liveTimer = null
    }
  }

  function emitLiveSnapshot() {
    if (!state.recording || !state.chunks || !state.chunks.length) return
    const rate = (state.audioContext && state.audioContext.sampleRate) || sampleRate
    const samples = mergeChunks(state.chunks)
    if (samples.length < rate * 0.35) return
    // Analyze a trailing window so live updates stay light.
    const maxSamples = Math.floor(rate * 4)
    const slice =
      samples.length > maxSamples
        ? samples.subarray(samples.length - maxSamples)
        : samples
    state.liveSeq = (state.liveSeq || 0) + 1
    setStateValue("live_snapshot", {
      wav_b64: encodeWav(slice, rate),
      sample_rate: rate,
      duration_s: samples.length / rate,
      preview_s: slice.length / rate,
      seq: state.liveSeq,
      mic_id: state.micId || "",
      mic_label: state.micLabel || "Unknown microphone",
    })
  }

  function setIdleUi(message) {
    state.recording = false
    root.dataset.recording = "false"
    status.textContent = message || "Ready to record"
    hint.textContent = ""
    startBtn.hidden = false
    stopBtn.hidden = true
    cancelBtn.hidden = true
    startBtn.disabled = false
    stopBtn.disabled = false
    cancelBtn.disabled = false
    clearLiveTimer()
    setStateValue("recording", false)
    setStateValue("live_snapshot", null)
  }

  function setRecordingUi() {
    state.recording = true
    root.dataset.recording = "true"
    status.textContent = "Recording…"
    hint.textContent = stopHint
    err.textContent = ""
    startBtn.hidden = true
    stopBtn.hidden = false
    cancelBtn.hidden = false
    setStateValue("recording", true)
    clearLiveTimer()
    // Push acoustic previews while Start is active (~1 Hz).
    state.liveTimer = setInterval(emitLiveSnapshot, 1000)
    setTimeout(emitLiveSnapshot, 450)
  }

  function cleanupAudio() {
    clearLiveTimer()
    try {
      if (state.processor) {
        state.processor.onaudioprocess = null
        state.processor.disconnect()
      }
      if (state.source) state.source.disconnect()
      if (state.audioContext) state.audioContext.close()
    } catch (e) {}
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop())
    }
    state.processor = null
    state.source = null
    state.audioContext = null
    state.mediaStream = null
    state.chunks = []
  }

  function mergeChunks(chunks) {
    let len = 0
    for (const c of chunks) len += c.length
    const out = new Float32Array(len)
    let offset = 0
    for (const c of chunks) {
      out.set(c, offset)
      offset += c.length
    }
    return out
  }

  function encodeWav(float32, rate) {
    const buffer = new ArrayBuffer(44 + float32.length * 2)
    const view = new DataView(buffer)
    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i))
    }
    writeStr(0, "RIFF")
    view.setUint32(4, 36 + float32.length * 2, true)
    writeStr(8, "WAVE")
    writeStr(12, "fmt ")
    view.setUint32(16, 16, true)
    view.setUint16(20, 1, true)
    view.setUint16(22, 1, true)
    view.setUint32(24, rate, true)
    view.setUint32(28, rate * 2, true)
    view.setUint16(32, 2, true)
    view.setUint16(34, 16, true)
    writeStr(36, "data")
    view.setUint32(40, float32.length * 2, true)
    let idx = 44
    for (let i = 0; i < float32.length; i++, idx += 2) {
      let s = Math.max(-1, Math.min(1, float32[i]))
      view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true)
    }
    const bytes = new Uint8Array(buffer)
    let binary = ""
    const chunk = 0x8000
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk))
    }
    return btoa(binary)
  }

  async function startRecording() {
    err.textContent = ""
    startBtn.disabled = true
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Microphone access is not available in this browser.")
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      })
      const track = stream.getAudioTracks()[0]
      const settings = track && track.getSettings ? track.getSettings() : {}
      state.micLabel = (track && track.label) || "Unknown microphone"
      state.micId = (settings && settings.deviceId) || ""
      const AudioCtx = window.AudioContext || window.webkitAudioContext
      const ctx = new AudioCtx({ sampleRate: sampleRate })
      const source = ctx.createMediaStreamSource(stream)
      const processor = ctx.createScriptProcessor(4096, 1, 1)
      const chunks = []
      processor.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0)
        chunks.push(new Float32Array(input))
      }
      const mute = ctx.createGain()
      mute.gain.value = 0
      source.connect(processor)
      processor.connect(mute)
      mute.connect(ctx.destination)
      state.mediaStream = stream
      state.audioContext = ctx
      state.source = source
      state.processor = processor
      state.chunks = chunks
      setRecordingUi()
    } catch (e) {
      cleanupAudio()
      setIdleUi("Ready to record")
      err.textContent = (e && e.message) || "Could not start the microphone."
      setStateValue("error", err.textContent)
      startBtn.disabled = false
    }
  }

  function finishRecording(emitClip) {
    stopBtn.disabled = true
    cancelBtn.disabled = true
    const chunks = state.chunks.slice()
    const rate = (state.audioContext && state.audioContext.sampleRate) || sampleRate
    cleanupAudio()
    if (emitClip && chunks.length) {
      const samples = mergeChunks(chunks)
      if (samples.length > rate * 0.15) {
        const wavB64 = encodeWav(samples, rate)
        setTriggerValue("clip", {
          wav_b64: wavB64,
          sample_rate: rate,
          duration_s: samples.length / rate,
          mic_id: state.micId || "",
          mic_label: state.micLabel || "Unknown microphone",
        })
      } else {
        err.textContent = "That take was too short — try again."
      }
    }
    setIdleUi("Ready to record")
  }

  startBtn.onclick = () => {
    startRecording()
  }
  stopBtn.onclick = () => {
    finishRecording(true)
  }
  cancelBtn.onclick = () => {
    cleanupAudio()
    setIdleUi("Ready to record")
    setTriggerValue("cancelled", true)
  }

  // Hydrate labels each run; do not interrupt an active recording.
  if (state.recording) {
    root.dataset.recording = "true"
    status.textContent = "Recording…"
    hint.textContent = stopHint
    startBtn.hidden = true
    stopBtn.hidden = false
    cancelBtn.hidden = false
  } else {
    root.dataset.recording = "false"
    status.textContent = "Ready to record"
    hint.textContent = ""
    startBtn.hidden = false
    stopBtn.hidden = true
    cancelBtn.hidden = true
  }
}
"""

_VOICE_RECORDER = st.components.v2.component(
    "wingman.voice_recorder",
    html=_RECORDER_HTML,
    css=_RECORDER_CSS,
    js=_RECORDER_JS,
    isolate_styles=True,
)


def _fp_key(key: str) -> str:
    return f"_rec_clip_fp_{key}"


def _sync_recording_flag(key: str, result: Any) -> None:
    recording = bool(getattr(result, "recording", False))
    st.session_state.is_recording = recording
    st.session_state[f"_rec_recording_{key}"] = recording
    if not recording:
        # Clear stale live preview when idle unless a final take just landed.
        if st.session_state.get("live_preview_source") == "stream":
            st.session_state.live_preview = None
            st.session_state.live_preview_source = None


def _ingest_live_snapshot(key: str, result: Any) -> None:
    """Decode trailing-window WAV from the recorder and stash for the monitor."""
    snap = getattr(result, "live_snapshot", None)
    if not snap or not isinstance(snap, dict):
        return
    seq = snap.get("seq")
    if seq is not None and st.session_state.get(f"_live_seq_{key}") == seq:
        return
    wav_b64 = snap.get("wav_b64")
    if not isinstance(wav_b64, str) or not wav_b64:
        return
    try:
        wav_bytes = base64.b64decode(wav_b64)
    except Exception:
        return
    st.session_state[f"_live_seq_{key}"] = seq
    st.session_state.live_snapshot_bytes = wav_bytes
    st.session_state.live_snapshot_meta = {
        "duration_s": snap.get("duration_s"),
        "preview_s": snap.get("preview_s"),
        "sample_rate": snap.get("sample_rate"),
        "seq": seq,
        "mic_id": snap.get("mic_id") or "",
        "mic_label": snap.get("mic_label") or "Unknown microphone",
    }
    st.session_state.active_mic_id = snap.get("mic_id") or ""
    st.session_state.active_mic_label = snap.get("mic_label") or "Unknown microphone"
    st.session_state.live_snapshot_pending = True


def capture_audio_clip(
    *,
    key: str,
    start_label: str = "Start recording",
    stop_hint: str = "Speak now — press Stop recording when finished",
    sample_rate: int = 16000,
) -> bytes | None:
    """
    Render large Start / Stop recording buttons.

    Returns WAV bytes once when the tester presses Stop recording on a new clip.
    While recording, also streams trailing-window snapshots into session_state
    for live monitor updates (`live_snapshot_bytes` / `live_snapshot_pending`).
    """

    def _on_recording_change() -> None:
        host = st.session_state.get(key)
        recording = bool(getattr(host, "recording", False))
        st.session_state.is_recording = recording
        if not recording and st.session_state.get("live_preview_source") == "stream":
            st.session_state.live_preview = None
            st.session_state.live_preview_source = None

    def _on_live_snapshot_change() -> None:
        host = st.session_state.get(key)
        if host is not None:
            _ingest_live_snapshot(key, host)

    with st.container(border=True):
        result = _VOICE_RECORDER(
            key=key,
            data={
                "start_label": start_label,
                "stop_label": "Stop recording",
                "stop_hint": stop_hint,
                "sample_rate": sample_rate,
            },
            on_recording_change=_on_recording_change,
            on_live_snapshot_change=_on_live_snapshot_change,
            on_error_change=lambda: None,
            on_clip_change=lambda: None,
            on_cancelled_change=lambda: None,
            width="stretch",
        )

    _sync_recording_flag(key, result)
    _ingest_live_snapshot(key, result)

    clip: Any = getattr(result, "clip", None)
    if not clip or not isinstance(clip, dict):
        return None

    wav_b64 = clip.get("wav_b64")
    if not isinstance(wav_b64, str) or not wav_b64:
        return None

    fingerprint = f"{len(wav_b64)}:{wav_b64[:24]}"
    if st.session_state.get(_fp_key(key)) == fingerprint:
        return None
    st.session_state[_fp_key(key)] = fingerprint
    st.session_state.last_clip_mic_id = str(clip.get("mic_id") or "")
    st.session_state.last_clip_mic_label = str(
        clip.get("mic_label") or "Unknown microphone"
    )
    st.session_state.active_mic_id = st.session_state.last_clip_mic_id
    st.session_state.active_mic_label = st.session_state.last_clip_mic_label

    try:
        return base64.b64decode(wav_b64)
    except Exception:
        st.error("Could not decode that recording. Try again.", icon=":material/error:")
        return None
