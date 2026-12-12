"""Acoustic feature extraction from short mic clips."""

from __future__ import annotations

import io
from typing import Any

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16_000


def load_audio_bytes(
    data: bytes,
    *,
    target_sr: int = TARGET_SR,
    peak_normalize: bool = False,
) -> tuple[np.ndarray, int]:
    """Load WAV/PCM bytes from a mic clip into a mono float32 array."""
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    y = y.astype(np.float32, copy=False)
    if peak_normalize:
        # Pitch / onset estimators are more stable on peak-normalized clips.
        # Volume must NOT use this path — otherwise loudness collapses toward
        # a constant and couples visually with other normalized cues.
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1e-6:
            y = y / peak * 0.95
    return y, sr


def _speaking_rate_proxy(y: np.ndarray, sr: int) -> float:
    """Estimate speaking rate (words/min proxy) from onset density."""
    duration = len(y) / sr if sr else 0.0
    if duration < 0.15:
        return 0.0
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        units="time",
        backtrack=True,
    )
    # Onsets ≈ syllable-ish events; ~1.5 syllables/word for English speech.
    syllables_per_min = (len(onsets) / duration) * 60.0
    return float(syllables_per_min / 1.5)


def _pitch_stats(y: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (mean f0 Hz, pitch instability = cv of voiced f0)."""
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    voiced = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]
    voiced = voiced[~np.isnan(voiced)] if voiced is not None else np.array([])
    if voiced.size < 3:
        # Fallback for very short/noisy clips.
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        idx = magnitudes.argmax(axis=0)
        track = pitches[idx, np.arange(pitches.shape[1])]
        track = track[track > 0]
        if track.size < 3:
            return 0.0, 0.0
        mean_p = float(np.mean(track))
        std_p = float(np.std(track))
        return mean_p, (std_p / mean_p) if mean_p > 1e-6 else 0.0

    mean_p = float(np.mean(voiced))
    std_p = float(np.std(voiced))
    instability = (std_p / mean_p) if mean_p > 1e-6 else 0.0
    return mean_p, float(instability)


def _volume_stats(y: np.ndarray, sr: int) -> tuple[float, float, float]:
    """
    Return (rms mean, volume spike index, volume fluctuation cv).

    `y` should be the natural-gain waveform (not peak-normalized) so loudness
    stays independent of the pitch/onset normalization path.
    """
    frame = max(int(0.025 * sr), 1)
    hop = max(int(0.010 * sr), 1)
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    if rms.size == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(rms))
    max_v = float(np.max(rms))
    std_v = float(np.std(rms))
    spike = (max_v / mean_v) if mean_v > 1e-8 else 0.0
    fluctuation = (std_v / mean_v) if mean_v > 1e-8 else 0.0
    return mean_v, float(spike), float(fluctuation)


def extract_features(
    data: bytes,
    *,
    transcript: str | None = None,
    target_sr: int = TARGET_SR,
) -> dict[str, Any]:
    """
    Extract baseline-comparable acoustic features from a clip.

    Returns rate (wpm proxy), pitch (Hz), volume (RMS), plus stability proxies.
    If a transcript is provided, rate is refined with word count / duration.

    Independence notes:
    - volume ← RMS on natural-gain audio
    - pitch ← pyin / piptrack F0 on peak-normalized audio
    - rate ← onset density (optionally blended with transcript WPM)
    They are separate estimators; speech can still move them together acoustically.
    """
    y_raw, sr = load_audio_bytes(data, target_sr=target_sr, peak_normalize=False)
    y_norm, _ = load_audio_bytes(data, target_sr=target_sr, peak_normalize=True)
    duration = float(len(y_raw) / sr) if sr else 0.0

    rate = _speaking_rate_proxy(y_norm, sr)
    if transcript:
        words = [w for w in transcript.strip().split() if w]
        if words and duration > 0.2:
            lexical_wpm = (len(words) / duration) * 60.0
            # Blend acoustic + lexical when both are available.
            rate = 0.45 * rate + 0.55 * lexical_wpm

    pitch, pitch_stability = _pitch_stats(y_norm, sr)
    volume, volume_spike, volume_fluctuation = _volume_stats(y_raw, sr)

    return {
        "duration_s": round(duration, 3),
        "rate": round(rate, 2),
        "pitch": round(pitch, 2),
        "volume": round(volume, 5),
        "pitch_stability": round(pitch_stability, 4),
        "volume_spike": round(volume_spike, 3),
        "volume_fluctuation": round(volume_fluctuation, 4),
    }


def _pct_vs_baseline(value: float, baseline_value: float) -> float:
    base = float(baseline_value or 0.0)
    if abs(base) < 1e-9:
        return 0.0
    return round(100.0 * (float(value) - base) / abs(base), 1)


def extract_feature_timeseries(
    data: bytes,
    *,
    baseline: dict[str, Any] | None = None,
    target_sr: int = TARGET_SR,
    hop_s: float = 0.10,
    win_s: float = 0.40,
) -> dict[str, Any]:
    """
    Sliding-window rate / pitch / volume vs seconds into the clip.

    Used by the live monitor so ECG traces and word timings share one time axis.
    """
    y_raw, sr = load_audio_bytes(data, target_sr=target_sr, peak_normalize=False)
    y_norm, _ = load_audio_bytes(data, target_sr=target_sr, peak_normalize=True)
    n = int(y_raw.size)
    duration = float(n / sr) if sr else 0.0
    if duration < 0.2 or sr <= 0:
        return {"duration_s": duration, "points": []}

    hop = max(int(hop_s * sr), 1)
    win = max(int(win_s * sr), hop)
    base = baseline or {}

    # Precompute pitch track once (expensive) then average per window.
    f0, voiced_flag, _ = librosa.pyin(
        y_norm,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    # pyin frame times
    pitch_hop = 512  # librosa.pyin default hop_length
    pitch_times = librosa.frames_to_time(
        np.arange(len(f0) if f0 is not None else 0),
        sr=sr,
        hop_length=pitch_hop,
    )

    onset_env = librosa.onset.onset_strength(y=y_norm, sr=sr)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        units="frames",
        backtrack=True,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr) if len(onset_frames) else np.array([])

    frame = max(int(0.025 * sr), 1)
    rms_hop = max(int(0.010 * sr), 1)
    rms = librosa.feature.rms(y=y_raw, frame_length=frame, hop_length=rms_hop)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=rms_hop)

    points: list[dict[str, float]] = []
    t = 0.0
    while t + win_s * 0.5 <= duration + 1e-6:
        t0 = t
        t1 = min(t + win_s, duration)
        center = 0.5 * (t0 + t1)

        # Volume: mean RMS in window on natural-gain audio.
        if rms_times.size:
            mask_v = (rms_times >= t0) & (rms_times < t1)
            vol = float(np.mean(rms[mask_v])) if np.any(mask_v) else float(np.mean(rms))
        else:
            i0 = int(t0 * sr)
            i1 = max(int(t1 * sr), i0 + 1)
            seg = y_raw[i0:i1]
            vol = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0

        # Pitch: mean voiced f0 in window.
        pitch = 0.0
        if f0 is not None and pitch_times.size:
            mask_p = (pitch_times >= t0) & (pitch_times < t1)
            if voiced_flag is not None:
                mask_p = mask_p & np.asarray(voiced_flag, dtype=bool)
            vals = f0[mask_p]
            vals = vals[~np.isnan(vals)] if vals is not None else np.array([])
            if vals.size:
                pitch = float(np.mean(vals))

        # Rate: local onset density → wpm proxy.
        if onset_times.size:
            count = int(np.sum((onset_times >= t0) & (onset_times < t1)))
        else:
            count = 0
        local_dur = max(t1 - t0, 1e-3)
        rate = float((count / local_dur) * 60.0 / 1.5)

        points.append(
            {
                "t_s": round(center, 2),
                "rate": round(rate, 2),
                "pitch": round(pitch, 2),
                "volume": round(vol, 5),
                "rate_pct": _pct_vs_baseline(rate, base.get("rate") or 0.0),
                "pitch_pct": _pct_vs_baseline(pitch, base.get("pitch") or 0.0),
                "volume_pct": _pct_vs_baseline(vol, base.get("volume") or 0.0),
            }
        )
        t += hop_s

    return {"duration_s": round(duration, 3), "points": points}


FEATURE_KEYS = (
    "rate",
    "pitch",
    "volume",
    "pitch_stability",
    "volume_spike",
    "volume_fluctuation",
)


def average_features(samples: list[dict[str, Any]]) -> dict[str, float]:
    """Mean of numeric feature keys across warm-up samples."""
    out: dict[str, float] = {}
    for key in FEATURE_KEYS:
        vals = [float(s[key]) for s in samples if s.get(key) is not None]
        out[key] = float(np.mean(vals)) if vals else 0.0
    out["sample_count"] = float(len(samples))
    return out


def blend_baseline(
    baseline: dict[str, Any],
    features: dict[str, Any],
    *,
    weight: float = 0.28,
) -> dict[str, float]:
    """
    Pull personal baseline toward a corrected-normal take.

    weight is the fraction of the new take mixed in (rest keeps prior baseline).
    """
    w = min(max(float(weight), 0.05), 0.5)
    out: dict[str, float] = {}
    for key in FEATURE_KEYS:
        old = float(baseline.get(key) or 0.0)
        new = float(features.get(key) or 0.0)
        out[key] = round((1.0 - w) * old + w * new, 5)
    prior_n = float(baseline.get("sample_count") or 1.0)
    out["sample_count"] = prior_n + 1.0
    # Per-microphone volume baselines travel with the person baseline.
    if isinstance(baseline.get("mic_volumes"), dict):
        out["mic_volumes"] = baseline["mic_volumes"]
    if baseline.get("feedback_samples") is not None:
        out["feedback_samples"] = float(baseline.get("feedback_samples") or 0.0)
    return out
