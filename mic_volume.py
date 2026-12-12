"""Per-microphone volume baselines.

Mean loudness depends on the microphone. Pitch and rate stay on the person's
baseline. Spike and fluctuation stay within-take measures compared with the
person's baseline.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

UNKNOWN_LABEL = "Unknown microphone"


def mic_identity(mic_id: str | None, mic_label: str | None) -> tuple[str, str]:
    label = str(mic_label or "").strip() or UNKNOWN_LABEL
    device_id = str(mic_id or "").strip()
    if device_id:
        return f"id:{device_id}", label
    return f"label:{label.lower()}", label


def _mics(baseline: dict[str, Any] | None) -> dict[str, Any]:
    raw = (baseline or {}).get("mic_volumes")
    return dict(raw) if isinstance(raw, dict) else {}


def find_mic_entry(
    baseline: dict[str, Any] | None,
    mic_id: str | None,
    mic_label: str | None,
) -> tuple[str, dict[str, Any] | None]:
    """Return the stored key and entry for this microphone, if any."""
    key, label = mic_identity(mic_id, mic_label)
    mics = _mics(baseline)
    entry = mics.get(key)
    if isinstance(entry, dict):
        return key, entry
    label_l = label.lower()
    if label_l and label_l != UNKNOWN_LABEL.lower():
        for existing_key, existing in mics.items():
            if not isinstance(existing, dict):
                continue
            if str(existing.get("label") or "").strip().lower() == label_l:
                return str(existing_key), existing
    return key, None


def inherit_first_mic(
    baseline: dict[str, Any],
    mic_id: str | None,
    mic_label: str | None,
) -> tuple[dict[str, Any], bool]:
    """
    Give an existing personal volume baseline to the first microphone seen
    after this change, so the mic already in use keeps its learned level.
    Later microphones start without a volume baseline.
    """
    if _mics(baseline):
        return baseline, False
    if baseline.get("volume") in (None, ""):
        return baseline, False
    key, label = mic_identity(mic_id, mic_label)
    if label == UNKNOWN_LABEL and not str(mic_id or "").strip():
        return baseline, False
    updated = dict(baseline)
    updated["mic_volumes"] = {
        key: {
            "label": label,
            "volume": float(baseline.get("volume") or 0.0),
            "sample_count": float(baseline.get("sample_count") or 1.0),
            "inherited": True,
        }
    }
    return updated, True


def baseline_for_mic(
    baseline: dict[str, Any],
    mic_id: str | None,
    mic_label: str | None,
    *,
    take_volume: float | None = None,
) -> tuple[dict[str, Any], bool, str]:
    """
    Copy the person baseline and point mean volume at this microphone.

    When the microphone has no volume baseline, hold mean volume at this
    take's own level so a quieter or louder device is not read as a state.
    """
    key, label = mic_identity(mic_id, mic_label)
    _stored_key, entry = find_mic_entry(baseline, mic_id, mic_label)
    adjusted = dict(baseline)
    ready = bool(
        isinstance(entry, dict)
        and float(entry.get("sample_count") or 0) >= 1
        and entry.get("volume") not in (None, "")
    )
    if ready and isinstance(entry, dict):
        adjusted["volume"] = float(entry.get("volume") or 0.0)
        label = str(entry.get("label") or label)
    elif take_volume is not None:
        adjusted["volume"] = float(take_volume)
    adjusted["mic_key"] = key
    adjusted["mic_label"] = label
    adjusted["mic_ready"] = ready
    return adjusted, ready, label


def remember_mic_volume(
    baseline: dict[str, Any],
    features: dict[str, Any],
    mic_id: str | None = None,
    mic_label: str | None = None,
    *,
    weight: float = 0.28,
) -> dict[str, Any]:
    """Blend a normal take's mean volume into this microphone's baseline."""
    mic_id = mic_id if mic_id is not None else features.get("mic_id")
    mic_label = mic_label if mic_label is not None else features.get("mic_label")
    key, label = mic_identity(
        str(mic_id) if mic_id is not None else None,
        str(mic_label) if mic_label is not None else None,
    )
    if label == UNKNOWN_LABEL and not str(mic_id or "").strip():
        return baseline
    stored_key, entry = find_mic_entry(baseline, str(mic_id or ""), label)
    updated = dict(baseline)
    mics = _mics(baseline)
    volume = float(features.get("volume") or 0.0)
    if isinstance(entry, dict) and float(entry.get("sample_count") or 0) >= 1:
        prior = float(entry.get("volume") or volume)
        w = min(max(float(weight), 0.05), 0.5)
        blended = (1.0 - w) * prior + w * volume
        count = float(entry.get("sample_count") or 1.0) + 1.0
        target = stored_key
    else:
        blended = volume
        count = 1.0
        target = key
    mics[target] = {
        "label": label,
        "volume": round(blended, 5),
        "sample_count": count,
    }
    # Keep a new device id pointed at the same learned level.
    if target != key:
        mics[key] = dict(mics[target])
    updated["mic_volumes"] = mics
    return updated


def seed_mic_volumes(
    baseline: dict[str, Any],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Average normal-sample volume separately for each microphone."""
    groups: dict[str, dict[str, Any]] = {}
    for sample in samples:
        key, label = mic_identity(sample.get("mic_id"), sample.get("mic_label"))
        if label == UNKNOWN_LABEL and not str(sample.get("mic_id") or "").strip():
            continue
        bucket = groups.setdefault(key, {"label": label, "volumes": []})
        if sample.get("volume") is not None:
            bucket["volumes"].append(float(sample["volume"]))
    if not groups:
        return baseline
    updated = dict(baseline)
    mics = _mics(baseline)
    for key, bucket in groups.items():
        volumes = bucket["volumes"]
        if not volumes:
            continue
        mics[key] = {
            "label": bucket["label"],
            "volume": round(sum(volumes) / len(volumes), 5),
            "sample_count": float(len(volumes)),
        }
    updated["mic_volumes"] = mics
    return updated


def apply_unready_mic_caution(result: dict[str, Any], label: str) -> dict[str, Any]:
    """Lower confidence while a new microphone has no volume baseline."""
    out = deepcopy(result)
    out["temperature"] = round(float(out.get("temperature") or 1.0) * 1.2, 3)
    out["confidence"] = round(float(out.get("confidence") or 0.0) * 0.7, 3)
    cues = list(out.get("cues") or [])
    cues.append(
        f"new microphone ({label}): volume held until a normal take is recorded on it"
    )
    out["cues"] = cues
    out["mic_ready"] = False
    return out


def annotate_mic(
    result: dict[str, Any],
    *,
    label: str,
    ready: bool,
    mic_id: str | None = None,
) -> dict[str, Any]:
    result["mic_label"] = label
    result["mic_ready"] = ready
    result["mic_id"] = mic_id or ""
    return result
