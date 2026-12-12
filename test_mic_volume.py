"""Checks for per-microphone volume baselines."""

from __future__ import annotations

from mic_volume import (
    baseline_for_mic,
    inherit_first_mic,
    remember_mic_volume,
    seed_mic_volumes,
)
from state_classifier import classify_state, default_thresholds
from voice_features import blend_baseline

BASELINE = {
    "rate": 140.0,
    "pitch": 180.0,
    "volume": 0.10,
    "pitch_stability": 0.10,
    "volume_spike": 1.3,
    "volume_fluctuation": 0.3,
    "sample_count": 8.0,
}


def test_known_mic_uses_its_own_volume() -> None:
    baseline = dict(BASELINE)
    baseline["mic_volumes"] = {
        "id:airpods": {"label": "AirPods", "volume": 0.04, "sample_count": 3},
        "id:webcam": {"label": "Webcam", "volume": 0.16, "sample_count": 2},
    }
    adjusted, ready, label = baseline_for_mic(baseline, "webcam", "Webcam")
    assert ready is True
    assert label == "Webcam"
    assert adjusted["volume"] == 0.16
    assert adjusted["pitch"] == 180.0
    assert adjusted["rate"] == 140.0
    assert adjusted["volume_spike"] == 1.3


def test_same_label_matches_when_device_id_changes() -> None:
    baseline = dict(BASELINE)
    baseline["mic_volumes"] = {
        "id:old": {"label": "Bose earbuds", "volume": 0.07, "sample_count": 2},
    }
    adjusted, ready, label = baseline_for_mic(baseline, "new", "Bose earbuds")
    assert ready is True
    assert label == "Bose earbuds"
    assert adjusted["volume"] == 0.07


def test_unknown_mic_holds_mean_volume() -> None:
    baseline = dict(BASELINE)
    baseline["mic_volumes"] = {
        "id:airpods": {"label": "AirPods", "volume": 0.04, "sample_count": 3},
    }
    adjusted, ready, label = baseline_for_mic(
        baseline,
        "car",
        "Car microphone",
        take_volume=0.22,
    )
    assert ready is False
    assert label == "Car microphone"
    assert adjusted["volume"] == 0.22


def test_first_seen_mic_inherits_existing_person_volume() -> None:
    updated, changed = inherit_first_mic(dict(BASELINE), "airpods", "AirPods")
    assert changed is True
    adjusted, ready, _label = baseline_for_mic(updated, "airpods", "AirPods")
    assert ready is True
    assert adjusted["volume"] == 0.10
    later, ready_later, _ = baseline_for_mic(
        updated,
        "webcam",
        "Webcam",
        take_volume=0.2,
    )
    assert ready_later is False
    assert later["volume"] == 0.2


def test_normal_take_teaches_a_new_mic() -> None:
    baseline = dict(BASELINE)
    baseline["mic_volumes"] = {
        "id:airpods": {"label": "AirPods", "volume": 0.04, "sample_count": 3},
    }
    learned = remember_mic_volume(
        baseline,
        {"volume": 0.18, "mic_id": "webcam", "mic_label": "Webcam"},
    )
    adjusted, ready, _ = baseline_for_mic(learned, "webcam", "Webcam")
    assert ready is True
    assert adjusted["volume"] == 0.18
    airpods, air_ready, _ = baseline_for_mic(learned, "airpods", "AirPods")
    assert air_ready is True
    assert airpods["volume"] == 0.04


def test_seed_keeps_each_mic_separate() -> None:
    seeded = seed_mic_volumes(
        dict(BASELINE),
        [
            {"volume": 0.04, "mic_id": "airpods", "mic_label": "AirPods"},
            {"volume": 0.06, "mic_id": "airpods", "mic_label": "AirPods"},
            {"volume": 0.20, "mic_id": "webcam", "mic_label": "Webcam"},
        ],
    )
    air, _, _ = baseline_for_mic(seeded, "airpods", "AirPods")
    cam, _, _ = baseline_for_mic(seeded, "webcam", "Webcam")
    assert air["volume"] == 0.05
    assert cam["volume"] == 0.20


def test_blend_keeps_mic_volumes() -> None:
    baseline = dict(BASELINE)
    baseline["mic_volumes"] = {
        "id:airpods": {"label": "AirPods", "volume": 0.04, "sample_count": 3},
    }
    blended = blend_baseline(
        baseline,
        {
            "rate": 140.0,
            "pitch": 180.0,
            "volume": 0.11,
            "pitch_stability": 0.10,
            "volume_spike": 1.3,
            "volume_fluctuation": 0.3,
        },
    )
    assert blended["mic_volumes"]["id:airpods"]["volume"] == 0.04


def test_quieter_mic_is_not_a_state_when_compared_on_its_baseline() -> None:
    person = dict(BASELINE)
    person["mic_volumes"] = {
        "id:airpods": {"label": "AirPods", "volume": 0.10, "sample_count": 4},
        "id:webcam": {"label": "Webcam", "volume": 0.04, "sample_count": 3},
    }
    features = {
        "rate": 140.0,
        "pitch": 180.0,
        "volume": 0.04,
        "pitch_stability": 0.10,
        "volume_spike": 1.3,
        "volume_fluctuation": 0.3,
    }
    wrong = classify_state(features, person, default_thresholds())
    mic_base, ready, _ = baseline_for_mic(person, "webcam", "Webcam")
    assert ready is True
    right = classify_state(features, mic_base, default_thresholds())
    assert abs(float(right["deviations"]["volume_pct"])) < abs(
        float(wrong["deviations"]["volume_pct"])
    )


def main() -> None:
    tests = [
        test_known_mic_uses_its_own_volume,
        test_same_label_matches_when_device_id_changes,
        test_unknown_mic_holds_mean_volume,
        test_first_seen_mic_inherits_existing_person_volume,
        test_normal_take_teaches_a_new_mic,
        test_seed_keeps_each_mic_separate,
        test_blend_keeps_mic_volumes,
        test_quieter_mic_is_not_a_state_when_compared_on_its_baseline,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    if failed:
        raise SystemExit(f"{failed} mic volume check(s) failed")
    print(f"all {len(tests)} passed")


if __name__ == "__main__":
    main()
