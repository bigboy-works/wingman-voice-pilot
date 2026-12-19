"""Regression checks for sad / frustrated polarity (no pytest required)."""

from __future__ import annotations

from state_classifier import classify_state, default_thresholds

# Youth-ish higher pitch baseline — mild dips must not look "sad".
BASELINE = {
    "rate": 140.0,
    "pitch": 180.0,
    "volume": 0.10,
    "pitch_stability": 0.10,
    "volume_spike": 1.3,
    "volume_fluctuation": 0.3,
}
TH = default_thresholds()


def _run(features: dict, transcript: str | None = None) -> str:
    return classify_state(features, BASELINE, TH, transcript=transcript)["state"]


def test_frustrated_keyword_not_sad() -> None:
    """High energy + saying 'frustrated' must not land on sad."""
    feats = {
        "rate": 165.0,
        "pitch": 200.0,
        "volume": 0.13,
        "pitch_stability": 0.18,
        "volume_spike": 1.85,
        "volume_fluctuation": 0.35,
    }
    tr = "I'm super frustrated in what you're trying to tell me to do"
    state = _run(feats, tr)
    assert state == "frustrated", f"expected frustrated, got {state}"
    assert state != "sad"


def test_frustrated_words_beat_rushed_delivery_without_a_spike() -> None:
    """A fast take with no volume spike stays rushed until the speaker says they are frustrated."""
    feats = {
        "rate": 182.0,
        "pitch": 180.0,
        "volume": 0.105,
        "pitch_stability": 0.10,
        "volume_spike": BASELINE["volume_spike"],
        "volume_fluctuation": 0.3,
    }
    baseline = {**BASELINE, "sample_count": 12.0}
    neutral = classify_state(feats, baseline, TH, transcript="okay sure", scenario="test")
    assert neutral["state"] == "rushed", (
        f"expected rushed without the word, got {neutral['state']} {neutral['scores']}"
    )
    named = classify_state(
        feats, baseline, TH, transcript="I'm frustrated", scenario="test"
    )
    assert named["state"] == "frustrated", (
        f"expected frustrated, got {named['state']} {named['scores']}"
    )
    assert "spiky volume" not in named["cues"]
    assert any("friction or complaint" in cue for cue in named["cues"]), named["cues"]


def test_frustrated_keyword_beats_weak_low_cues() -> None:
    """Strong 'frustrated' token beats mild below-baseline dips (youth skew)."""
    feats = {
        "rate": 128.0,
        "pitch": 160.0,
        "volume": 0.085,
        "pitch_stability": 0.11,
        "volume_spike": 1.4,
        "volume_fluctuation": 0.28,
    }
    state = _run(feats, "I'm frustrated with this")
    assert state == "frustrated", f"expected frustrated, got {state}"


def test_true_sad_low_arousal_triad() -> None:
    """Clear low pitch + soft + slow → sad."""
    feats = {
        "rate": 100.0,
        "pitch": 130.0,
        "volume": 0.05,
        "pitch_stability": 0.06,
        "volume_spike": 1.05,
        "volume_fluctuation": 0.15,
    }
    state = _run(feats, "I feel so sad and lonely")
    assert state == "sad", f"expected sad, got {state}"


def test_mild_dip_not_sad() -> None:
    """Slightly below a high youth baseline is not sad without a triad."""
    feats = {
        "rate": 132.0,
        "pitch": 168.0,
        "volume": 0.088,
        "pitch_stability": 0.10,
        "volume_spike": 1.25,
        "volume_fluctuation": 0.28,
    }
    state = _run(feats, "okay sure whatever")
    assert state != "sad", f"mild dip should not be sad, got {state}"


def test_failed_pitch_not_sad() -> None:
    """Missing F0 must not be treated as low pitch → sad."""
    feats = {
        "rate": 150.0,
        "pitch": 0.0,
        "volume": 0.12,
        "pitch_stability": 0.0,
        "volume_spike": 1.7,
        "volume_fluctuation": 0.32,
    }
    state = _run(feats, "this is so frustrating")
    assert state != "sad", f"failed pitch must not yield sad, got {state}"
    assert state == "frustrated", f"expected frustrated, got {state}"


def test_happy_still_wins_bright() -> None:
    feats = {
        "rate": 155.0,
        "pitch": 210.0,
        "volume": 0.13,
        "pitch_stability": 0.11,
        "volume_spike": 1.35,
        "volume_fluctuation": 0.28,
    }
    state = _run(feats, "I'm so happy today")
    assert state == "happy", f"expected happy, got {state}"


def test_families_include_open_ended() -> None:
    from state_classifier import DESIGN_STATES, STATES, canonicalize_state

    expected = (
        "neutral",
        "happy",
        "rushed",
        "frustrated",
        "nervous",
        "thinking",
        "suppressed",
        "sad",
    )
    assert STATES == expected
    assert DESIGN_STATES == expected
    aliases = {
        "normal": "neutral",
        "calm": "neutral",
        "focused": "neutral",
        "confident": "neutral",
        "excited": "happy",
        "playful": "happy",
        "hurried": "rushed",
        "impatient": "rushed",
        "irritated": "frustrated",
        "stressed": "nervous",
        "anxious": "nervous",
        "uncertain": "thinking",
        "hedging": "thinking",
        "open_ended": "neutral",
        "resigned": "neutral",
        "flat": "neutral",
        "fatigued": "neutral",
        "depressed": "sad",
    }
    for old, family in aliases.items():
        assert canonicalize_state(old) == family, old
        assert old not in STATES


def test_irritated_keyword_emits_frustrated() -> None:
    feats = {
        "rate": 158.0,
        "pitch": 198.0,
        "volume": 0.125,
        "pitch_stability": 0.17,
        "volume_spike": 1.7,
        "volume_fluctuation": 0.33,
    }
    state = _run(feats, "I'm so irritated with this")
    assert state == "frustrated", f"expected frustrated, got {state}"
    assert state != "irritated"


def test_complaint_wording_is_not_sad_when_delivery_is_low() -> None:
    """Complaint phrases stay frustrated even when pitch, volume, and rate are down."""
    feats = {
        "rate": 180.66,
        "pitch": 76.88,
        "volume": 0.0174,
        "pitch_stability": 0.1345,
        "volume_spike": 5.284,
        "volume_fluctuation": 1.3367,
    }
    baseline = {
        "rate": 243.82,
        "pitch": 157.7,
        "volume": 0.03158,
        "pitch_stability": 0.6677,
        "volume_spike": 11.4,
        "volume_fluctuation": 1.674,
        "sample_count": 3.0,
    }
    for text in (
        "I'm sick of you getting this wrong",
        "I'm stuck",
        "have you gotten this wrong",
    ):
        result = classify_state(feats, baseline, TH, transcript=text, scenario="test")
        assert result["state"] == "frustrated", f"{text!r} -> {result['state']} {result['scores']}"
        assert result["state"] != "sad"


def test_words_are_reported_as_family_indicators() -> None:
    feats = {
        "rate": 180.66,
        "pitch": 76.88,
        "volume": 0.0174,
        "pitch_stability": 0.1345,
        "volume_spike": 5.284,
        "volume_fluctuation": 1.3367,
    }
    baseline = {
        "rate": 243.82,
        "pitch": 157.7,
        "volume": 0.03158,
        "pitch_stability": 0.6677,
        "volume_spike": 11.4,
        "volume_fluctuation": 1.674,
        "sample_count": 3.0,
    }
    result = classify_state(
        feats,
        baseline,
        TH,
        transcript="I'm sick of you getting this wrong",
        scenario="test",
    )
    indicators = result.get("word_indicators") or []
    assert indicators, "expected word indicators"
    assert any(row.get("indicates") == "frustrated" for row in indicators), indicators
    assert any("sick of" in str(row.get("words") or "") for row in indicators), indicators


def test_praise_wording_is_not_sad_when_delivery_is_low() -> None:
    """Praise phrases stay happy even when pitch, volume, and rate are down."""
    feats = {
        "rate": 191.66,
        "pitch": 79.29,
        "volume": 0.01358,
        "pitch_stability": 0.1402,
        "volume_spike": 9.198,
        "volume_fluctuation": 1.3981,
    }
    baseline = {
        "rate": 243.82,
        "pitch": 157.7,
        "volume": 0.03158,
        "pitch_stability": 0.6677,
        "volume_spike": 11.4,
        "volume_fluctuation": 1.674,
        "sample_count": 3.0,
    }
    result = classify_state(
        feats,
        baseline,
        TH,
        transcript="Well done on that last round I really like how you are responding to my questions",
        scenario="test",
    )
    assert result["state"] == "happy", f"expected happy, got {result['state']} {result['scores']}"
    indicators = result.get("word_indicators") or []
    assert any(row.get("indicates") == "happy" for row in indicators), indicators


def _low_praise_features() -> tuple[dict, dict]:
    feats = {
        "rate": 191.66,
        "pitch": 79.29,
        "volume": 0.01358,
        "pitch_stability": 0.1402,
        "volume_spike": 9.198,
        "volume_fluctuation": 1.3981,
    }
    baseline = {
        "rate": 243.82,
        "pitch": 157.7,
        "volume": 0.03158,
        "pitch_stability": 0.6677,
        "volume_spike": 11.4,
        "volume_fluctuation": 1.674,
        "sample_count": 3.0,
    }
    return feats, baseline


def test_clear_positive_intent_generalizes_beyond_listed_phrases() -> None:
    """Evaluative praise stays happy on a quiet delivery, including wording not listed as a phrase."""
    feats, baseline = _low_praise_features()
    for text in (
        "Well done on that last round I really like how your Respondling to my questions",
        "I like how you handled that last question",
        "That was amazing work on the last round",
        "Thanks for walking me through that",
    ):
        result = classify_state(feats, baseline, TH, transcript=text, scenario="test")
        assert result["state"] == "happy", f"{text!r} -> {result['state']} {result['scores']}"


def test_clear_complaint_intent_generalizes_beyond_listed_phrases() -> None:
    feats, baseline = _low_praise_features()
    for text in (
        "I hate that this keeps happening",
        "and you need to stop telling that",
        "I'm frustrated with this",
    ):
        result = classify_state(feats, baseline, TH, transcript=text, scenario="test")
        assert result["state"] == "frustrated", f"{text!r} -> {result['state']} {result['scores']}"


def test_request_like_is_not_treated_as_praise() -> None:
    from state_classifier import clear_intent_family

    assert clear_intent_family(
        "How are you doing today? I would like to know what tone of voice I have."
    ) is None
    assert clear_intent_family("great wonderful awesome") is None


def test_full_transcript_is_kept_past_the_old_snippet_cut() -> None:
    from persistence import _clip_snippet
    from whisper_transcribe import fullest_transcript, keep_transcript

    long_text = (
        "Oh my gosh I can't believe this happened It's so amazing You should have "
        "seen how Rachel played in her game It was so cool I think she's gonna win "
        "an award quite amazing"
    )
    assert len(long_text) > 120
    assert keep_transcript(long_text) == long_text
    assert _clip_snippet(long_text) == long_text
    words = [{"word": part, "start": 0.0, "end": 0.1} for part in long_text.split()]
    cut = long_text[:120]
    assert fullest_transcript(cut, words) == " ".join(long_text.split())


def test_clear_word_indicators_outrank_disagreeing_delivery() -> None:
    """Clear words win even when pitch, volume, and rate point elsewhere."""
    from state_classifier import WORD_PRECEDENCE_BOOST, indicated_word_family

    low = {
        "rate": 100.0,
        "pitch": 130.0,
        "volume": 0.05,
        "pitch_stability": 0.06,
        "volume_spike": 1.05,
        "volume_fluctuation": 0.15,
    }
    bright = {
        "rate": 155.0,
        "pitch": 210.0,
        "volume": 0.13,
        "pitch_stability": 0.11,
        "volume_spike": 1.35,
        "volume_fluctuation": 0.28,
    }
    assert indicated_word_family("I feel so sad and lonely") == "sad"
    assert indicated_word_family("great wonderful awesome") is None
    sad_on_bright = classify_state(bright, BASELINE, TH, transcript="I feel so sad and lonely")
    assert sad_on_bright["state"] == "sad", sad_on_bright["state"]
    tired_on_bright = classify_state(bright, BASELINE, TH, transcript="I am so tired and exhausted")
    assert tired_on_bright["state"] != "fatigued", tired_on_bright["state"]
    assert "fatigued" not in tired_on_bright["scores"]
    assert any(
        "tired" in str(row.get("words") or "") or "exhausted" in str(row.get("words") or "")
        for row in tired_on_bright.get("word_indicators") or []
    ), tired_on_bright.get("word_indicators")
    rushed_on_low = classify_state(low, BASELINE, TH, transcript="Hurry, I am late")
    assert rushed_on_low["state"] == "rushed", rushed_on_low["state"]
    happy_on_low = classify_state(low, BASELINE, TH, transcript="I am so happy today")
    assert happy_on_low["state"] == "happy", happy_on_low["state"]
    assert happy_on_low["scores"]["happy"] >= WORD_PRECEDENCE_BOOST
    assert "words take precedence" in (happy_on_low.get("cues") or [])


def test_ordinary_speech_on_a_low_delivery_stays_normal() -> None:
    """A normal voice with ordinary words should not polarize to sad."""
    feats = {
        "rate": 176.37,
        "pitch": 84.54,
        "volume": 0.02158,
        "pitch_stability": 0.1562,
        "volume_spike": 5.626,
        "volume_fluctuation": 1.3259,
    }
    baseline = {
        "rate": 243.82,
        "pitch": 157.7,
        "volume": 0.03158,
        "pitch_stability": 0.6677,
        "volume_spike": 11.4,
        "volume_fluctuation": 1.674,
        "sample_count": 3.0,
    }
    result = classify_state(
        feats,
        baseline,
        TH,
        transcript="Okay so this is a test to see how I'm feeling",
        scenario="test",
    )
    assert result["state"] == "neutral", f"expected neutral, got {result['state']} {result['scores']}"
    assert result["state"] != "sad"


def test_octave_shifted_pitch_is_not_a_large_drop() -> None:
    from state_classifier import aligned_pitch, percent_deviations

    assert aligned_pitch(84.54, 157.7) == 169.08
    assert aligned_pitch(130.0, 180.0) == 130.0
    shifted = percent_deviations({"pitch": 84.54, "rate": 176.37, "volume": 0.02158}, {"pitch": 157.7, "rate": 243.82, "volume": 0.03158})
    assert abs(shifted["pitch_pct"]) < 15, shifted


def test_low_mood_without_complaint_stays_sad() -> None:
    feats = {
        "rate": 100.0,
        "pitch": 130.0,
        "volume": 0.05,
        "pitch_stability": 0.06,
        "volume_spike": 1.05,
        "volume_fluctuation": 0.15,
    }
    state = _run(feats, "I feel so sad and empty")
    assert state == "sad", f"expected sad, got {state}"


def test_classifier_never_emits_folded_labels() -> None:
    from state_classifier import STATES

    samples = [
        (
            {
                "rate": 165.0,
                "pitch": 200.0,
                "volume": 0.13,
                "pitch_stability": 0.18,
                "volume_spike": 1.85,
                "volume_fluctuation": 0.35,
            },
            "hurry I'm late",
        ),
        (
            {
                "rate": 100.0,
                "pitch": 130.0,
                "volume": 0.05,
                "pitch_stability": 0.06,
                "volume_spike": 1.05,
                "volume_fluctuation": 0.15,
            },
            "I feel depressed",
        ),
    ]
    for feats, text in samples:
        state = _run(feats, text)
        assert state in STATES, state


def test_depressed_merged_no_score_key() -> None:
    """Sad/depressed merge: scores never include 'depressed'; polarity gate safe."""
    from state_classifier import STATES, DESIGN_STATES, canonicalize_state

    assert "depressed" not in STATES
    assert "depressed" not in DESIGN_STATES
    assert canonicalize_state("depressed") == "sad"

    # Bright path hits the happy→sad polarity suppress (formerly KeyError).
    bright = {
        "rate": 155.0,
        "pitch": 210.0,
        "volume": 0.13,
        "pitch_stability": 0.11,
        "volume_spike": 1.35,
        "volume_fluctuation": 0.28,
    }
    result = classify_state(bright, BASELINE, TH, transcript="I'm so happy today")
    assert "depressed" not in result["scores"]
    assert "sad" in result["scores"]
    assert result["state"] == "happy"

    # Former depressed wording should nudge sad, not a missing key.
    low = {
        "rate": 100.0,
        "pitch": 130.0,
        "volume": 0.05,
        "pitch_stability": 0.06,
        "volume_spike": 1.05,
        "volume_fluctuation": 0.15,
    }
    low_result = classify_state(
        low, BASELINE, TH, transcript="I feel depressed and empty"
    )
    assert "depressed" not in low_result["scores"]
    assert low_result["state"] == "sad"


def test_positive_category_combines_with_bright_delivery() -> None:
    """Reinforcing language plus brighter pitch/volume supports happy."""
    from state_classifier import classify_transcript_categories

    feats = {
        "rate": 155.0,
        "pitch": 210.0,
        "volume": 0.13,
        "pitch_stability": 0.11,
        "volume_spike": 1.35,
        "volume_fluctuation": 0.28,
    }
    text = "That helps a lot, much better, thank you"
    cats = classify_transcript_categories(text)
    assert "positive_reinforcing_upbeat" in cats["matches"]
    state = _run(feats, text)
    assert state == "happy", f"expected happy, got {state}"


def test_open_ended_question_near_baseline() -> None:
    """A settled question stays neutral. Open-ended is no longer a family."""
    feats = {
        "rate": 138.0,
        "pitch": 182.0,
        "volume": 0.101,
        "pitch_stability": 0.10,
        "volume_spike": 1.28,
        "volume_fluctuation": 0.29,
    }
    result = classify_state(
        feats, BASELINE, TH, transcript="What do you think we should try next?"
    )
    assert result["state"] == "neutral", f"expected neutral, got {result['state']}"
    assert result["states"] == ["neutral"]
    assert "open_ended" not in result["scores"]


def test_uneasy_hedge_stays_nervous() -> None:
    """Hedges with uneasy delivery stay nervous rather than open-ended."""
    feats = {
        "rate": 158.0,
        "pitch": 205.0,
        "volume": 0.09,
        "pitch_stability": 0.22,
        "volume_spike": 1.4,
        "volume_fluctuation": 0.48,
    }
    state = _run(feats, "I'm not sure, I'm worried this is wrong")
    assert state == "nervous", f"expected nervous, got {state}"


def test_category_alone_does_not_override_opposing_acoustics() -> None:
    """Positive words on a clear low-arousal triad should not become happy."""
    feats = {
        "rate": 100.0,
        "pitch": 130.0,
        "volume": 0.05,
        "pitch_stability": 0.06,
        "volume_spike": 1.05,
        "volume_fluctuation": 0.15,
    }
    state = _run(feats, "great wonderful awesome")
    assert state == "sad", f"expected sad from acoustics, got {state}"


def test_mature_baseline_reports_cooler_temperature() -> None:
    feats = {
        "rate": 155.0,
        "pitch": 210.0,
        "volume": 0.13,
        "pitch_stability": 0.11,
        "volume_spike": 1.35,
        "volume_fluctuation": 0.28,
    }
    mature = {**BASELINE, "sample_count": 12.0}
    result = classify_state(feats, mature, TH, transcript="I'm so happy today")
    assert result["state"] == "happy", result["state"]
    assert result["temperature"] is not None
    assert result["confidence"] > 0
    assert "probabilities" in result


def test_young_baseline_is_warmer_than_refined() -> None:
    feats = {
        "rate": 155.0,
        "pitch": 210.0,
        "volume": 0.13,
        "pitch_stability": 0.11,
        "volume_spike": 1.35,
        "volume_fluctuation": 0.28,
    }
    young = classify_state(
        feats, {**BASELINE, "sample_count": 2.0}, TH, transcript="I'm so happy today"
    )
    refined = classify_state(
        feats, {**BASELINE, "sample_count": 12.0}, TH, transcript="I'm so happy today"
    )
    assert young["temperature"] > refined["temperature"], (
        young["temperature"],
        refined["temperature"],
    )
    assert young["baseline_confidence"] < refined["baseline_confidence"]


def test_live_scenario_is_warmer_than_test() -> None:
    feats = {
        "rate": 165.0,
        "pitch": 200.0,
        "volume": 0.13,
        "pitch_stability": 0.18,
        "volume_spike": 1.85,
        "volume_fluctuation": 0.35,
    }
    baseline = {**BASELINE, "sample_count": 6.0}
    text = "I'm super frustrated in what you're trying to tell me to do"
    live = classify_state(feats, baseline, TH, transcript=text, scenario="live")
    finished = classify_state(feats, baseline, TH, transcript=text, scenario="test")
    assert live["temperature"] > finished["temperature"]
    assert live["scenario"] == "live"


def test_slight_complaint_is_lower_intensity_than_strong_complaint() -> None:
    quiet = {
        "rate": 142.0,
        "pitch": 182.0,
        "volume": 0.102,
        "pitch_stability": 0.10,
        "volume_spike": 1.32,
        "volume_fluctuation": 0.30,
    }
    strong_delivery = {
        "rate": 190.0,
        "pitch": 230.0,
        "volume": 0.16,
        "pitch_stability": 0.22,
        "volume_spike": 2.1,
        "volume_fluctuation": 0.42,
    }
    mild = classify_state(quiet, BASELINE, TH, transcript="I'm a bit annoyed")
    strong = classify_state(
        strong_delivery,
        BASELINE,
        TH,
        transcript="I'm sick of you getting this wrong",
    )
    assert mild["state"] == "frustrated", mild["state"]
    assert strong["state"] == "frustrated", strong["state"]
    assert mild["intensity"] == "low", (mild["intensity"], mild["intensity_score"], mild["intensity_cues"])
    assert strong["intensity"] in ("moderate", "high"), (
        strong["intensity"],
        strong["intensity_score"],
    )
    assert strong["intensity_score"] > mild["intensity_score"]
    assert strong["directed_at_agent"] is True
    assert mild["directed_at_agent"] is False


def test_quiet_strong_complaint_stays_at_least_moderate() -> None:
    quiet = {
        "rate": 141.0,
        "pitch": 181.0,
        "volume": 0.101,
        "pitch_stability": 0.10,
        "volume_spike": 1.31,
        "volume_fluctuation": 0.30,
    }
    result = classify_state(
        quiet, BASELINE, TH, transcript="I'm sick of you getting this wrong"
    )
    assert result["state"] == "frustrated", result["state"]
    assert result["intensity"] in ("moderate", "high"), (
        result["intensity"],
        result["intensity_score"],
        result["intensity_cues"],
    )
    assert result["directed_at_agent"] is True


def test_normal_can_show_mild_agitation() -> None:
    feats = {
        "rate": 158.0,
        "pitch": 186.0,
        "volume": 0.108,
        "pitch_stability": 0.13,
        "volume_spike": 1.48,
        "volume_fluctuation": 0.34,
    }
    result = classify_state(
        feats, BASELINE, TH, transcript="Okay so this is a test to see how I'm feeling"
    )
    assert result["state"] == "neutral", (result["state"], result["scores"], result["cues"])
    assert result["intensity"] == "low", (
        result["intensity"],
        result["intensity_score"],
        result.get("agitation"),
        result["intensity_cues"],
    )
    assert result["intensity_label"] == "mild agitation"


def test_settled_normal_stays_settled() -> None:
    feats = {
        "rate": 140.0,
        "pitch": 180.0,
        "volume": 0.10,
        "pitch_stability": 0.10,
        "volume_spike": 1.3,
        "volume_fluctuation": 0.3,
    }
    result = classify_state(feats, BASELINE, TH, transcript="Hello there")
    assert result["state"] == "neutral", result["state"]
    assert result["intensity"] == "none", (result["intensity"], result.get("agitation"))
    assert result["intensity_label"] == "settled"


def test_recent_confirmed_normal_nudges_a_similar_take() -> None:
    from state_classifier import apply_recent_feedback

    feats = {
        "rate": 158.0,
        "pitch": 186.0,
        "volume": 0.108,
        "pitch_stability": 0.13,
        "volume_spike": 1.48,
        "volume_fluctuation": 0.34,
    }
    scores = {name: 0.0 for name in (
        "neutral", "happy", "rushed", "frustrated", "nervous", "thinking", "suppressed", "sad"
    )}
    scores["happy"] = 1.4
    cues: dict[str, list[str]] = {name: [] for name in scores}
    apply_recent_feedback(
        scores,
        cues,
        feats,
        [{"confirmed_state": "neutral", "features": dict(feats)}],
        word_family=None,
    )
    assert scores["happy"] < 1.4
    assert any("recently confirmed neutral" in cue for cue in cues["neutral"])

    untouched = dict(scores)
    apply_recent_feedback(
        scores,
        cues,
        feats,
        [{"confirmed_state": "neutral", "features": dict(feats)}],
        word_family="happy",
    )
    assert scores == untouched


def test_confirmed_feedback_cools_temperature() -> None:
    feats = {
        "rate": 155.0,
        "pitch": 210.0,
        "volume": 0.13,
        "pitch_stability": 0.11,
        "volume_spike": 1.35,
        "volume_fluctuation": 0.28,
    }
    young = classify_state(
        feats, {**BASELINE, "sample_count": 4.0}, TH, transcript="I'm so happy today"
    )
    settled = classify_state(
        feats,
        {**BASELINE, "sample_count": 4.0, "feedback_samples": 8.0},
        TH,
        transcript="I'm so happy today",
    )
    assert settled["temperature"] < young["temperature"], (
        settled["temperature"],
        young["temperature"],
    )


def test_mix_keeps_every_clear_state_and_uses_family_names() -> None:
    from state_classifier import display_states_label, states_conflict

    from state_classifier import family_was_heard, normalize_states

    assert not states_conflict("happy", "frustrated")
    assert not states_conflict("happy", "sad")
    assert normalize_states(["happy", "frustrated"]) == ["happy", "frustrated"]
    assert normalize_states(["neutral", "happy"]) == ["happy"]
    assert display_states_label(["happy", "rushed"]) == "Happy and Rushed"
    assert "exuberant" not in display_states_label(["happy", "rushed"]).lower()
    assert family_was_heard("rushed", "happy", ["happy", "rushed"])
    assert not family_was_heard(["happy", "rushed"], "happy", ["happy"])

    rushed_happy = {
        "rate": 185.0,
        "pitch": 214.0,
        "volume": 0.132,
        "pitch_stability": 0.11,
        "volume_spike": 1.32,
        "volume_fluctuation": 0.28,
    }
    happy_mix = classify_state(
        rushed_happy, BASELINE, TH, transcript="I'm so happy today"
    )
    assert "happy" in happy_mix["states"], happy_mix["states"]
    assert "rushed" in happy_mix["states"], (happy_mix["states"], happy_mix["scores"])

    rushed_frustrated = {
        "rate": 186.0,
        "pitch": 205.0,
        "volume": 0.134,
        "pitch_stability": 0.18,
        "volume_spike": 1.9,
        "volume_fluctuation": 0.36,
    }
    frustrated_mix = classify_state(
        rushed_frustrated, BASELINE, TH, transcript="I'm frustrated"
    )
    assert "frustrated" in frustrated_mix["states"], frustrated_mix["states"]
    assert "rushed" in frustrated_mix["states"], (
        frustrated_mix["states"],
        frustrated_mix["scores"],
    )


def test_intensity_correction_moves_the_personal_scale() -> None:
    from state_classifier import nudge_intensity_bias

    lowered = nudge_intensity_bias(0.0, "moderate", "low")
    raised = nudge_intensity_bias(0.0, "low", "high")
    assert lowered < 0
    assert raised > 0


def main() -> None:
    tests = [
        test_frustrated_keyword_not_sad,
        test_frustrated_words_beat_rushed_delivery_without_a_spike,
        test_frustrated_keyword_beats_weak_low_cues,
        test_true_sad_low_arousal_triad,
        test_mild_dip_not_sad,
        test_failed_pitch_not_sad,
        test_happy_still_wins_bright,
        test_depressed_merged_no_score_key,
        test_families_include_open_ended,
        test_positive_category_combines_with_bright_delivery,
        test_open_ended_question_near_baseline,
        test_uneasy_hedge_stays_nervous,
        test_category_alone_does_not_override_opposing_acoustics,
        test_mature_baseline_reports_cooler_temperature,
        test_young_baseline_is_warmer_than_refined,
        test_live_scenario_is_warmer_than_test,
        test_irritated_keyword_emits_frustrated,
        test_complaint_wording_is_not_sad_when_delivery_is_low,
        test_words_are_reported_as_family_indicators,
        test_praise_wording_is_not_sad_when_delivery_is_low,
        test_clear_positive_intent_generalizes_beyond_listed_phrases,
        test_clear_complaint_intent_generalizes_beyond_listed_phrases,
        test_request_like_is_not_treated_as_praise,
        test_full_transcript_is_kept_past_the_old_snippet_cut,
        test_clear_word_indicators_outrank_disagreeing_delivery,
        test_ordinary_speech_on_a_low_delivery_stays_normal,
        test_octave_shifted_pitch_is_not_a_large_drop,
        test_low_mood_without_complaint_stays_sad,
        test_classifier_never_emits_folded_labels,
        test_slight_complaint_is_lower_intensity_than_strong_complaint,
        test_quiet_strong_complaint_stays_at_least_moderate,
        test_normal_can_show_mild_agitation,
        test_settled_normal_stays_settled,
        test_mix_keeps_every_clear_state_and_uses_family_names,
        test_intensity_correction_moves_the_personal_scale,
        test_recent_confirmed_normal_nudges_a_similar_take,
        test_confirmed_feedback_cools_temperature,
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
        raise SystemExit(f"{failed} regression(s) failed")
    print(f"all {len(tests)} passed")


if __name__ == "__main__":
    main()
