"""Baseline-relative voice state classification with calibratable thresholds."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from typing import Any

# Router families — the only labels the classifier emits and Enroll shows.
# Baseline enrollment samples still use the style key "normal". That style is
# not a family: ordinary speech is the Neutral family.
STATES = (
    "neutral",
    "happy",
    "rushed",
    "frustrated",
    "nervous",
    "thinking",
    "suppressed",
    "sad",
)

# Enroll pills use the same router families.
DESIGN_STATES: tuple[str, ...] = STATES

# Folded labels (and legacy names) → family. Old logs still display/aggregate.
LEGACY_STATE_ALIASES: dict[str, str] = {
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
    "unsure": "thinking",
    "open_ended": "neutral",
    "resigned": "neutral",
    "flat": "neutral",
    "fatigued": "neutral",
    "withdrawn": "sad",
    "depressed": "sad",
}

FAMILY_FOLDS: dict[str, tuple[str, ...]] = {
    "neutral": ("calm", "focused", "confident", "resigned", "flat"),
    "happy": ("excited", "playful"),
    "rushed": ("hurried", "impatient"),
    "frustrated": ("irritated",),
    "nervous": ("stressed", "anxious"),
    "thinking": ("uncertain", "hedging", "unsure"),
    "suppressed": ("held", "guarded"),
    "sad": ("depressed", "withdrawn"),
}

STATE_LABELS: dict[str, str] = {
    "neutral": "Neutral",
    "happy": "Happy",
    "rushed": "Rushed",
    "frustrated": "Frustrated",
    "nervous": "Nervous",
    "thinking": "Thinking",
    "suppressed": "Suppressed",
    "sad": "Sad or withdrawn",
    "warming_up": "Warming up",
}


def canonicalize_state(state: str | None) -> str:
    """Map folded / legacy labels onto the router families."""
    if not state:
        return "neutral"
    key = str(state).strip().lower().replace(" ", "_").replace("-", "_")
    if key in {"sad_or_withdrawn", "sad_or_withdawn"}:
        return "sad"
    mapped = LEGACY_STATE_ALIASES.get(key, key)
    if mapped in STATES or mapped == "warming_up":
        return mapped
    return mapped


def display_state_label(state: str | None) -> str:
    """User-facing family name. Sad is shown as Sad or withdrawn."""
    key = canonicalize_state(state) if state else "neutral"
    if key == "warming_up":
        return STATE_LABELS["warming_up"]
    return STATE_LABELS.get(key, str(state or "neutral").replace("_", " "))


def normalize_states(value: Any) -> list[str]:
    """Canonical family list. Neutral stands alone when nothing else is present."""
    raw: list[Any]
    if isinstance(value, (list, tuple)):
        raw = list(value)
    elif value:
        raw = [value]
    else:
        raw = []
    out: list[str] = []
    for item in raw:
        name = canonicalize_state(str(item))
        if name in STATES and name not in out:
            out.append(name)
    if "neutral" in out and len(out) > 1:
        out = [name for name in out if name != "neutral"]
    kept: list[str] = []
    for name in out:
        if any(states_conflict(name, other) for other in kept):
            continue
        kept.append(name)
    return kept or ["neutral"]


def display_states_label(value: Any) -> str:
    """Join every present family for the monitor, history, and feedback."""
    labels = [display_state_label(name) for name in normalize_states(value)]
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def states_from_result(result: dict[str, Any] | None) -> list[str]:
    """Present families on a result, falling back to the lead state."""
    if not isinstance(result, dict):
        return ["neutral"]
    if result.get("states"):
        return normalize_states(result.get("states"))
    return normalize_states(result.get("state"))


# No pair among these families is documented as unable to co-occur.
# Russell (1980): happy is near 7.8° and frustrated near 155°, not ~180° apart.
# His bipolar pair is happy–sad. Frustrated loads with tense, opposite relaxed.
# Plutchik's opposites are joy–sadness and anger–fear, not joy–anger.
# Larsen, McGraw, and Cacioppo (2001) found happy and sad can be felt together,
# so even that polar pair is not an absolute ban. Neutral stands alone because
# it means no other family is present. Mixes keep the family names. There is
# no standard affect name for a mix such as happy and rushed.
INCOMPATIBLE_PAIRS: tuple[tuple[str, str], ...] = ()


def states_conflict(left: str, right: str) -> bool:
    """True only for a documented pair that cannot be shown together."""
    pair = tuple(sorted((canonicalize_state(left), canonicalize_state(right))))
    return pair in {tuple(sorted(item)) for item in INCOMPATIBLE_PAIRS}


def family_was_heard(
    expected: Any,
    predicted_state: str | None = None,
    predicted_states: Any = None,
) -> bool:
    """True when every expected family is among the families the take showed."""
    heard = normalize_states(predicted_states if predicted_states else predicted_state)
    wanted = normalize_states(expected)
    return all(name in heard for name in wanted)


# Relative thresholds (fractional deviation vs personal baseline).
# Easy to find: DEFAULT_THRESHOLDS + FAMILY_RULES below.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "rate_high": 0.22,
    "rate_low": -0.18,
    "rate_clip": 0.15,  # faster + clipped feel for frustration / hurry
    "pitch_high": 0.18,
    "pitch_low": -0.15,
    "pitch_unstable": 0.12,  # pitch_stability delta above baseline
    "pitch_flat_max": 0.06,  # low stability → flat / withdrawn
    "vol_high": 0.15,
    "vol_low": -0.18,
    "vol_spike": 0.25,  # volume_spike above baseline spike
    "vol_fluctuate": 0.12,
    "strong_score": 1.0,
}

# Per-family detection rules (what each family keys off). Shown in Admin.
FAMILY_RULES: dict[str, dict[str, Any]] = {
    "neutral": {
        "keys_off": "Near personal baseline on rate, pitch, and volume.",
        "gates": (
            "Stay neutral when |rate|, |pitch|, |volume| < 8% and stability / "
            "spike / fluctuation stay inside the quiet band. Also the fallback "
            "when no family score reaches strong_score."
        ),
        "thresholds": ("strong_score",),
        "folds": FAMILY_FOLDS["neutral"],
    },
    "happy": {
        "keys_off": "Brighter / higher pitch, more volume, livelier rate. Not when delivery is agitated.",
        "gates": (
            "pitch > pitch_high × 0.55; volume > vol_high × 0.55 without large spikes; "
            "rate > rate_high × 0.45. Skipped when high-arousal (spikes / clipped push). "
            "Excited and playful energy count as happy."
        ),
        "thresholds": ("pitch_high", "vol_high", "rate_high", "vol_spike"),
        "folds": FAMILY_FOLDS["happy"],
    },
    "rushed": {
        "keys_off": "Faster rate and/or elevated volume, including clipped hurry.",
        "gates": (
            "rate > rate_high, or volume > vol_high, or clipped rate > rate_clip "
            "without the frustrated spike pattern. Hurried and impatient fold here."
        ),
        "thresholds": ("rate_high", "vol_high", "rate_clip"),
        "folds": FAMILY_FOLDS["rushed"],
    },
    "frustrated": {
        "keys_off": "Clipped/faster rate, higher or variable pitch, spiky or elevated volume.",
        "gates": (
            "rate > rate_clip; pitch > pitch_high or pitch-stability delta > pitch_unstable; "
            "volume spike delta > vol_spike, or volume > vol_high × 0.85, or edgy "
            "elevation (volume > vol_high × 0.45 with some pitch variation). "
            "Irritated edge counts as frustrated. Strong lexical hit beats weak sad cues."
        ),
        "thresholds": (
            "rate_clip",
            "pitch_high",
            "pitch_unstable",
            "vol_spike",
            "vol_high",
        ),
        "folds": FAMILY_FOLDS["frustrated"],
    },
    "nervous": {
        "keys_off": "Unstable or elevated pitch, uneven/faster rate, softer or fluctuating volume.",
        "gates": (
            "pitch > pitch_high × 0.7 or stability delta > pitch_unstable; "
            "rate faster than rate_high × 0.5; volume fluctuation delta > vol_fluctuate. "
            "Pressed/tight delivery (stressed), restless fluctuation (anxious), and "
            "Hesitant slower pace with pitch wobble scores nervous when the delivery is uneasy."
        ),
        "thresholds": ("pitch_high", "pitch_unstable", "rate_high", "vol_fluctuate"),
        "folds": FAMILY_FOLDS["nervous"],
    },
    "thinking": {
        "keys_off": (
            "Slower, steadier delivery than this person's baseline, as if "
            "working something out. A question alone is not thinking."
        ),
        "gates": (
            "Needs a cluster: slower rate, flatter or steadier pitch, and "
            "volume that stays near baseline without spikes. One slow cue stays "
            "light. Uneasy wobble goes to nervous. A clear sad drop outranks thinking."
        ),
        "thresholds": ("rate_low", "pitch_flat_max", "vol_fluctuate"),
        "folds": FAMILY_FOLDS["thinking"],
    },
    "suppressed": {
        "keys_off": (
            "Held-back delivery: less pitch and volume movement than this "
            "person's baseline, while loudness stays near that baseline."
        ),
        "gates": (
            "Needs a cluster: tighter pitch, lower volume fluctuation, and "
            "volume close to baseline rather than collapsed. One held cue stays "
            "light. A clear low-arousal drop is sad or withdrawn, not suppressed."
        ),
        "thresholds": ("pitch_flat_max", "vol_fluctuate", "vol_low"),
        "folds": FAMILY_FOLDS["suppressed"],
    },
    "sad": {
        "keys_off": "Clear low-arousal or withdrawn pattern: lower pitch plus softer and/or slower. Not a catch-all.",
        "gates": (
            "Need at least two of: pitch < pitch_low, volume < vol_low, rate < rate_low. "
            "Require reliable pitch (F0 > 60 Hz). Blocked when energy is bright or agitated. "
            "Flat or withdrawn delivery with that pattern still scores sad. "
            "Mild dips below a high baseline are not sad. Ordinary wording does not "
            "become sad from delivery alone."
        ),
        "thresholds": ("pitch_low", "vol_low", "rate_low", "pitch_flat_max"),
        "folds": FAMILY_FOLDS["sad"],
    },
}

STATE_COLORS = {
    "neutral": "green",
    "happy": "orange",
    "rushed": "orange",
    "frustrated": "red",
    "nervous": "yellow",
    "thinking": "blue",
    "suppressed": "gray",
    "sad": "violet",
}

STATE_ICONS = {
    "neutral": ":material/check_circle:",
    "happy": ":material/sentiment_very_satisfied:",
    "rushed": ":material/speed:",
    "frustrated": ":material/priority_high:",
    "nervous": ":material/vibration:",
    "thinking": ":material/psychology:",
    "suppressed": ":material/voice_over_off:",
    "sad": ":material/sentiment_sad:",
}

# Lexical categories. Words map into a small intent set; categories combine
# with relative acoustic distance from this person's baseline.
# Exemplars stay compact. Matching uses phrases first, then single tokens.
LEXICAL_CATEGORIES: dict[str, dict[str, Any]] = {
    "positive_reinforcing_upbeat": {
        "label": "positive reinforcing and upbeat",
        "family": "happy",
        "phrases": (
            "that helps",
            "that helped",
            "much better",
            "well done",
            "good job",
            "that's great",
            "that is great",
            "sounds good",
            "love that",
            "love this",
            "thank you",
            "thanks so much",
            "really like",
            "i really like",
            "i like how",
            "good work",
            "nice work",
        ),
        "tokens": (
            "happy",
            "glad",
            "joy",
            "joyful",
            "great",
            "awesome",
            "wonderful",
            "yay",
            "smile",
            "smiling",
            "fun",
            "delight",
            "delighted",
            "pleased",
            "excited",
            "exciting",
            "playful",
            "funny",
            "perfect",
            "excellent",
            "appreciate",
        ),
        "strong": ("happy", "glad", "joyful", "excited"),
    },
    "friction_complaint": {
        "label": "friction or complaint",
        "family": "frustrated",
        "phrases": (
            "not working",
            "doesn't work",
            "does not work",
            "still broken",
            "come on",
            "give me a break",
            "waste of",
            "sick of",
            "fed up",
            "i'm stuck",
            "i am stuck",
            "we're stuck",
            "we are stuck",
            "stuck on",
            "getting this wrong",
            "getting it wrong",
            "getting that wrong",
            "got this wrong",
            "got it wrong",
            "got that wrong",
            "gotten this wrong",
            "gotten it wrong",
            "gotten that wrong",
            "you got this wrong",
            "you got that wrong",
            "still wrong",
            "keep getting this wrong",
            "not what i asked",
            "not what i meant",
            "doing it wrong",
            "that's wrong",
            "that is wrong",
        ),
        "tokens": (
            "damn",
            "stupid",
            "ridiculous",
            "annoyed",
            "annoying",
            "frustrated",
            "frustrating",
            "useless",
            "irritated",
            "irritating",
            "irritation",
            "ugh",
            "geez",
            "jeez",
            "broken",
        ),
        "strong": ("frustrated", "frustrating", "annoyed", "irritated", "irritating"),
    },
    "urgency_directive": {
        "label": "urgency or time pressure",
        "family": "rushed",
        "phrases": (
            "right now",
            "as soon as",
            "running late",
            "need this now",
            "hurry up",
            "come on hurry",
        ),
        "tokens": (
            "hurry",
            "hurried",
            "late",
            "asap",
            "rush",
            "rushing",
            "urgent",
            "immediately",
            "impatient",
        ),
        "strong": ("hurry", "urgent", "asap", "rushing"),
    },
    "thinking_pause": {
        "label": "thinking it through",
        "family": "thinking",
        "phrases": (
            "let me think",
            "i'm thinking",
            "i am thinking",
            "give me a second",
            "give me a moment",
            "hold on",
            "working it out",
            "trying to think",
        ),
        "tokens": (
            "hmm",
            "thinking",
        ),
        "strong": ("thinking",),
    },
    "held_back": {
        "label": "holding back",
        "family": "suppressed",
        "phrases": (
            "holding back",
            "keeping it in",
            "biting my tongue",
            "don't want to say",
            "do not want to say",
        ),
        "tokens": (),
        "strong": ("holding back", "keeping it in"),
    },
    "uneasy_hedge": {
        "label": "uneasy hedge",
        "family": "nervous",
        "phrases": (
            "i'm not sure",
            "i am not sure",
            "i don't know",
            "i do not know",
            "kind of worried",
        ),
        "tokens": (
            "worry",
            "worried",
            "nervous",
            "scared",
            "anxious",
            "anxiety",
            "afraid",
            "panic",
            "stressed",
            "stress",
            "unsure",
            "uncertain",
        ),
        "strong": ("nervous", "anxious", "worried", "scared"),
    },
    "low_energy_withdrawal": {
        "label": "low energy or withdrawal",
        "family": "neutral",
        "phrases": (
            "so tired",
            "worn out",
            "no energy",
            "need a break",
            "can't keep",
            "cannot keep",
        ),
        "tokens": (
            "tired",
            "exhausted",
            "sleepy",
            "drained",
            "weary",
            "fatigue",
            "fatigued",
            "resigned",
        ),
        "strong": ("exhausted", "fatigued", "drained"),
    },
    "hurt_low": {
        "label": "hurt or low mood",
        "family": "sad",
        "phrases": (
            "feel so sad",
            "broke my heart",
            "miss them",
            "feel empty",
        ),
        "tokens": (
            "sad",
            "sadly",
            "hurt",
            "lonely",
            "cry",
            "crying",
            "tears",
            "heartbroken",
            "grief",
            "depressed",
            "hopeless",
            "numb",
            "worthless",
        ),
        "strong": ("sad", "sadly", "heartbroken", "depressed"),
    },
}

# Family → category exemplars, kept for Admin rows that still read LEXICAL_CUES.
LEXICAL_CUES: dict[str, tuple[str, ...]] = {
    str(spec["family"]): tuple(spec["phrases"][:4]) + tuple(spec["tokens"][:4])
    for spec in LEXICAL_CATEGORIES.values()
}

LEXICAL_OPPOSITES: dict[str, tuple[str, ...]] = {
    "happy": ("sad", "suppressed"),
    "sad": ("happy",),
    "frustrated": ("sad", "happy", "thinking"),
    "thinking": ("rushed", "frustrated"),
    "suppressed": ("happy", "frustrated", "rushed"),
}

LEXICAL_STRONG_TOKENS: dict[str, frozenset[str]] = {
    str(spec["family"]): frozenset(spec["strong"])
    for spec in LEXICAL_CATEGORIES.values()
    if spec["strong"]
}

# Words that can appear in a bare positive list. A list of these is not clear intent.
_POSITIVE_LIST_WORDS = frozenset(
    {
        "great",
        "wonderful",
        "awesome",
        "perfect",
        "excellent",
        "amazing",
        "fantastic",
        "brilliant",
        "nice",
        "good",
        "cool",
        "fun",
        "funny",
        "happy",
        "glad",
        "joy",
        "joyful",
        "yay",
        "smile",
        "smiling",
        "delight",
        "delighted",
        "pleased",
        "excited",
        "exciting",
        "playful",
        "so",
        "very",
        "really",
        "quite",
        "too",
        "and",
        "the",
        "a",
        "an",
    }
)
_POSITIVE_EVAL_WORDS = frozenset(
    {
        "amazing",
        "fantastic",
        "brilliant",
        "nice",
        "good",
        "cool",
        "great",
        "wonderful",
        "awesome",
        "perfect",
        "excellent",
        "proud",
        "love",
        "loved",
        "like",
        "liked",
        "appreciate",
        "appreciated",
        "thanks",
        "thank",
        "grateful",
    }
)
_INTENT_FILLERS = frozenset(
    {
        "so",
        "very",
        "really",
        "quite",
        "too",
        "and",
        "the",
        "a",
        "an",
        "of",
        "to",
        "for",
        "on",
        "in",
        "at",
        "with",
        "my",
        "your",
        "our",
        "that",
        "this",
        "it",
        "it's",
        "i",
        "i'm",
        "im",
        "you",
        "you're",
        "was",
        "is",
        "are",
        "were",
        "be",
        "been",
        "how",
        "what",
    }
)

LEXICAL_BOOST_PER_HIT = 0.32
LEXICAL_CAP = 0.70
LEXICAL_STRONG_BOOST = 1.05
LEXICAL_PENALTY = 0.35
LEXICAL_JOINT_BONUS = 0.38

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_NEGATORS = frozenset({"not", "no", "never", "n't", "dont", "don't"})


def tokenize_transcript(transcript: str | None) -> set[str]:
    """Lowercased word tokens from the current take only."""
    if not transcript:
        return set()
    return set(_TOKEN_RE.findall(str(transcript).lower()))


def _token_list(transcript: str | None) -> list[str]:
    if not transcript:
        return []
    return _TOKEN_RE.findall(str(transcript).lower())


def _negated_at(tokens: list[str], index: int) -> bool:
    start = max(0, index - 2)
    window = tokens[start:index]
    return any(tok in _NEGATORS or tok.endswith("n't") for tok in window)


def classify_transcript_categories(transcript: str | None) -> dict[str, Any]:
    """
    Map the current take's words into intent categories.

    Returns matched category names, evidence, and whether a strong self-label
    was spoken. Phrase hits count once; a token already covered by a phrase
    is not counted again.
    """
    text = " ".join(_token_list(transcript))
    tokens = _token_list(transcript)
    matches: dict[str, list[str]] = {}
    strong_families: set[str] = set()
    if not tokens:
        return {"matches": matches, "strong_families": strong_families, "question": False}

    consumed: set[str] = set()
    for name, spec in LEXICAL_CATEGORIES.items():
        hits: list[str] = []
        for phrase in spec["phrases"]:
            if phrase in text:
                hits.append(phrase)
                consumed.update(phrase.split())
        token_index = {tok: i for i, tok in enumerate(tokens)}
        for token in spec["tokens"]:
            if token not in token_index or token in consumed:
                continue
            if _negated_at(tokens, token_index[token]):
                continue
            hits.append(token)
        if hits:
            matches[name] = hits
            family = str(spec["family"])
            if set(hits) & set(spec["strong"]):
                strong_families.add(family)
    question = "?" in str(transcript or "")
    return {
        "matches": matches,
        "strong_families": strong_families,
        "question": question,
    }


def _hurt_wording(transcript: str | None, matches: dict[str, list[str]] | None = None) -> bool:
    classified_matches = matches
    if classified_matches is None:
        classified_matches = classify_transcript_categories(transcript).get("matches") or {}
    return bool(classified_matches.get("hurt_low"))


def _positive_list_only(tokens: list[str]) -> bool:
    """True when the utterance is only positive adjectives, as in 'great wonderful awesome'."""
    content = [tok for tok in tokens if tok not in {"and", "the", "a", "an"}]
    return bool(content) and all(tok in _POSITIVE_LIST_WORDS for tok in content)


def clear_intent_family(transcript: str | None) -> str | None:
    """
    Family named by clear intent wording.

    Phrase hits, a named state, and evaluative sentences count. A bare list of
    positive adjectives does not. Hurt or low-mood wording keeps a low take on sad.
    """
    tokens = _token_list(transcript)
    if not tokens:
        return None
    text = " ".join(tokens)
    classified = classify_transcript_categories(transcript)
    matches: dict[str, list[str]] = classified.get("matches") or {}
    if _hurt_wording(transcript, matches):
        return None

    friction_hits = matches.get("friction_complaint") or []
    friction_phrases = set(LEXICAL_CATEGORIES["friction_complaint"]["phrases"])
    friction_strong = set(LEXICAL_CATEGORIES["friction_complaint"]["strong"])
    complaint_frame = bool(
        re.search(
            r"\b(stuck|hate|hated|useless|ridiculous|tired of|fed up|"
            r"sick of|not working|doesn't work|does not work|need to stop|"
            r"stop telling|stop doing|keep getting|getting this wrong|"
            r"getting it wrong|got this wrong|still wrong|that's wrong|"
            r"that is wrong|doing it wrong)\b",
            text,
        )
    )
    if (
        any(hit in friction_phrases for hit in friction_hits)
        or bool(set(friction_hits) & friction_strong)
        or complaint_frame
        or "frustrated" in tokens
        or "annoyed" in tokens
        or "irritated" in tokens
    ):
        return "frustrated"

    positive_hits = matches.get("positive_reinforcing_upbeat") or []
    positive_phrases = set(LEXICAL_CATEGORIES["positive_reinforcing_upbeat"]["phrases"])
    positive_strong = set(LEXICAL_CATEGORIES["positive_reinforcing_upbeat"]["strong"])
    request_like = bool(re.search(r"\b(would like|i'd like|id like|like to)\b", text))
    preference = bool(
        re.search(
            r"\b(i|we)\s+(really\s+|so\s+)?(like|love|appreciate|enjoy|adore)\b",
            text,
        )
    ) and not request_like
    thanks = bool(re.search(r"\b(thank you|thanks|grateful|proud of|pleased with|happy with|glad you|glad that)\b", text))
    praise_noun = bool(
        re.search(
            r"\b(good|great|nice|excellent|fantastic|amazing|wonderful|awesome)\s+(job|work|round|one)\b",
            text,
        )
    )
    eval_in_sentence = False
    if not _positive_list_only(tokens) and not request_like:
        eval_words = [tok for tok in tokens if tok in _POSITIVE_EVAL_WORDS or tok in positive_strong]
        framed = any(tok not in _POSITIVE_LIST_WORDS for tok in tokens)
        if eval_words and framed and len(tokens) >= 3:
            eval_in_sentence = True
    if (
        any(hit in positive_phrases for hit in positive_hits)
        or bool(set(positive_hits) & positive_strong)
        or preference
        or thanks
        or praise_noun
        or eval_in_sentence
    ):
        return "happy"
    return None


# Spoken words outweigh delivery. Acoustic scores are scaled down when words
# clearly indicate a family, and that family is then given the heavier score.
ACOUSTIC_WEIGHT_WHEN_WORDS = 0.35
WORD_PRECEDENCE_BOOST = 4.0


def indicated_word_family(transcript: str | None) -> str | None:
    """
    Family named by clear word indicators.

    Explicit sad wording wins. Clear praise and complaint come next, then other
    category phrases and tokens. A bare list of positive adjectives is not a
    clear indicator, so delivery can still decide that case.
    """
    tokens = _token_list(transcript)
    if not tokens:
        return None
    classified = classify_transcript_categories(transcript)
    matches: dict[str, list[str]] = classified.get("matches") or {}
    if matches.get("hurt_low"):
        return "sad"

    intent = clear_intent_family(transcript)
    if intent:
        return intent

    if _positive_list_only(tokens):
        return None

    def _has_phrase_or_strong(name: str) -> bool:
        hits = matches.get(name) or []
        if not hits:
            return False
        spec = LEXICAL_CATEGORIES[name]
        phrases = set(spec["phrases"])
        strong = set(spec["strong"])
        return any(hit in phrases or hit in strong for hit in hits) or bool(hits)

    if matches.get("friction_complaint"):
        return "frustrated"
    positive_hits = matches.get("positive_reinforcing_upbeat") or []
    if positive_hits and not _positive_list_only(tokens):
        # Remaining positive hits that are not a bare list still count when
        # they name the state. Other positive tokens stay non-decisive.
        strong = set(LEXICAL_CATEGORIES["positive_reinforcing_upbeat"]["strong"])
        if set(positive_hits) & strong:
            return "happy"
    if matches.get("urgency_directive"):
        return "rushed"
    if matches.get("low_energy_withdrawal"):
        return None
    nervous_hits = matches.get("uneasy_hedge") or []
    if nervous_hits:
        strong = set(LEXICAL_CATEGORIES["uneasy_hedge"]["strong"])
        if set(nervous_hits) & strong:
            return "nervous"
    thinking_hits = matches.get("thinking_pause") or []
    if thinking_hits:
        phrases = set(LEXICAL_CATEGORIES["thinking_pause"]["phrases"])
        strong = set(LEXICAL_CATEGORIES["thinking_pause"]["strong"])
        if any(hit in phrases or hit in strong for hit in thinking_hits):
            return "thinking"
    held_hits = matches.get("held_back") or []
    if held_hits:
        return "suppressed"
    if _has_phrase_or_strong("friction_complaint"):
        return "frustrated"
    return None


def relative_distance_from_baseline(r: float, p: float, v: float) -> float:
    """Mean absolute fractional distance of rate, pitch, and volume from baseline."""
    return (abs(r) + abs(p) + abs(v)) / 3.0


def _category_agrees(family: str, acoustic: dict[str, Any]) -> bool:
    """True when relative movement from baseline points the same way as the category."""
    r = float(acoustic["r"])
    p = float(acoustic["p"])
    v = float(acoustic["v"])
    if family == "happy":
        return (not acoustic["high_arousal"]) and (p > 0.04 or v > 0.04 or r > 0.03)
    if family == "frustrated":
        return r > 0.05 or v > 0.05 or float(acoustic["spike_delta"]) > 0.08
    if family == "rushed":
        return r > 0.05 or v > 0.04
    if family == "nervous":
        return (
            float(acoustic["stab_delta"]) > 0.02
            or float(acoustic["fluc_delta"]) > 0.04
            or p > 0.05
        )
    if family == "sad":
        return p < -0.04 or v < -0.04 or r < -0.04
    if family == "thinking":
        return (
            r < -0.04
            and not acoustic["uneasy"]
            and not acoustic["high_arousal"]
            and float(acoustic["stab_delta"]) <= 0.02
        )
    if family == "suppressed":
        return (
            float(acoustic["fluc_delta"]) < -0.03
            and float(acoustic["stab_delta"]) <= 0.0
            and abs(v) < 0.12
            and not acoustic["high_arousal"]
        )
    return False


def collect_word_indicators(
    transcript: str | None,
    acoustic: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Words on this take indicate a family. Delivery still shapes the decision."""
    classified = classify_transcript_categories(transcript)
    acoustic = acoustic or {}
    rows: list[dict[str, Any]] = []
    for name, hits in (classified.get("matches") or {}).items():
        spec = LEXICAL_CATEGORIES.get(name)
        if not spec or not hits:
            continue
        family = str(spec["family"])
        if name == "uneasy_hedge" and not acoustic.get("uneasy"):
            family = "thinking"
        agrees = False
        if acoustic:
            try:
                agrees = _category_agrees(family, acoustic)
            except (KeyError, TypeError, ValueError):
                agrees = False
        rows.append(
            {
                "words": ", ".join(str(hit) for hit in hits[:4]),
                "category": str(spec["label"]),
                "indicates": family,
                "agrees": bool(agrees),
            }
        )
    intent = clear_intent_family(transcript)
    if intent and not any(row.get("indicates") == intent for row in rows):
        agrees = False
        if acoustic:
            try:
                agrees = _category_agrees(intent, acoustic)
            except (KeyError, TypeError, ValueError):
                agrees = False
        rows.append(
            {
                "words": "clear intent wording",
                "category": (
                    "positive reinforcing and upbeat"
                    if intent == "happy"
                    else "friction or complaint"
                ),
                "indicates": intent,
                "agrees": bool(agrees),
            }
        )
    return rows


def apply_lexical_cues(
    scores: dict[str, float],
    cues: dict[str, list[str]],
    transcript: str | None,
    acoustic: dict[str, Any] | None = None,
) -> list[str]:
    """
    Category nudges from Whisper text, combined with relative acoustic distance.

    A category boosts its family more when rate, pitch, and volume have moved
    the same direction relative to this person's baseline. Words alone stay
    small unless the speaker names the state. Acoustics still dominate a clear
    opposing pattern.
    """
    classified = classify_transcript_categories(transcript)
    matches: dict[str, list[str]] = classified["matches"]
    if not matches:
        return []

    acoustic = acoustic or {
        "r": 0.0,
        "p": 0.0,
        "v": 0.0,
        "distance": 0.0,
        "high_arousal": False,
        "uneasy": False,
        "spike_delta": 0.0,
        "stab_delta": 0.0,
        "fluc_delta": 0.0,
    }
    distance = float(acoustic.get("distance") or 0.0)
    matched_notes: list[str] = []

    for name, hits in matches.items():
        spec = LEXICAL_CATEGORIES.get(name)
        if not spec:
            continue
        family = str(spec["family"])
        # Calm hedges can read as thinking. The same hedges with uneasy delivery stay nervous.
        if name == "uneasy_hedge" and not acoustic.get("uneasy"):
            family = "thinking"
        if family not in scores:
            continue

        strong = family in classified["strong_families"] or bool(
            set(hits) & set(spec["strong"])
        )
        agrees = _category_agrees(family, acoustic)
        base = min(LEXICAL_CAP, LEXICAL_BOOST_PER_HIT * max(1, len(hits)))
        if agrees:
            boost = base * (1.0 + min(distance, 0.45)) + LEXICAL_JOINT_BONUS
            if float(scores.get(family) or 0.0) >= 0.6:
                boost += 0.22
        elif strong:
            boost = max(base, LEXICAL_STRONG_BOOST)
        else:
            boost = base * 0.35
        if strong:
            boost = max(boost, LEXICAL_STRONG_BOOST)
        if not agrees and not strong:
            # Keep a lone category from crossing the decision line by itself.
            room = max(0.0, 0.85 - float(scores.get(family) or 0.0))
            boost = min(boost, room)

        scores[family] = float(scores.get(family) or 0.0) + boost
        label = str(spec["label"])
        note = f"category ({label}): " + ", ".join(hits[:3])
        if agrees:
            note += " · agrees with relative movement"
        cues.setdefault(family, []).append(note)
        matched_notes.append(note)
        for opp in LEXICAL_OPPOSITES.get(family, ()):
            if opp in scores and scores[opp] > 0:
                penalty = LEXICAL_PENALTY * (1.5 if strong else 1.0)
                scores[opp] = max(0.0, float(scores[opp]) - penalty)

    # Clear intent wording names the family even when the voice is quiet or low.
    # Isolated positive adjectives are not clear intent, and hurt wording stays sad.
    hurt_hits = matches.get("hurt_low") or []
    intent = clear_intent_family(transcript)
    if intent == "frustrated" and not hurt_hits:
        scores["frustrated"] = float(scores.get("frustrated") or 0.0) + 1.55
        scores["sad"] = float(scores.get("sad") or 0.0) * 0.22
        scores["happy"] = float(scores.get("happy") or 0.0) * 0.45
        cues.setdefault("frustrated", []).append("clear intent wording")
        cues.setdefault("frustrated", []).append("important complaint wording")
        matched_notes.append("clear intent wording")
    elif intent == "happy" and not hurt_hits:
        scores["happy"] = float(scores.get("happy") or 0.0) + 1.55
        scores["sad"] = float(scores.get("sad") or 0.0) * 0.22
        cues.setdefault("happy", []).append("clear intent wording")
        cues.setdefault("happy", []).append("important praise wording")
        matched_notes.append("clear intent wording")
    return matched_notes


def default_thresholds() -> dict[str, float]:
    return deepcopy(DEFAULT_THRESHOLDS)


def detection_parameter_rows(
    thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Flat rows for Admin / docs: family, rule, and the threshold values it uses."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    rows: list[dict[str, Any]] = []
    for family in STATES:
        rule = FAMILY_RULES[family]
        used = {
            key: th[key]
            for key in rule["thresholds"]
            if key in th
        }
        rows.append(
            {
                "family": family,
                "folds": ", ".join(rule["folds"]) or "—",
                "keys_off": rule["keys_off"],
                "gates": rule["gates"],
                "thresholds": ", ".join(f"{k}={v}" for k, v in used.items()),
                "lexical": ", ".join(
                    str(spec["label"])
                    for spec in LEXICAL_CATEGORIES.values()
                    if spec["family"] == family
                )
                or "—",
            }
        )
    return rows


def aligned_pitch(pitch: float, baseline_pitch: float) -> float:
    """
    Fold an octave-shifted pitch track back toward the baseline.

    Pitch tracking sometimes reports half or double the spoken pitch. A take
    near half or double the baseline is compared at the matching octave, so
    ordinary speech is not read as a large pitch drop.
    """
    if pitch <= 60.0 or baseline_pitch <= 0.0:
        return pitch
    ratio = pitch / baseline_pitch
    if 0.42 <= ratio <= 0.58:
        return pitch * 2.0
    if 1.70 <= ratio <= 2.30:
        return pitch / 2.0
    return pitch


def percent_deviations(
    features: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float]:
    """Live % deviation of rate / pitch / volume vs baseline."""

    def _pct(key: str) -> float:
        base = float(baseline.get(key) or 0.0)
        val = float(features.get(key) or 0.0)
        if key == "pitch":
            val = aligned_pitch(val, base)
        if abs(base) < 1e-9:
            return 0.0
        return round(100.0 * (val - base) / abs(base), 1)

    return {
        "rate_pct": _pct("rate"),
        "pitch_pct": _pct("pitch"),
        "volume_pct": _pct("volume"),
    }


def _delta(features: dict[str, Any], baseline: dict[str, Any], key: str) -> float:
    base = float(baseline.get(key) or 0.0)
    val = float(features.get(key) or 0.0)
    if key == "pitch":
        val = aligned_pitch(val, base)
    if abs(base) < 1e-9:
        return 0.0
    return (val - base) / abs(base)


# Scenario temperatures. Higher means the decision stays softer.
SCENARIO_TEMPERATURE: dict[str, float] = {
    "test": 1.0,
    "live": 1.35,
    "enroll": 1.15,
    "enrollment": 1.25,
}
TEMPERATURE_HOLD_FROM = 1.25
BASELINE_MATURE_SAMPLES = 12.0


def baseline_maturity(baseline: dict[str, Any] | None) -> tuple[float, float]:
    """
    Return (sample_count, confidence 0–1) for how refined the baseline is.

    Missing sample_count is treated as already settled so older baselines and
    fixtures keep the previous decision line.
    """
    if not baseline or baseline.get("sample_count") is None:
        samples = 8.0
    else:
        samples = max(0.0, float(baseline.get("sample_count") or 0.0))
    # Confirmed and corrected readings also settle the decision for this person.
    samples += max(0.0, float((baseline or {}).get("feedback_samples") or 0.0))
    confidence = min(1.0, max(0.0, samples / BASELINE_MATURE_SAMPLES))
    return samples, confidence


def scenario_temperature(
    scenario: str,
    baseline: dict[str, Any] | None,
    *,
    margin: float,
    agreement: bool,
) -> float:
    """
    Temperature for this scenario, cooled as the baseline is refined.

    A young baseline stays warmer. A close call warms further. Agreement
    between the leading family and its wording category cools the decision.
    """
    base = SCENARIO_TEMPERATURE.get(scenario, SCENARIO_TEMPERATURE["test"])
    _samples, confidence = baseline_maturity(baseline)
    temp = base * (1.45 - 0.55 * confidence)
    if margin < 0.45:
        temp *= 1.18
    if agreement:
        temp *= 0.88
    return round(max(0.55, temp), 3)


def tempered_probabilities(
    scores: dict[str, float],
    temperature: float,
) -> dict[str, float]:
    """Softmax over family scores. Higher temperature flattens the lead."""
    temp = max(float(temperature), 0.2)
    weights = {name: max(0.0, float(scores.get(name) or 0.0)) for name in STATES}
    # Neutral competes as a mild anchor so a weak lead does not look certain.
    weights["neutral"] = max(weights.get("neutral") or 0.0, 0.55)
    peak = max(weights.values()) if weights else 0.0
    exps = {
        name: math.exp((value - peak) / temp) for name, value in weights.items()
    }
    total = sum(exps.values()) or 1.0
    return {name: value / total for name, value in exps.items()}


INTENSITY_LEVELS = ("none", "low", "moderate", "high")
_INTENSITY_RANK = {name: index for index, name in enumerate(INTENSITY_LEVELS)}

_SOFTENER_RE = re.compile(
    r"\b(a bit|a little|slightly|somewhat|kind of|kinda|mildly|not that|not very|sort of)\b"
)
_INTENSIFIER_RE = re.compile(
    r"\b(so|really|very|extremely|completely|totally|absolutely|incredibly|super|furious)\b"
)
_STRONG_FRICTION_RE = re.compile(
    r"\b(sick of|fed up|had enough|can't stand|cannot stand|ridiculous|useless|"
    r"unacceptable|hate|hated|furious|livid|enough already|waste of)\b"
)
_MILD_FRICTION_RE = re.compile(
    r"\b(annoyed|annoying|frustrated|irritated|irritating|ugh|come on)\b"
)
_STRONG_PRAISE_RE = re.compile(
    r"\b(love|loved|amazing|fantastic|wonderful|incredible|perfect|excellent)\b"
)
_AGENT_RE = re.compile(
    r"\b(you|you're|youre|you've|youve|you'd|youd|your|yourself)\b"
)


def directed_at_agent(transcript: str | None) -> bool:
    """True when the wording is aimed at the listener."""
    text = " ".join(_token_list(transcript))
    return bool(text) and bool(_AGENT_RE.search(text))


def intensity_level(score: float) -> str:
    """Map a 0–1 intensity score onto none, low, moderate, or high."""
    value = max(0.0, min(1.0, float(score)))
    if value < 0.18:
        return "none"
    if value < 0.42:
        return "low"
    if value < 0.68:
        return "moderate"
    return "high"


def intensity_label(level: str | None, *, note: str | None = None) -> str:
    """Short label for the monitor and the feedback question."""
    if note:
        return note
    if not level or level == "none":
        return "settled"
    return str(level)


def nudge_intensity_bias(bias: float, predicted: str, corrected: str) -> float:
    """Move the personal intensity offset toward the corrected level."""
    delta = _INTENSITY_RANK.get(corrected, 1) - _INTENSITY_RANK.get(predicted, 1)
    return round(max(-0.28, min(0.28, float(bias) + delta * 0.06)), 4)


def _wording_intensity(transcript: str | None, state: str) -> tuple[float | None, list[str]]:
    text = " ".join(_token_list(transcript))
    if not text:
        return None, []
    notes: list[str] = []
    softened = bool(_SOFTENER_RE.search(text))
    intensified = bool(_INTENSIFIER_RE.search(text))
    strong_friction = bool(_STRONG_FRICTION_RE.search(text))
    mild_friction = bool(_MILD_FRICTION_RE.search(text))
    strong_praise = bool(_STRONG_PRAISE_RE.search(text))
    if softened:
        notes.append("softened wording")
    if intensified and (
        strong_friction
        or mild_friction
        or strong_praise
        or state in ("frustrated", "happy", "rushed", "nervous", "sad")
    ):
        notes.append("intensified wording")
    if strong_friction:
        notes.append("strong complaint wording")
        score = 0.86 if intensified else 0.78
    elif mild_friction or state == "frustrated":
        notes.append("complaint wording")
        score = 0.50
        if intensified:
            score = 0.74
    elif strong_praise or (state == "happy" and intensified):
        notes.append("strong positive wording")
        score = 0.76
    elif state == "happy":
        notes.append("positive wording")
        score = 0.48
    elif state in ("rushed", "nervous", "sad") and intensified:
        score = 0.70
    elif state in ("rushed", "nervous", "sad"):
        score = 0.46
    else:
        score = 0.22 if mild_friction else None
    if score is None:
        return None, notes
    if softened:
        score = min(score, 0.34)
    return score, notes


def estimate_intensity(
    features: dict[str, Any],
    baseline: dict[str, Any],
    *,
    state: str,
    transcript: str | None = None,
    scores: dict[str, float] | None = None,
    bias: float = 0.0,
) -> dict[str, Any]:
    """
    Intensity of the current state, separate from which state was chosen.

    Wording strength and delivery extremes both count. A softened complaint
    stays low unless the delivery itself is extreme. Strong complaint wording
    stays at least moderate even when the voice is quiet.     On a neutral take,
    mild agitation is reported as low intensity without changing the state.
    """
    r = _delta(features, baseline, "rate")
    p = _delta(features, baseline, "pitch")
    v = _delta(features, baseline, "volume")
    stab_delta = float(features.get("pitch_stability") or 0.0) - float(
        baseline.get("pitch_stability") or 0.0
    )
    spike_delta = float(features.get("volume_spike") or 0.0) - float(
        baseline.get("volume_spike") or 0.0
    )
    fluc_delta = float(features.get("volume_fluctuation") or 0.0) - float(
        baseline.get("volume_fluctuation") or 0.0
    )
    state = canonicalize_state(state)
    notes: list[str] = []

    rise = (
        min(max(r, 0.0) / 0.35, 1.0) * 0.28
        + min(max(p, 0.0) / 0.30, 1.0) * 0.18
        + min(max(v, 0.0) / 0.30, 1.0) * 0.20
        + min(max(spike_delta, 0.0) / 0.45, 1.0) * 0.20
        + min(max(stab_delta, 0.0) / 0.20, 1.0) * 0.08
        + min(max(fluc_delta, 0.0) / 0.25, 1.0) * 0.06
    )
    drop = (
        min(max(-p, 0.0) / 0.30, 1.0) * 0.34
        + min(max(-v, 0.0) / 0.30, 1.0) * 0.34
        + min(max(-r, 0.0) / 0.30, 1.0) * 0.32
    )
    agitation = min(
        1.0,
        min(max(spike_delta, 0.0) / 0.35, 1.0) * 0.42
        + min(max(r, 0.0) / 0.30, 1.0) * 0.28
        + min(max(stab_delta, 0.0) / 0.18, 1.0) * 0.18
        + min(max(v, 0.0) / 0.28, 1.0) * 0.12,
    )
    if state == "sad":
        acoustic = drop
        notes.append("low-energy distance from baseline")
    elif state == "neutral":
        acoustic = agitation * 0.85
    elif state == "thinking":
        acoustic = drop * 0.7
        notes.append("slower distance from baseline")
    elif state == "suppressed":
        held = min(
            1.0,
            min(max(-fluc_delta, 0.0) / 0.18, 1.0) * 0.55
            + min(max(-stab_delta, 0.0) / 0.08, 1.0) * 0.45,
        )
        acoustic = held
        notes.append("held movement from baseline")
    else:
        acoustic = rise
    if agitation >= 0.45:
        notes.append("delivery well away from baseline")
    elif agitation >= 0.22:
        notes.append("delivery a little away from baseline")

    wording, wording_notes = _wording_intensity(transcript, state)
    notes.extend(wording_notes)
    if wording is None:
        combined = acoustic
    else:
        combined = 0.62 * wording + 0.38 * acoustic
        if wording <= 0.34 and acoustic < 0.72:
            combined = min(combined, 0.38)
        if wording >= 0.74:
            combined = max(combined, 0.62 if acoustic < 0.50 else 0.74)

    combined = max(0.0, min(1.0, combined + float(bias or 0.0)))
    level = intensity_level(combined)
    note = None
    scores = scores or {}
    frustrated_score = float(scores.get("frustrated") or 0.0)
    text = " ".join(_token_list(transcript))
    mild_words = bool(text) and (
        bool(_MILD_FRICTION_RE.search(text)) or bool(_SOFTENER_RE.search(text))
    )
    if state == "neutral" and (
        agitation >= 0.22 or frustrated_score >= 0.45 or mild_words
    ):
        if level == "none":
            level = "low"
            combined = max(combined, 0.22)
        if level == "low":
            note = "mild agitation"
            notes.append("mild agitation while the state stays neutral")
    aimed = directed_at_agent(transcript) and (
        state == "frustrated" or note == "mild agitation" or mild_words
    )
    if aimed:
        notes.append("wording aimed at the agent")
    return {
        "intensity": level,
        "intensity_score": round(combined, 3),
        "intensity_label": intensity_label(level, note=note),
        "intensity_note": note,
        "intensity_cues": notes,
        "directed_at_agent": bool(aimed),
        "agitation": round(agitation, 3),
    }


def _with_intensity(
    result: dict[str, Any],
    features: dict[str, Any],
    baseline: dict[str, Any],
    transcript: str | None,
    bias: float,
) -> dict[str, Any]:
    result.update(
        estimate_intensity(
            features,
            baseline,
            state=str(result.get("state") or "neutral"),
            transcript=transcript,
            scores=result.get("scores") if isinstance(result.get("scores"), dict) else {},
            bias=bias,
        )
    )
    return result


def _feature_distance(current: dict[str, Any], prior: dict[str, Any]) -> float:
    diffs: list[float] = []
    for key in ("rate", "pitch", "volume"):
        left = float(current.get(key) or 0.0)
        right = float(prior.get(key) or 0.0)
        denom = max(abs(left), abs(right), 1e-6)
        diffs.append(abs(left - right) / denom)
    return sum(diffs) / len(diffs) if diffs else 1.0


def apply_recent_feedback(
    scores: dict[str, float],
    cues: dict[str, list[str]],
    features: dict[str, Any],
    recent: list[dict[str, Any]] | None,
    *,
    word_family: str | None,
) -> None:
    """
    Let recent confirmed readings for this person influence a similar take.

    Clear word indicators still decide the family. Recent memory only nudges
    delivery that looks like a reading this person already confirmed.
    """
    if word_family or not recent:
        return
    seen: set[str] = set()
    for item in reversed(recent[-12:]):
        prior = item.get("features")
        confirmed_states = normalize_states(
            item.get("confirmed_states") or item.get("confirmed_state")
        )
        if not isinstance(prior, dict):
            continue
        if _feature_distance(features, prior) > 0.14:
            continue
        for confirmed in confirmed_states:
            if confirmed not in STATES or confirmed in seen:
                continue
            seen.add(confirmed)
            if confirmed == "neutral":
                for name in list(scores):
                    if name != "neutral":
                        scores[name] = max(0.0, float(scores.get(name) or 0.0) - 0.28)
                cues.setdefault("neutral", []).append(
                    "similar to a recently confirmed neutral take"
                )
            elif confirmed in scores:
                scores[confirmed] = float(scores.get(confirmed) or 0.0) + 0.32
                cues.setdefault(confirmed, []).append(
                    "similar to a recently confirmed "
                    f"{display_state_label(confirmed).lower()} take"
                )


def classify_state(
    features: dict[str, Any],
    baseline: dict[str, Any] | None,
    thresholds: dict[str, float] | None = None,
    *,
    transcript: str | None = None,
    scenario: str = "test",
    intensity_bias: float = 0.0,
    recent_feedback: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Classify emotional/voice state relative to a personal baseline.

    Emits only the router families. Acoustics are primary and relative to
    this person's baseline. Optional Whisper `transcript` maps words into
    intent categories and combines them with that relative movement.
    """
    th = thresholds or DEFAULT_THRESHOLDS
    if baseline is None:
        return {
            "state": "warming_up",
            "score": 0.0,
            "deviations": {"rate_pct": 0.0, "pitch_pct": 0.0, "volume_pct": 0.0},
            "cues": ["baseline not locked"],
            "scenario": scenario,
            "temperature": None,
            "confidence": 0.0,
            "intensity": "none",
            "intensity_score": 0.0,
            "intensity_label": "settled",
            "intensity_note": None,
            "intensity_cues": [],
            "directed_at_agent": False,
            "agitation": 0.0,
        }

    r = _delta(features, baseline, "rate")
    p = _delta(features, baseline, "pitch")
    v = _delta(features, baseline, "volume")
    pitch_stab = float(features.get("pitch_stability") or 0.0)
    base_stab = float(baseline.get("pitch_stability") or 0.0)
    stab_delta = pitch_stab - base_stab
    vol_spike = float(features.get("volume_spike") or 0.0)
    base_spike = float(baseline.get("volume_spike") or 0.0)
    spike_delta = vol_spike - base_spike
    vol_fluc = float(features.get("volume_fluctuation") or 0.0)
    base_fluc = float(baseline.get("volume_fluctuation") or 0.0)
    fluc_delta = vol_fluc - base_fluc

    distance = relative_distance_from_baseline(r, p, v)
    preview = classify_transcript_categories(transcript)

    # Near-baseline takes stay neutral — calm / focused / confident live here.
    # A question or a hedge does not leave this band by itself.
    near_quiet = (
        abs(r) < 0.08
        and abs(p) < 0.08
        and abs(v) < 0.08
        and abs(stab_delta) < 0.05
        and abs(spike_delta) < 0.15
        and abs(fluc_delta) < 0.08
    )
    intent_family = clear_intent_family(transcript)
    word_family = indicated_word_family(transcript)
    if near_quiet and not intent_family and not word_family:
        samples, base_conf = baseline_maturity(baseline)
        temp = scenario_temperature(
            scenario, baseline, margin=1.0, agreement=True
        )
        quiet_scores = {s: 0.0 for s in STATES}
        quiet_scores["neutral"] = 1.0
        probs = tempered_probabilities(quiet_scores, temp)
        quiet = {
            "state": "neutral",
            "score": 0.0,
            "deviations": percent_deviations(features, baseline),
            "cues": ["within personal baseline band"],
            "word_indicators": collect_word_indicators(
                transcript,
                {
                    "r": r,
                    "p": p,
                    "v": v,
                    "distance": distance,
                    "high_arousal": False,
                    "uneasy": False,
                    "spike_delta": spike_delta,
                    "stab_delta": stab_delta,
                    "fluc_delta": fluc_delta,
                },
            ),
            "scores": quiet_scores,
            "scenario": scenario,
            "temperature": temp,
            "confidence": round(float(probs.get("neutral") or 0.0), 3),
            "baseline_samples": round(samples, 1),
            "baseline_confidence": round(base_conf, 3),
            "margin": 1.0,
            "held_for_confidence": False,
            "probabilities": {k: round(v, 3) for k, v in probs.items()},
            "lead_state": "neutral",
            "states": ["neutral"],
        }
        return _with_intensity(quiet, features, baseline, transcript, intensity_bias)

    scores: dict[str, float] = {s: 0.0 for s in STATES}
    cues: dict[str, list[str]] = {s: [] for s in STATES}

    # Rushed family: faster rate + elevated volume; hurried clip; impatient push.
    if r > th["rate_high"]:
        scores["rushed"] += 1.0
        cues["rushed"].append("faster rate")
    if v > th["vol_high"]:
        scores["rushed"] += 0.8
        cues["rushed"].append("elevated volume")
    if r > th["rate_clip"]:
        scores["rushed"] += 0.45
        cues["rushed"].append("clipped / hurried pace")
    if r > th["rate_clip"] * 0.8 and v > 0.04:
        scores["rushed"] += 0.25
        cues["rushed"].append("pressured pace")

    pitch_hz = float(features.get("pitch") or 0.0)
    pitch_reliable = pitch_hz > 60.0  # ignore failed F0 tracks as "low pitch"

    # High-arousal / agitation (frustrated family) — spikes, clipped push,
    # variable pitch under pressure. Bright pitch+volume alone is happy.
    high_arousal = (
        (spike_delta > th["vol_spike"] * 0.55)
        or (r > th["rate_clip"] and (v > th["vol_high"] * 0.4 or spike_delta > 0.08))
        or (
            stab_delta > th["pitch_unstable"]
            and (v > th["vol_high"] * 0.45 or spike_delta > 0.1 or r > th["rate_clip"] * 0.7)
        )
    )

    # Frustrated family (includes former irritated edge / snap).
    if r > th["rate_clip"]:
        scores["frustrated"] += 0.95 + 0.75
        cues["frustrated"].append("clipped/faster rate")
    if pitch_reliable and (p > th["pitch_high"] or stab_delta > th["pitch_unstable"]):
        scores["frustrated"] += 1.05 + 0.95
        cues["frustrated"].append("higher or variable pitch")
    elif stab_delta > th["pitch_unstable"] and not pitch_reliable:
        scores["frustrated"] += 0.55 + 0.5
        cues["frustrated"].append("variable delivery")
    if spike_delta > th["vol_spike"]:
        scores["frustrated"] += 1.15 + 0.85
        cues["frustrated"].append("spiky volume")
    elif v > th["vol_high"] * 0.85:
        scores["frustrated"] += 0.75 + 0.9
        cues["frustrated"].append("elevated volume")
    elif v > th["vol_high"] * 0.45 and stab_delta > th["pitch_unstable"] * 0.4:
        scores["frustrated"] += 0.7
        cues["frustrated"].append("edgy / tightened delivery")

    # Nervous family: unstable pitch + uneven rate + fluctuating volume.
    # Also pressed (stressed), restless (anxious), hesitant (uncertain).
    if pitch_reliable and (
        p > th["pitch_high"] * 0.7 or stab_delta > th["pitch_unstable"]
    ):
        scores["nervous"] += 1.0
        cues["nervous"].append("unstable/elevated pitch")
    if abs(r) > abs(th["rate_high"]) * 0.5 and r > 0:
        scores["nervous"] += 0.5
        cues["nervous"].append("uneven/faster rate")
    if v < 0 and fluc_delta > th["vol_fluctuate"]:
        scores["nervous"] += 1.0
        cues["nervous"].append("softer fluctuating volume")
    elif fluc_delta > th["vol_fluctuate"]:
        scores["nervous"] += 0.6
        cues["nervous"].append("fluctuating volume")
    if stab_delta > th["pitch_unstable"] * 0.6 and v > 0.02 and spike_delta <= th["vol_spike"]:
        scores["nervous"] += 0.45
        cues["nervous"].append("pressed / tight delivery")
    if r > 0.04 and fluc_delta > th["vol_fluctuate"] * 0.7:
        scores["nervous"] += 0.35
        cues["nervous"].append("restless fluctuation")
    if r < -0.04 and stab_delta > 0.03:
        scores["nervous"] += 0.3
        cues["nervous"].append("hesitant pace")

    flatter_than_base = pitch_stab <= base_stab * 0.85 or (
        pitch_stab < th["pitch_flat_max"] and stab_delta < -0.02
    )

    # Low energy stays a cue until a clear sad or withdrawn pattern appears.
    if r < th["rate_low"] and v < th["vol_low"] * 0.7:
        cues["neutral"].append("slowing rate with dropping volume")
    elif r < th["rate_low"] and v <= 0:
        cues["neutral"].append("slowing rate")
    elif v < th["vol_low"] and r <= 0:
        cues["neutral"].append("dropping volume")
    if r < th["rate_low"] * 0.6 and flatter_than_base:
        cues["neutral"].append("slower and flatter")
    if flatter_than_base and (r < -0.04 or v < -0.06) and spike_delta <= 0.08:
        cues["neutral"].append("flat delivery with lower energy")

    # Thinking: slower and steadier than this person's baseline.
    # One cue stays light. A cluster can clear the decision line.
    thinking_cues = 0
    # A drop in loudness is low energy, not thinking. Thinking stays near this
    # person's usual volume and slows down.
    if (
        not high_arousal
        and v >= th["vol_low"]
        and not (stab_delta > th["pitch_unstable"] * 0.55 or fluc_delta > th["vol_fluctuate"] * 0.7)
    ):
        if r < -0.06:
            scores["thinking"] += 0.38
            cues["thinking"].append("slower than baseline")
            thinking_cues += 1
        if r < th["rate_low"]:
            scores["thinking"] += 0.42
            cues["thinking"].append("clearly slower pace")
            thinking_cues += 1
        if flatter_than_base and stab_delta <= 0.0:
            scores["thinking"] += 0.34
            cues["thinking"].append("steadier pitch")
            thinking_cues += 1
        if abs(v) < 0.10 and fluc_delta <= 0.02 and spike_delta <= 0.08 and r < -0.03:
            scores["thinking"] += 0.28
            cues["thinking"].append("even volume while the pace slows")
            thinking_cues += 1
        if thinking_cues < 2:
            scores["thinking"] = min(scores["thinking"], 0.72)

    # Suppressed: less movement than baseline, loudness still near baseline.
    suppressed_cues = 0
    held_drop = v < th["vol_low"] and r < th["rate_low"]
    if not high_arousal and not held_drop and fluc_delta <= 0.02:
        if fluc_delta < -0.04:
            scores["suppressed"] += 0.40
            cues["suppressed"].append("less volume movement than baseline")
            suppressed_cues += 1
        if stab_delta < -0.015:
            scores["suppressed"] += 0.38
            cues["suppressed"].append("tighter pitch than baseline")
            suppressed_cues += 1
        if abs(v) < 0.10 and v > th["vol_low"]:
            scores["suppressed"] += 0.28
            cues["suppressed"].append("volume held near baseline")
            suppressed_cues += 1
        if spike_delta <= 0.05 and r < 0.06 and (fluc_delta < -0.03 or stab_delta < -0.01):
            scores["suppressed"] += 0.18
            cues["suppressed"].append("no spike while delivery is held")
            suppressed_cues += 1
        if suppressed_cues < 2:
            scores["suppressed"] = min(scores["suppressed"], 0.72)

    # Happy family: brighter pitch + energy + livelier rate (excited / playful).
    # A fast take can still be happy. Spiky frustrated delivery is what holds happy back.
    spiky_delivery = spike_delta > th["vol_spike"] * 0.55
    if not spiky_delivery:
        if pitch_reliable and p > th["pitch_high"] * 0.55:
            scores["happy"] += 1.15
            cues["happy"].append("brighter / higher pitch")
        if v > th["vol_high"] * 0.55 and spike_delta <= th["vol_spike"]:
            scores["happy"] += 1.0
            cues["happy"].append("more energy / volume")
        if r > th["rate_high"] * 0.45:
            scores["happy"] += 0.85
            cues["happy"].append("livelier rate")
        if pitch_reliable and p > 0.05 and v > 0.05 and r >= -0.05 and spike_delta <= 0.1:
            scores["happy"] += 0.55
            cues["happy"].append("upbeat vs baseline")
        if pitch_reliable and p > th["pitch_high"] * 0.4 and r > th["rate_high"] * 0.35:
            scores["happy"] += 0.35
            cues["happy"].append("bright and quicker")
        if (
            pitch_reliable
            and p > 0.06
            and v > 0.04
            and spike_delta <= th["vol_spike"] * 0.5
            and stab_delta > 0.02
        ):
            scores["happy"] += 0.25
            cues["happy"].append("light bounce")

    # Sad (includes former depressed): clear low-arousal only.
    low_pitch = pitch_reliable and p < th["pitch_low"]
    soft_vol = v < th["vol_low"]
    slow_rate = r < th["rate_low"]
    clear_low_pitch = low_pitch and p <= th["pitch_low"] * 1.05
    clear_soft = soft_vol and v <= th["vol_low"] * 0.95
    clear_slow = slow_rate and r <= th["rate_low"] * 0.95
    low_cue_count = sum((clear_low_pitch, clear_soft, clear_slow))
    bright_energy = v > th["vol_high"] * 0.35 or (
        pitch_reliable and p > th["pitch_high"] * 0.35
    )
    if not bright_energy and not high_arousal and low_cue_count >= 2:
        if clear_low_pitch and (clear_soft or clear_slow):
            scores["sad"] += 1.15
            cues["sad"].append("lower pitch")
            if clear_soft:
                scores["sad"] += 1.0
                cues["sad"].append("softer volume")
            if clear_slow:
                scores["sad"] += 0.95
                cues["sad"].append("slower rate")
        elif clear_soft and clear_slow and not (pitch_reliable and p > 0):
            scores["sad"] += 1.0
            cues["sad"].append("softer volume")
            scores["sad"] += 0.95
            cues["sad"].append("slower rate")
        if low_cue_count >= 3:
            scores["sad"] += 0.45
            cues["sad"].append("full low-arousal triad")
        if flatter_than_base and clear_low_pitch and (clear_soft or clear_slow):
            scores["sad"] += 0.85
            cues["sad"].append("flat pitch with low energy")
        if clear_soft and clear_slow and flatter_than_base:
            scores["sad"] += 0.55
            cues["sad"].append("withdrawn / little recovery energy")
        elif (
            flatter_than_base
            and fluc_delta < -0.05
            and spike_delta <= 0
            and clear_soft
            and r <= 0
        ):
            scores["sad"] += 0.4
            cues["sad"].append("little recovery energy")

    # Happy and sad can both be present (Larsen, McGraw, Cacioppo, 2001).
    # Happy and frustrated are not a documented exclusive pair, so a clear
    # score on each stays. A weak opposite cue still yields to a clear lead.
    if scores["happy"] >= th["strong_score"] and 0 < scores["sad"] < th["strong_score"]:
        scores["sad"] *= 0.12
        cues["sad"].append("weaker than a clear happy reading")
    elif scores["sad"] >= th["strong_score"] and 0 < scores["happy"] < th["strong_score"]:
        scores["happy"] *= 0.15
        cues["happy"].append("weaker than a clear sad reading")

    uneasy = (
        stab_delta > th["pitch_unstable"] * 0.55
        or fluc_delta > th["vol_fluctuate"] * 0.7
    )

    lexical_acoustic = {
        "r": r,
        "p": p,
        "v": v,
        "distance": distance,
        "high_arousal": high_arousal,
        "uneasy": uneasy,
        "spike_delta": spike_delta,
        "stab_delta": stab_delta,
        "fluc_delta": fluc_delta,
    }
    acoustic_scores = {name: float(scores.get(name) or 0.0) for name in scores}
    if word_family:
        for name in list(scores):
            scores[name] = float(scores.get(name) or 0.0) * ACOUSTIC_WEIGHT_WHEN_WORDS
    apply_lexical_cues(
        scores,
        cues,
        transcript,
        lexical_acoustic,
    )
    if word_family and word_family in scores:
        scores[word_family] = float(scores.get(word_family) or 0.0) + WORD_PRECEDENCE_BOOST
        cues.setdefault(word_family, []).append("words take precedence")
    indicators = collect_word_indicators(transcript, lexical_acoustic)
    apply_recent_feedback(
        scores,
        cues,
        features,
        recent_feedback,
        word_family=word_family,
    )

    ranked = sorted(
        ((name, sc) for name, sc in scores.items() if name != "neutral"),
        key=lambda item: item[1],
        reverse=True,
    )
    best_name, best_score = ranked[0] if ranked else ("neutral", 0.0)
    if best_score < th["strong_score"]:
        state = "neutral"
        matched = ["no strong deviation from baseline"]
        score = best_score
    else:
        state = best_name
        matched = [c for c in cues[best_name] if not c.startswith("suppressed —") and not c.startswith("held back")] or [
            f"score {best_score:.1f}"
        ]
        score = best_score

        def _pick(name: str) -> None:
            nonlocal state, matched, score
            state = name
            matched = [c for c in cues[name] if not c.startswith("suppressed —") and not c.startswith("held back")] or [
                f"score {scores[name]:.1f}"
            ]
            score = scores[name]

        # Near-ties: frustrated family wins when spike/agitation or its words are present.
        if (
            state in ("rushed", "happy", "nervous")
            and scores["frustrated"] >= best_score - 0.45
            and (
                spike_delta > th["vol_spike"] * 0.55
                or high_arousal
                or any("word cue (frustrated)" in c for c in cues["frustrated"])
            )
        ):
            _pick("frustrated")
        if (
            state in ("sad", "happy")
            and scores["frustrated"] >= 0.9
            and any("word cue (frustrated)" in c for c in cues["frustrated"])
            and scores["frustrated"] >= best_score - 0.85
        ):
            _pick("frustrated")
        if state == "sad" and scores["happy"] >= best_score - 0.35:
            if p > 0 or v > th["vol_high"] * 0.3:
                _pick("happy")
        if (
            state == "happy"
            and scores["sad"] >= best_score - 0.2
            and clear_low_pitch
            and clear_soft
        ):
            _pick("sad")
        # Thinking and suppressed lose to a clearer emotional pattern.
        if state in ("thinking", "suppressed"):
            for rival in ("frustrated", "happy", "sad", "rushed", "nervous"):
                if scores[rival] >= th["strong_score"] and scores[rival] >= scores[state] - 0.12:
                    if rival == "nervous" and not uneasy:
                        continue
                    _pick(rival)
                    break
        if state == "thinking" and scores["sad"] >= th["strong_score"]:
            _pick("sad")
        if state == "suppressed" and scores["sad"] >= th["strong_score"]:
            _pick("sad")
        # Clear intent wording outranks a quiet or low delivery.
        if intent_family in ("happy", "frustrated") and state != intent_family:
            if intent_family in scores:
                _pick(intent_family)
        if state == "sad" and low_cue_count < 2:
            for name, sc in ranked:
                if name == "sad":
                    continue
                if sc >= th["strong_score"]:
                    _pick(name)
                    break
            else:
                state = "neutral"
                matched = ["no clear low-arousal pattern"]
                score = 0.0

    if word_family and word_family in STATES:
        if state != word_family:
            state = word_family
            matched = [
                c
                for c in cues[word_family]
                if not c.startswith("suppressed —") and not c.startswith("held back")
            ] or ["words take precedence"]
            score = float(scores.get(word_family) or score)
        elif "words take precedence" not in matched:
            matched = ["words take precedence", *matched]

    # Ordinary speech should not polarize to sad from delivery alone.
    # Hurt or low-mood wording still keeps sad.
    # A bare list of positive adjectives on a clear low delivery can stay sad.
    spoken = " ".join(_token_list(transcript))
    if spoken and word_family != "sad":
        bare_positive = _positive_list_only(_token_list(transcript))
        if state == "sad" and not bare_positive:
            state = "neutral"
            matched = ["ordinary wording — delivery alone is not sad"]
            score = 0.0

    state = canonicalize_state(state)
    if state not in STATES:
        state = "neutral"

    ordered = sorted(scores.values(), reverse=True)
    lead = float(ordered[0]) if ordered else 0.0
    runner = float(ordered[1]) if len(ordered) > 1 else 0.0
    margin = max(0.0, lead - runner)
    lead_name = max(scores, key=lambda name: scores[name]) if scores else "neutral"
    agreement = any(
        "agrees with relative movement" in cue for cue in cues.get(lead_name, [])
    )
    samples, base_conf = baseline_maturity(baseline)
    temp = scenario_temperature(
        scenario, baseline, margin=margin, agreement=agreement
    )
    probs = tempered_probabilities(scores, temp)
    held = False
    present = [
        name
        for name, value in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if name != "neutral" and float(value) >= th["strong_score"]
    ]
    # Words can lead, but a family that was already clear in the delivery stays.
    for name, value in sorted(acoustic_scores.items(), key=lambda item: item[1], reverse=True):
        if name != "neutral" and value >= th["strong_score"] and name not in present:
            present.append(name)
    if word_family and word_family in STATES and word_family != "neutral" and word_family not in present:
        present.insert(0, word_family)
    if state != "neutral" and state not in present and float(scores.get(state) or 0.0) >= th["strong_score"]:
        present.insert(0, state)
    # Ordinary wording already dropped a delivery-only sad reading.
    if state != "sad" and "sad" in present and word_family != "sad" and spoken and not _positive_list_only(_token_list(transcript)):
        present = [name for name in present if name != "sad"]
    if state == "neutral":
        present = []

    # Warm decisions need a clearer lead before leaving neutral.
    # A close call between two clear families stays a mix. It is not held back.
    intent_holds = bool(word_family) and state == word_family
    clear_mix = len(present) >= 2
    if (
        state != "neutral"
        and temp >= TEMPERATURE_HOLD_FROM
        and not intent_holds
        and not clear_mix
    ):
        need_score = th["strong_score"] * (0.72 + 0.28 * temp)
        need_margin = 0.18 * temp
        if (float(score) < need_score or margin < need_margin) and float(score) < (
            th["strong_score"] + 0.85
        ):
            held = True
            matched = [
                f"held at neutral — temperature {temp:.2f} needs a clearer lead",
                f"model lead was {state}",
            ]
            state = "neutral"
            score = float(score)
            present = []

    if state != "neutral" and state not in present:
        present.insert(0, state)
    if not present:
        present = ["neutral"]
        if state != "neutral" and not held:
            state = "neutral"
    elif state == "neutral" and not held:
        state = present[0]
    elif state in present:
        present = [state, *[name for name in present if name != state]]
    present = normalize_states(present)
    if state not in present:
        state = present[0]

    confidence = float(probs.get(state) or 0.0)
    if held:
        confidence = min(confidence, 0.55)
    if len(present) > 1:
        matched = [
            "also present: " + display_states_label([name for name in present if name != state]),
            *matched,
        ]

    decided = {
        "state": state,
        "states": present,
        "score": round(float(score), 2),
        "deviations": percent_deviations(features, baseline),
        "cues": matched,
        "word_indicators": indicators,
        "scores": {k: round(v, 2) for k, v in scores.items()},
        "scenario": scenario,
        "temperature": temp,
        "confidence": round(confidence, 3),
        "baseline_samples": round(samples, 1),
        "baseline_confidence": round(base_conf, 3),
        "margin": round(margin, 3),
        "held_for_confidence": held,
        "probabilities": {k: round(v, 3) for k, v in probs.items()},
        "lead_state": lead_name if lead_name in STATES else state,
    }
    return _with_intensity(decided, features, baseline, transcript, intensity_bias)


def nudge_thresholds_from_label(
    thresholds: dict[str, float],
    *,
    expected: str,
    predicted: str,
    features: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[dict[str, float], list[str]]:
    """
    Temporary runtime calibration: nudge thresholds when a labeled take mismatches.

    Returns updated thresholds and human-readable adjustment notes (patterns, not quotes).
    """
    updated = deepcopy(thresholds)
    notes: list[str] = []
    expected = canonicalize_state(expected)
    predicted = canonicalize_state(predicted)
    if expected == predicted:
        notes.append(f"match for {expected}; no threshold change")
        return updated, notes

    r = _delta(features, baseline, "rate")
    p = _delta(features, baseline, "pitch")
    v = _delta(features, baseline, "volume")
    spike_delta = float(features.get("volume_spike") or 0.0) - float(
        baseline.get("volume_spike") or 0.0
    )
    stab_delta = float(features.get("pitch_stability") or 0.0) - float(
        baseline.get("pitch_stability") or 0.0
    )

    step = 0.03

    def soften(key: str, toward: float) -> None:
        before = updated[key]
        updated[key] = round(toward, 4)
        notes.append(f"{key}: {before:.3f} → {updated[key]:.3f}")

    if expected == "frustrated" and predicted != "frustrated":
        if spike_delta > 0:
            soften("vol_spike", max(0.08, updated["vol_spike"] - step))
        if r > 0:
            soften("rate_clip", max(0.08, updated["rate_clip"] - step))
        if p > 0 or stab_delta > 0:
            soften("pitch_high", max(0.08, updated["pitch_high"] - step))
            soften("pitch_unstable", max(0.05, updated["pitch_unstable"] - step))
        notes.append(f"promoted frustrated-family sensitivity from labeled {expected}")
    elif expected == "rushed" and predicted not in {"rushed", "frustrated"}:
        if r > 0:
            soften("rate_high", max(0.10, updated["rate_high"] - step))
        if v > 0:
            soften("vol_high", max(0.08, updated["vol_high"] - step))
        notes.append(f"promoted rushed-family sensitivity from labeled {expected}")
    elif expected == "happy" and predicted != "happy":
        if p > 0:
            soften("pitch_high", max(0.08, updated["pitch_high"] - step))
        if v > 0:
            soften("vol_high", max(0.08, updated["vol_high"] - step))
        if r > 0:
            soften("rate_high", max(0.10, updated["rate_high"] - step))
        notes.append(f"promoted happy-family sensitivity from labeled {expected}")
    elif expected == "sad" and predicted == "happy":
        for key in ("pitch_high", "vol_high", "rate_high"):
            updated[key] = round(updated[key] + step * 0.5, 4)
            notes.append(f"raised {key} after happy false positive on {expected}")
    elif expected == "neutral" and predicted != "neutral":
        for key in ("rate_high", "pitch_high", "vol_high", "vol_spike", "strong_score"):
            updated[key] = round(updated[key] + step * 0.5, 4)
            notes.append(f"raised {key} after false positive on {expected}")
    elif expected == "thinking" and predicted != "thinking":
        if r < 0:
            soften("rate_low", min(-0.08, updated["rate_low"] + step))
        notes.append(f"promoted thinking-family sensitivity from labeled {expected}")
    elif expected == "suppressed" and predicted != "suppressed":
        notes.append(
            "logged suppressed mismatch; held pitch and volume are scored "
            "against this person's baseline"
        )
    else:
        notes.append(
            f"mismatch expected={expected} predicted={predicted}; logged for calibration"
        )

    return updated, notes
