import pytest

from avs_mapper import INTENTS, PRESETS, Prosody, intent_scores, map_speech, words_intent
from avs_mapper.intents import BY_NAME

from run_table import UTTERANCES


@pytest.mark.parametrize("words, tone, expected", UTTERANCES, ids=[u[0] + " / " + u[2] for u in UTTERANCES])
def test_labeled_utterances(words, tone, expected):
    assert map_speech(tone, words).intent.name == expected


@pytest.mark.parametrize("preset, expected", [("Praise", "approval"), ("Scold", "prohibition"),
                                              ("Call", "attention"), ("Soothe", "comfort"),
                                              ("Flat", "neutral")])
def test_presets(preset, expected):
    assert map_speech(PRESETS[preset]).intent.name == expected


def test_tone_beats_words():
    r = map_speech(PRESETS["Scold"], "Good robot!")
    assert r.intent.name == "prohibition"
    assert r.words_say == "approval"
    assert r.words_disagree


def test_scores_sum_to_one():
    for v in PRESETS.values():
        assert sum(intent_scores(v).values()) == pytest.approx(1.0)


def test_tag_is_scaled_by_confidence():
    r = map_speech(PRESETS["Praise"])
    full = BY_NAME["approval"].avs
    assert r.avs == pytest.approx(tuple(r.confidence * x for x in full), abs=1e-3)
    assert all(abs(t) <= abs(f) for t, f in zip(r.avs, full))


def test_table_values_in_range_and_signs():
    for i in INTENTS:
        assert all(-1 <= x <= 1 for x in i.avs)
    assert BY_NAME["approval"].valence > 0 and BY_NAME["prohibition"].valence < 0
    assert BY_NAME["attention"].arousal > BY_NAME["comfort"].arousal
    assert BY_NAME["approval"].stance > 0 > BY_NAME["prohibition"].stance
    assert BY_NAME["neutral"].avs == (0.0, 0.0, 0.0)


def test_loudness_separates_scolding_from_soothing():
    loud = Prosody(140, 60, 0.9, "fall")
    soft = Prosody(140, 60, 0.2, "fall")
    assert map_speech(loud).intent.name == "prohibition"
    assert map_speech(soft).intent.name == "comfort"


@pytest.mark.parametrize("text, expected", [("Good robot!", "approval"), ("No, stop!", "prohibition"),
                                            ("Hey, look here", "attention"), ("Shh, it's okay", "comfort"),
                                            ("The table is brown", "neutral")])
def test_words_guess(text, expected):
    assert words_intent(text) == expected
