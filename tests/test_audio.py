import numpy as np
import pytest

from avs_mapper import map_speech
from avs_mapper.audio import NoSpeech, measure

SR = 16000


def synth(freq_hz: np.ndarray, amp: float, pad_s: float = 0.5, noise_db: float = -60) -> np.ndarray:
    """A voice-like tone (fundamental + 2 harmonics) following freq_hz, with quiet padding."""
    phase = 2 * np.pi * np.cumsum(freq_hz) / SR
    voice = amp * (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)) / 1.75
    pad = np.zeros(int(pad_s * SR))
    x = np.concatenate([pad, voice, pad])
    rng = np.random.default_rng(0)
    return x + rng.normal(0, 10 ** (noise_db / 20), len(x))


U = np.linspace(0, 1, int(1.2 * SR))
CASES = {
    "approval": (320 + 200 * np.sin(np.pi * U) - 100, 0.12),
    "prohibition": (170 - 60 * U, 0.5),
    "attention": (230 + 140 * U, 0.25),
    "comfort": (170 - 60 * U, 0.012),
    "neutral": (210 + 5 * np.sin(8 * np.pi * U), 0.06),
}


@pytest.mark.parametrize("expected", CASES)
def test_synthetic_voices_map_to_the_right_intent(expected):
    freq, amp = CASES[expected]
    m = measure(synth(freq, amp), SR)
    assert map_speech(m.voice).intent.name == expected


def test_pitch_is_measured_accurately():
    m = measure(synth(np.full(len(U), 200.0), 0.2), SR)
    assert m.voice.pitch == pytest.approx(200, rel=0.03)
    assert m.voice.contour == "flat"


def test_contour_shapes():
    assert measure(synth(150 + 150 * U, 0.2), SR).voice.contour == "rise"
    assert measure(synth(300 - 150 * U, 0.2), SR).voice.contour == "fall"


def test_continuous_speech_without_pauses_is_still_heard():
    m = measure(synth(170 - 60 * U, 0.5, pad_s=0.0), SR)
    assert map_speech(m.voice).intent.name == "prohibition"


def test_silence_and_room_noise_are_rejected():
    with pytest.raises(NoSpeech):
        measure(np.zeros(2 * SR), SR)
    rng = np.random.default_rng(1)
    with pytest.raises(NoSpeech):
        measure(rng.normal(0, 10 ** (-48 / 20), 2 * SR), SR)
