"""Tone of voice (prosody) and intent recognition from it.

A Prosody is four things you can hear in a voice: how high it is, how much it
goes up and down, how loud it is, and the shape of the pitch over time. Babies
and Kismet both respond to these "melodies" regardless of the words (Fernald).

Recognition compares the voice to one typical example (prototype) per intent
and turns the distances into confidence scores that add up to 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .intents import INTENTS

CONTOURS = ("rise", "fall", "bell", "flat")

PITCH_MIN, PITCH_MAX = 80.0, 400.0   # Hz
RANGE_MAX = 250.0                    # Hz


@dataclass(frozen=True)
class Prosody:
    pitch: float = 200.0     # average pitch, Hz
    pitch_range: float = 40  # how far the pitch swings, Hz
    loudness: float = 0.4    # 0 whisper .. 1 shout
    contour: str = "flat"    # rise | fall | bell | flat

    def normalized(self) -> tuple[float, float, float]:
        p = (self.pitch - PITCH_MIN) / (PITCH_MAX - PITCH_MIN)
        r = self.pitch_range / RANGE_MAX
        return (_clip01(p), _clip01(r), _clip01(self.loudness))

    def curve(self, n: int = 60) -> tuple[list[float], list[float]]:
        """A pitch curve over one second with this tone's shape."""
        ts = [i / (n - 1) for i in range(n)]
        half = self.pitch_range / 2
        shape = {
            "rise": lambda t: -1 + 2 * t,
            "fall": lambda t: 1 - 2 * t,
            "bell": lambda t: math.sin(math.pi * t) * 2 - 1,
            "flat": lambda t: 0.15 * math.sin(4 * math.pi * t),
        }[self.contour]
        return ts, [self.pitch + half * shape(t) for t in ts]


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


# Typical tone for each intent: (pitch, swing, loudness) normalized, plus contour.
PROTOTYPES: dict[str, tuple[tuple[float, float, float], str]] = {
    "approval": ((0.75, 0.80, 0.60), "bell"),
    "prohibition": ((0.20, 0.25, 0.85), "fall"),
    "attention": ((0.70, 0.55, 0.70), "rise"),
    "comfort": ((0.20, 0.25, 0.20), "fall"),
    "neutral": ((0.40, 0.12, 0.40), "flat"),
}
SPREAD = 0.22          # how forgiving the match is
CONTOUR_MATCH = 1.0    # weight when the pitch shape matches the prototype
CONTOUR_MISS = 0.35    # weight when it does not


def intent_scores(voice: Prosody) -> dict[str, float]:
    """Confidence for every intent, summing to 1."""
    x = voice.normalized()
    raw = {}
    for intent in INTENTS:
        proto, contour = PROTOTYPES[intent.name]
        dist2 = sum((a - b) ** 2 for a, b in zip(x, proto))
        shape = CONTOUR_MATCH if voice.contour == contour else CONTOUR_MISS
        raw[intent.name] = math.exp(-dist2 / (2 * SPREAD ** 2)) * shape
    total = sum(raw.values()) or 1.0
    return {k: v / total for k, v in raw.items()}


# Presets: how a person would typically say each kind of thing.
PRAISE = Prosody(pitch=320, pitch_range=200, loudness=0.6, contour="bell")
SCOLD = Prosody(pitch=140, pitch_range=60, loudness=0.9, contour="fall")
CALL = Prosody(pitch=300, pitch_range=140, loudness=0.7, contour="rise")
SOOTHE = Prosody(pitch=140, pitch_range=60, loudness=0.2, contour="fall")
FLAT = Prosody(pitch=210, pitch_range=30, loudness=0.4, contour="flat")
PRESETS = {"Praise": PRAISE, "Scold": SCOLD, "Call": CALL, "Soothe": SOOTHE, "Flat": FLAT}
