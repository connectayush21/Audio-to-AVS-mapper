"""The five affective intents and their [Arousal, Valence, Stance] tags.

Kismet (Breazeal, Ch. 7) recognizes *how* something is said, not the words:
praise, prohibition, an attention bid, comfort, or neutral speech. Each
recognized intent is tagged with a somatic marker [A, V, S] (Ch. 8) that tells
the emotion system how to react.

    Arousal  -1 calm / sleepy      ...  +1 excited / alert
    Valence  -1 unpleasant          ...  +1 pleasant
    Stance   -1 withdraw / closed   ...  +1 approach / open
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Intent:
    name: str
    label: str
    arousal: float
    valence: float
    stance: float
    expression: str   # the emotion this usually elicits
    reaction: str     # what the robot's face and body do
    sounds_like: str  # how a caregiver typically says it

    @property
    def avs(self) -> tuple[float, float, float]:
        return (self.arousal, self.valence, self.stance)


APPROVAL = Intent("approval", "approval (praise)", 0.5, 0.8, 0.6, "happy",
                  "smiles, ears perk up, leans in", "high, wide, rise-and-fall pitch")
PROHIBITION = Intent("prohibition", "prohibition (scolding)", -0.3, -0.8, -0.6, "sad",
                     "looks down, ears droop, pulls back", "low, loud, short, falling pitch")
ATTENTION = Intent("attention", "attention bid", 0.8, 0.0, 0.4, "interest",
                   "eyes widen, brows lift, looks at speaker", "high, rising pitch")
COMFORT = Intent("comfort", "comfort (soothing)", -0.6, 0.5, 0.3, "calm",
                 "relaxes, eyes half-close, soft smile", "low, soft, slowly falling pitch")
NEUTRAL = Intent("neutral", "neutral", 0.0, 0.0, 0.0, "no change",
                 "keeps doing what it was doing", "flat, ordinary pitch")

INTENTS: tuple[Intent, ...] = (APPROVAL, PROHIBITION, ATTENTION, COMFORT, NEUTRAL)
BY_NAME = {i.name: i for i in INTENTS}
