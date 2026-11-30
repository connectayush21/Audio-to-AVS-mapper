"""Speech -> intent -> [A, V, S] tag.

The tag is the intent's table value scaled by how confident the recognition
is, so an unclear voice produces a weak reaction instead of a wrong strong one.
"""

from __future__ import annotations

from dataclasses import dataclass

from .intents import BY_NAME, Intent
from .prosody import Prosody, intent_scores
from .words import words_intent


@dataclass(frozen=True)
class Result:
    intent: Intent
    confidence: float
    scores: dict[str, float]
    avs: tuple[float, float, float]
    words_say: str

    @property
    def words_disagree(self) -> bool:
        return self.words_say not in ("neutral", self.intent.name)


def map_speech(voice: Prosody, text: str = "") -> Result:
    scores = intent_scores(voice)
    name = max(scores, key=scores.__getitem__)
    intent = BY_NAME[name]
    conf = scores[name]
    avs = tuple(round(conf * v, 3) for v in intent.avs)
    return Result(intent, conf, scores, avs, words_intent(text))
