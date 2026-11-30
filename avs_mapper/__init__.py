"""Speech-to-[A,V,S] Mapper: recognized affective intent -> somatic tag (Breazeal, Ch. 7-8)."""

from .intents import INTENTS, Intent
from .mapper import Result, map_speech
from .prosody import PRESETS, Prosody, intent_scores
from .words import words_intent

__all__ = ["INTENTS", "Intent", "PRESETS", "Prosody", "Result", "intent_scores",
           "map_speech", "words_intent"]
