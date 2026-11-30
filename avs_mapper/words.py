"""What the words alone would suggest.

Kismet ignores the words and listens to the tone. We still guess an intent from
the words so the demo can show the two disagreeing ("Good robot!" said angrily).
"""

from __future__ import annotations

import re

CUES = {
    "approval": ["good", "great", "well done", "nice", "yay", "clever", "smart", "awesome", "bravo"],
    "prohibition": ["no", "stop", "don't", "dont", "bad", "never", "quit"],
    "attention": ["hey", "look", "here", "kismet", "watch", "over here", "hello"],
    "comfort": ["okay", "ok", "it's alright", "alright", "shh", "there there", "don't worry", "calm"],
}


def words_intent(text: str) -> str:
    """The intent the words suggest, or 'neutral' if none."""
    t = " " + re.sub(r"[^a-z' ]", " ", text.lower()) + " "
    best, hits = "neutral", 0
    for intent, cues in CUES.items():
        n = sum(1 for cue in cues if f" {cue} " in t)
        if n > hits:
            best, hits = intent, n
    return best
