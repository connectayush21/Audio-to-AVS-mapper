"""Speech-to-text with Whisper, running offline on this computer.

The small English model (about 75 MB) is downloaded once on first use and cached;
after that no audio leaves the machine. Falls back gracefully if faster-whisper
is not installed.
"""

from __future__ import annotations

import numpy as np

MODEL_NAME = "tiny.en"
_model = None


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def _load():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    return _model


def _to_16k(samples: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32).ravel()
    if sr == 16000:
        return x
    n = int(len(x) * 16000 / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def transcribe(samples: np.ndarray, sr: int) -> str:
    """The words spoken, or '' if nothing was understood."""
    segments, _info = _load().transcribe(_to_16k(samples, sr), language="en", beam_size=1,
                                         vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()
