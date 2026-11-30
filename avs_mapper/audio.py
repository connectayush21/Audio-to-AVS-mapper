from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .prosody import PITCH_MAX, PITCH_MIN, Prosody

FRAME_S = 0.04
HOP_S = 0.01
SILENCE_DB = -45.0
LOUD_DB = -10.0
NOISE_MARGIN_DB = 12.0   # speech must be this much louder than the room
MIN_VOICED_S = 0.25


@dataclass(frozen=True)
class Measurement:
    voice: Prosody
    pitch_track: np.ndarray   # Hz per voiced frame
    voiced_seconds: float


class NoSpeech(ValueError):
    pass


def _db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)


def _frame_pitch(frame: np.ndarray, sr: int) -> float | None:
    frame = frame - frame.mean()
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if corr[0] <= 0:
        return None
    lo, hi = int(sr / PITCH_MAX), int(sr / PITCH_MIN)
    hi = min(hi, len(corr) - 1)
    if hi <= lo:
        return None
    lag = lo + int(np.argmax(corr[lo:hi]))
    if corr[lag] / corr[0] < 0.3:   # not periodic enough to be a voice
        return None
    # Parabolic interpolation for sub-sample accuracy.
    if 0 < lag < len(corr) - 1:
        a, b, c = corr[lag - 1], corr[lag], corr[lag + 1]
        denom = a - 2 * b + c
        if denom != 0:
            lag = lag + 0.5 * (a - c) / denom
    return sr / lag


def _contour(track: np.ndarray, swing: float) -> str:
    if swing < 35 or len(track) < 6:
        return "flat"
    n = len(track)
    start, mid, end = (np.median(track[: n // 3]), np.median(track[n // 3: 2 * n // 3]),
                       np.median(track[2 * n // 3:]))
    step = 0.25 * swing
    if mid > start + step and mid > end + step:
        return "bell"
    if end > start + step:
        return "rise"
    if start > end + step:
        return "fall"
    return "flat"


def measure(samples: np.ndarray, sr: int) -> Measurement:
    x = np.asarray(samples, dtype=np.float64).ravel()
    flen, hop = int(FRAME_S * sr), int(HOP_S * sr)
    if len(x) < flen:
        raise NoSpeech("recording too short")
    frames = [x[i: i + flen] for i in range(0, len(x) - flen, hop)]
    levels = np.array([_db(f) for f in frames])
    # Speech must be clearly above this room's background noise.
    noise_floor = float(np.percentile(levels, 20))
    # If even the quietest frames are loud, the person spoke the whole time.
    gate = SILENCE_DB if noise_floor > -35 else max(SILENCE_DB, noise_floor + NOISE_MARGIN_DB)
    pitches, louds = [], []
    for frame, db in zip(frames, levels):
        if db < gate:
            continue
        louds.append(db)
        p = _frame_pitch(frame, sr)
        if p is not None and PITCH_MIN <= p <= PITCH_MAX:
            pitches.append(p)
    if len(pitches) * HOP_S < MIN_VOICED_S:
        raise NoSpeech("no clear voice heard; speak a little louder or closer")
    track = np.array(pitches)
    # Drop octave jumps: keep frames within a factor of 1.6 of the median.
    med = np.median(track)
    track = track[(track > med / 1.6) & (track < med * 1.6)]
    swing = float(np.percentile(track, 90) - np.percentile(track, 10))
    loudness = float(np.clip((np.mean(louds) - SILENCE_DB) / (LOUD_DB - SILENCE_DB), 0, 1))
    voice = Prosody(pitch=float(np.mean(track)), pitch_range=swing, loudness=loudness,
                    contour=_contour(track, swing))
    return Measurement(voice, track, len(louds) * HOP_S)
