"""Live demo: speak into the mic (or set a tone by hand) and watch the robot react.

    .venv\\Scripts\\python live_demo.py

Click "Record" and say something. The app writes down your words (speech-to-text,
offline) and measures your tone of voice from the audio. Try "Good robot!" said
warmly, then said angrily: the robot follows the tone, not the words.
"""

from __future__ import annotations

import math

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox

from avs_mapper import INTENTS, PRESETS, Prosody, map_speech
from avs_mapper.prosody import CONTOURS, PITCH_MAX, PITCH_MIN, RANGE_MAX
from avs_mapper.style import (
    AXIS, FILL_TEXT, GRID, INK, INK_2, INTENT_COLORS, MUTED, SEMIBOLD, apply_style,
)

NAMES = [i.name for i in INTENTS]
RECORD_SECONDS = 3.0
SAMPLE_RATE = 16000
SHORT = {"approval": "approval", "prohibition": "prohibition", "attention": "attention",
         "comfort": "comfort", "neutral": "neutral"}


class Demo:
    def __init__(self) -> None:
        apply_style()
        self.fig = plt.figure(figsize=(13, 7.6))
        self.fig.text(0.035, 0.95, "Speech-to-[A,V,S] Mapper (live)", fontsize=15,
                      fontweight="bold", color=INK)
        self._widgets: list = []
        self._controls()
        self._views()
        self._apply(PRESETS["Praise"])
        self.update()

    # ----- left: the voice ----------------------------------------------------------

    def _slider(self, y, label, lo, hi, val, fmt):
        s = Slider(self.fig.add_axes((0.12, y, 0.18, 0.03)), label, lo, hi, valinit=val,
                   valfmt=fmt, color=INK_2, track_color=GRID, initcolor="none")
        s.label.set_color(INK_2)
        s.on_changed(lambda _v: (self._clear_track(), self.update()))
        return s

    def _controls(self) -> None:
        f = self.fig
        f.text(0.035, 0.87, "What the person says", fontsize=11.5, fontweight=SEMIBOLD, color=INK)
        self.words = TextBox(f.add_axes((0.12, 0.81, 0.21, 0.04)), "words ",
                             initial="Good robot!", color="#ffffff", hovercolor="#ffffff")
        self.words.on_submit(lambda _t: self.update())
        self.words.on_text_change(lambda _t: self.update())

        f.text(0.035, 0.74, "How they say it (tone)", fontsize=11.5, fontweight=SEMIBOLD, color=INK)
        self.pitch = self._slider(0.68, "pitch", PITCH_MIN, PITCH_MAX, 200, "%.0f Hz")
        self.swing = self._slider(0.63, "pitch swing", 0, RANGE_MAX, 40, "%.0f Hz")
        self.loud = self._slider(0.58, "loudness", 0, 1, 0.4, "%.2f")

        ax = f.add_axes((0.12, 0.40, 0.12, 0.15), facecolor="none")
        ax.set_title("pitch shape", fontsize=10, color=INK_2, fontweight="normal")
        self.shape = RadioButtons(ax, CONTOURS, active=3, activecolor=INK_2)
        self.shape.on_clicked(lambda _c: self.update())
        self._widgets.append(self.shape)

        f.text(0.035, 0.33, "Tone presets", fontsize=11.5, fontweight=SEMIBOLD, color=INK)
        for i, (name, voice) in enumerate(PRESETS.items()):
            x = 0.035 + (i % 3) * 0.1
            y = 0.26 - (i // 3) * 0.06
            b = Button(f.add_axes((x, y, 0.09, 0.045)), name, color="#f0efec", hovercolor=GRID)
            b.on_clicked(lambda _e, v=voice: (self._clear_track(), self._apply(v), self.update()))
            self._widgets.append(b)

        self.rec_btn = Button(f.add_axes((0.035, 0.105, 0.29, 0.055)),
                              f"Record {RECORD_SECONDS:g} s from the mic", color="#18222f",
                              hovercolor="#2c3a4d")
        self.rec_btn.label.set_color("#ffffff")
        self.rec_btn.label.set_fontweight(SEMIBOLD)
        self.rec_btn.on_clicked(lambda _e: self.record())
        self._widgets.append(self.rec_btn)
        self.status = f.text(0.035, 0.085, "Click Record and say \"Good robot!\" warmly, then angrily.",
                             fontsize=9.5, color=INK_2, va="top", linespacing=1.4, wrap=True)
        self._track = None

    def _apply(self, v: Prosody) -> None:
        for s, val in ((self.pitch, v.pitch), (self.swing, v.pitch_range), (self.loud, v.loudness)):
            s.eventson = False
            s.set_val(val)
            s.eventson = True
        self.shape.eventson = False
        self.shape.set_active(CONTOURS.index(v.contour))
        self.shape.eventson = True

    # ----- microphone ---------------------------------------------------------------

    def _clear_track(self) -> None:
        self._track = None

    def _say(self, msg: str) -> None:
        self.status.set_text(msg)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def record(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            self._say("Microphone needs: pip install sounddevice numpy")
            return
        from avs_mapper import stt
        from avs_mapper.audio import NoSpeech, measure

        self._say(f"Listening... speak now ({RECORD_SECONDS:g} s)")
        try:
            audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                           channels=1, dtype="float32")
            sd.wait()
        except Exception as err:  # no mic, permission denied, device busy
            self._say(f"Could not record: {err}")
            return
        audio = audio[:, 0]

        try:
            m = measure(audio, SAMPLE_RATE)
        except NoSpeech as err:
            self._say(f"Heard nothing clear: {err}.")
            return
        self._track = m.pitch_track
        self._apply(m.voice)
        v = m.voice
        tone = f"pitch {v.pitch:.0f} Hz, swing {v.pitch_range:.0f} Hz, loudness {v.loudness:.2f}, {v.contour}"

        words = ""
        if stt.available():
            self._say(f"Tone: {tone}\nWriting down your words...")
            try:
                words = stt.transcribe(audio, SAMPLE_RATE)
            except Exception as err:
                self._say(f"Tone: {tone}\nSpeech-to-text failed: {err}")
        self.words.eventson = False
        self.words.set_val(words)
        self.words.eventson = True
        self.update()
        heard = f"Heard: \"{words}\"" if words else "Words: (not understood)"
        self.status.set_text(f"{heard}\nTone: {tone}")
        self.fig.canvas.draw_idle()

    # ----- right: what the robot makes of it ----------------------------------------

    def _views(self) -> None:
        f = self.fig
        ax = f.add_axes((0.40, 0.80, 0.56, 0.12))
        ax.set_axis_off()
        self.badge = ax.text(0.03, 0.78, "", fontsize=16, fontweight="bold", va="center",
                             bbox=dict(boxstyle="round,pad=0.45", ec="none"))
        self.badge_note = ax.text(0.03, 0.32, "", fontsize=10.5, color=INK_2, va="top", linespacing=1.4,
                                  transform=ax.transAxes)

        # Pitch curve: what the voice "looks" like.
        self.ax_curve = ax = f.add_axes((0.43, 0.55, 0.22, 0.2))
        self.curve_line, = ax.plot([], [], color=INK, lw=2)
        self.track_dots, = ax.plot([], [], ".", color=MUTED, ms=4, label="your voice")
        ax.set_xlim(0, 1)
        ax.set_ylim(PITCH_MIN - 20, PITCH_MAX + 20)
        ax.set_xticks([0, 1], ["start", "end"])
        ax.set_ylabel("pitch (Hz)")
        ax.set_title("The voice")

        # Intent confidence.
        ax = f.add_axes((0.76, 0.55, 0.19, 0.2))
        ys = list(range(len(NAMES)))[::-1]
        self.conf_bars = ax.barh(ys, [0] * len(NAMES), height=0.62,
                                 color=[INTENT_COLORS[n] for n in NAMES])
        self.conf_text = [ax.text(0, y, "", va="center", fontsize=9, color=INK) for y in ys]
        ax.set_yticks(ys, [SHORT[n] for n in NAMES])
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.grid(axis="y", visible=False)
        ax.set_title("Recognized intent")

        # The [A, V, S] tag.
        self.ax_avs = ax = f.add_axes((0.47, 0.13, 0.2, 0.28))
        self.avs_bars = ax.barh([2, 1, 0], [0, 0, 0], height=0.55, color=INK_2)
        self.avs_text = [ax.text(0, y, "", va="center", fontsize=10, color=INK) for y in (2, 1, 0)]
        ax.set_yticks([2, 1, 0], ["Arousal", "Valence", "Stance"])
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-0.75, 2.45)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_xticks([-1, 0, 1])
        ax.grid(axis="y", visible=False)
        ax.set_title("The [A, V, S] tag")
        for y, lo, hi in ((2, "calm", "excited"), (1, "unpleasant", "pleasant"),
                          (0, "withdraw", "approach")):
            ax.text(-1.12, y - 0.42, lo, fontsize=8, color=MUTED, va="center")
            ax.text(1.12, y - 0.42, hi, fontsize=8, color=MUTED, va="center", ha="right")

        # The robot's face.
        self.ax_face = ax = f.add_axes((0.74, 0.08, 0.22, 0.38))
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.set_axis_off()
        self.face_title = ax.set_title("")
        self.face_note = ax.text(0, -1.3, "", ha="center", va="top", fontsize=10, color=INK_2)

    # ----- update -------------------------------------------------------------------

    def voice(self) -> Prosody:
        return Prosody(self.pitch.val, self.swing.val, self.loud.val, self.shape.value_selected)

    def update(self) -> None:
        v = self.voice()
        r = map_speech(v, self.words.text)
        name = r.intent.name
        self.badge.set_text(f" {r.intent.label.upper()}  {r.confidence:.0%} ")
        self.badge.set_color(FILL_TEXT[name])
        self.badge.get_bbox_patch().set_facecolor(INTENT_COLORS[name])
        note = f"feels {r.intent.expression}: {r.intent.reaction}"
        if r.words_disagree:
            note += f"\nwords alone would say {r.words_say}, but the robot follows the tone"
        self.badge_note.set_text(note)

        ts, ps = v.curve()
        self.curve_line.set_data(ts, ps)
        if self._track is not None and len(self._track):
            self.track_dots.set_data(np.linspace(0, 1, len(self._track)), self._track)
        else:
            self.track_dots.set_data([], [])
        self.curve_line.set_color(INTENT_COLORS[name])

        for i, n in enumerate(NAMES):
            c = r.scores[n]
            self.conf_bars[i].set_width(c)
            self.conf_bars[i].set_alpha(1.0 if n == name else 0.35)
            self.conf_text[i].set_x(c + 0.03)
            self.conf_text[i].set_text(f"{c:.0%}")

        for i, val in enumerate(r.avs):
            self.avs_bars[i].set_x(min(0, val))
            self.avs_bars[i].set_width(abs(val))
            self.avs_bars[i].set_color(INTENT_COLORS[name])
            self.avs_text[i].set_x(val + (0.05 if val >= 0 else -0.05))
            self.avs_text[i].set_ha("left" if val >= 0 else "right")
            self.avs_text[i].set_text(f"{val:+.2f}")

        self._draw_face(*r.avs, INTENT_COLORS[name])
        self.face_title.set_text(f"Robot feels: {r.intent.expression}")
        self.fig.canvas.draw_idle()

    def _draw_face(self, a: float, val: float, s: float, color: str) -> None:
        ax = self.ax_face
        for artist in list(ax.patches) + list(ax.lines):
            artist.remove()
        dx = 0.18 * s  # leans toward (+) or away from (-) the speaker
        ax.add_patch(Circle((dx, 0), 1.0, fc="#f0efec", ec=color, lw=3))
        eye_r = 0.11 + 0.07 * a
        for ex in (-0.38, 0.38):
            ax.add_patch(Circle((dx + ex, 0.25), max(0.05, eye_r), fc=INK, ec="none"))
            # Brows: raised when aroused, inner ends up when sad.
            by = 0.52 + 0.12 * a
            sad = 0.15 * max(0.0, -val)
            tilt = sad if ex < 0 else -sad
            ax.plot([dx + ex - 0.2, dx + ex + 0.2], [by - tilt, by + tilt], color=INK, lw=3,
                    solid_capstyle="round")
        # Mouth: smile for pleasant, frown for unpleasant.
        width = 0.9
        if abs(val) < 0.1:
            ax.plot([dx - width / 2, dx + width / 2], [-0.45, -0.45], color=INK, lw=3,
                    solid_capstyle="round")
        else:
            h = 0.5 * abs(val)
            if val > 0:
                ax.add_patch(Arc((dx, -0.35), width, h * 2, theta1=180, theta2=360, color=INK, lw=3))
            else:
                ax.add_patch(Arc((dx, -0.6), width, h * 2, theta1=0, theta2=180, color=INK, lw=3))
        # Ears: up when positive/alert, droopy when negative.
        ear = math.radians(25 + 40 * max(-1, min(1, (val + a) / 2)))
        for side in (-1, 1):
            x0, y0 = dx + side * 0.85, 0.5
            ax.plot([x0, x0 + side * 0.45 * math.cos(ear)], [y0, y0 + 0.45 * math.sin(ear)],
                    color=color, lw=6, solid_capstyle="round")
        stance = "leans in" if s > 0.1 else "pulls back" if s < -0.1 else "stays put"
        arousal = "alert" if a > 0.2 else "relaxed" if a < -0.2 else "steady"
        self.face_note.set_text(f"{arousal}  ·  {stance}")


def main() -> None:
    demo = Demo()
    demo.fig._demo = demo  # keep widgets alive
    plt.show()


if __name__ == "__main__":
    main()
