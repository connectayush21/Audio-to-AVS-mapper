"""Print the intent -> [A, V, S] table, run the labeled test utterances, save figures.

    .venv\\Scripts\\python run_table.py

Writes figures/results.md, figures/avs_space.png and figures/voices.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avs_mapper import INTENTS, PRESETS, Prosody, map_speech  # noqa: E402
from avs_mapper.style import AXIS, INK, INK_2, INTENT_COLORS, MUTED, SEMIBOLD, apply_style  # noqa: E402

FIGURES = Path(__file__).parent / "figures"

# Labeled utterances: (what is said, tone, expected intent).
UTTERANCES = [
    ("Good robot!", PRESETS["Praise"], "approval"),
    ("Well done, Kismet!", Prosody(300, 180, 0.7, "bell"), "approval"),
    ("No! Stop that!", PRESETS["Scold"], "prohibition"),
    ("Don't touch it.", Prosody(120, 50, 0.8, "fall"), "prohibition"),
    ("Hey, look over here!", PRESETS["Call"], "attention"),
    ("Kismet?", Prosody(280, 120, 0.6, "rise"), "attention"),
    ("Shh, it's okay.", PRESETS["Soothe"], "comfort"),
    ("There there.", Prosody(150, 50, 0.15, "fall"), "comfort"),
    ("The table is brown.", PRESETS["Flat"], "neutral"),
    ("Good robot!", PRESETS["Scold"], "prohibition"),   # praise words, scolding tone
    ("No!", PRESETS["Praise"], "approval"),             # scolding word, praising tone
]


def table_lines() -> list[str]:
    lines = ["## 1. Intent -> [A, V, S] table", "",
             "| Intent | Arousal | Valence | Stance | Robot feels | Robot does | Sounds like |",
             "|---|---|---|---|---|---|---|"]
    for i in INTENTS:
        lines.append(f"| {i.label} | {i.arousal:+.1f} | {i.valence:+.1f} | {i.stance:+.1f} | "
                     f"{i.expression} | {i.reaction} | {i.sounds_like} |")
    return lines


def utterance_lines() -> tuple[list[str], int]:
    lines = ["## 2. Labeled test utterances", "",
             "| Words | Tone | Expected | Recognized | Confidence | [A, V, S] tag | ok |",
             "|---|---|---|---|---|---|---|"]
    ok = 0
    for words, tone, expected in UTTERANCES:
        r = map_speech(tone, words)
        good = r.intent.name == expected
        ok += good
        tone_name = next((k for k, v in PRESETS.items() if v == tone), f"{tone.contour}, {tone.pitch:.0f} Hz")
        a, v, s = r.avs
        lines.append(f"| {words} | {tone_name} | {expected} | {r.intent.name} | {r.confidence:.0%} | "
                     f"[{a:+.2f}, {v:+.2f}, {s:+.2f}] | {'yes' if good else '**NO**'} |")
    lines += ["", f"{ok} of {len(UTTERANCES)} correct."]
    return lines, ok


def avs_space_figure():
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (xi, yi, xl, yl) in zip((ax1, ax2), ((1, 0, "Valence", "Arousal"),
                                                  (1, 2, "Valence", "Stance"))):
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        for i in INTENTS:
            p = i.avs
            ax.scatter(p[xi], p[yi], s=140, color=INTENT_COLORS[i.name], edgecolor="#fcfcfb",
                       linewidth=2, zorder=3)
            ax.annotate(i.name, (p[xi], p[yi]), xytext=(9, 7), textcoords="offset points",
                        fontsize=10, color=INK, fontweight=SEMIBOLD)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel(f"{xl}  (unpleasant ← → pleasant)")
        ax.set_ylabel(f"{yl}  ({'calm ← → excited' if yl == 'Arousal' else 'withdraw ← → approach'})")
        ax.set_title(f"{yl} vs {xl}")
        ax.set_aspect("equal")
    fig.suptitle("Where each intent lands in affect space", x=0.06, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def voices_figure():
    apply_style()
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.8), sharey=True)
    for ax, (name, v) in zip(axes, PRESETS.items()):
        r = map_speech(v)
        ts, ps = v.curve()
        ax.plot(ts, ps, color=INTENT_COLORS[r.intent.name], lw=2.2)
        ax.set_title(f"{name} → {r.intent.name}")
        ax.set_xticks([])
        ax.set_ylim(60, 420)
        ax.text(0.5, 75, f"loudness {v.loudness:.1f}", ha="center", fontsize=9, color=INK_2)
    axes[0].set_ylabel("pitch (Hz)")
    fig.suptitle("How each tone sounds (pitch over one second)", x=0.04, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    table = table_lines()
    utt, ok = utterance_lines()
    text = "\n".join(["# Speech-to-[A,V,S] results", ""] + table + [""] + utt) + "\n"
    print(text)
    (FIGURES / "results.md").write_text(text, encoding="utf-8")
    avs_space_figure().savefig(FIGURES / "avs_space.png", dpi=160)
    voices_figure().savefig(FIGURES / "voices.png", dpi=160)
    print(f"saved figures/results.md, avs_space.png, voices.png  ({ok}/{len(UTTERANCES)} correct)")


if __name__ == "__main__":
    main()
