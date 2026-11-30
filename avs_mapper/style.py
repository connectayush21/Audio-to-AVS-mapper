"""Shared colors and matplotlib style."""

import matplotlib.pyplot as plt
from matplotlib import font_manager

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Fixed slot order; neutral is the gray "nothing" state.
INTENT_COLORS = {
    "approval": "#2a78d6",
    "prohibition": "#eb6834",
    "attention": "#1baf7a",
    "comfort": "#eda100",
    "neutral": MUTED,
}
FILL_TEXT = {"approval": "#ffffff", "prohibition": "#ffffff", "attention": "#ffffff",
             "comfort": INK, "neutral": INK}

_HAS_SEGOE = any(f.name == "Segoe UI" for f in font_manager.fontManager.ttflist)
FONT = "Segoe UI" if _HAS_SEGOE else "DejaVu Sans"
SEMIBOLD = "semibold" if _HAS_SEGOE else "bold"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": FONT, "font.size": 10,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": SEMIBOLD, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2, "legend.frameon": False,
    })
