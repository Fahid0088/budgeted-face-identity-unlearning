"""Single source for authored visual colors. No external color cycles."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from cycler import cycler
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

from .paths import CORE

THEME_PATH = CORE / "configs" / "theme.json"
THEME = json.loads(THEME_PATH.read_text(encoding="utf-8"))
PALETTE = tuple(THEME["palette"])
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
LINESTYLES = ("-", "--", "-.", ":", "-", "--", "-.", ":")


def apply_theme():
    bg, fg = THEME["background"], THEME["foreground"]
    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": bg,
            "savefig.facecolor": bg,
            "text.color": fg,
            "axes.labelcolor": fg,
            "axes.edgecolor": fg,
            "xtick.color": fg,
            "ytick.color": fg,
            "grid.color": THEME["grid"],
            "grid.alpha": 1.0,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": cycler(color=THEME["series"]),
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "legend.facecolor": bg,
            "legend.edgecolor": fg,
            "legend.framealpha": 1.0,
            "patch.facecolor": THEME["series"][0],
            "patch.edgecolor": fg,
            "hatch.color": fg,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    cmap = ListedColormap(
        [
            PALETTE[6],
            PALETTE[3],
            PALETTE[2],
            PALETTE[5],
            PALETTE[4],
            PALETTE[7],
            PALETTE[8],
            PALETTE[0],
        ],
        name="earth_ember_v1",
    )
    if cmap.name not in matplotlib.colormaps:
        matplotlib.colormaps.register(cmap)
    plt.rcParams["image.cmap"] = cmap.name
    return THEME


def save_figure(fig, path):
    """Save raster plus vector outputs; colors are not changed by output format."""
    path = Path(path).with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight", facecolor=THEME["background"])
    plt.close(fig)
