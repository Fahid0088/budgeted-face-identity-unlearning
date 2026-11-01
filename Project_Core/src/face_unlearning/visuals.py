"""Generate the palette reference and phase diagram using the locked theme."""

from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from .paths import ROOT
from .theme import PALETTE, THEME, apply_theme, save_figure


def main():
    apply_theme()
    target = ROOT / "Project_Guides" / "visuals"
    fig, ax = plt.subplots(figsize=(10, 2.2))
    for index, color in enumerate(PALETTE):
        ax.add_patch(
            Rectangle((index, 0.5), 0.9, 0.9, facecolor=color, edgecolor=THEME["foreground"])
        )
        ax.text(index + 0.45, 0.2, color, ha="center", fontsize=9)
    ax.set(xlim=(-0.1, 9), ylim=(0, 1.7), title="Locked project palette - earth_ember_v1")
    ax.axis("off")
    save_figure(fig, target / "palette")
    fig, ax = plt.subplots(figsize=(10, 6))
    stages = [
        "0  Audit sources and setup",
        "1  Data and retrieval protocol",
        "2  Train and validate original model",
        "3  Reproduce base-method behavior",
        "4  Lock budgeted baselines",
        "5  Validate damage-guided allocation",
        "6  Paired experiments and ablations",
        "7  Analysis and figures",
        "8  Manuscript and artifact audit",
    ]
    for index, label in enumerate(stages):
        y = 9 - index
        face = PALETTE[7] if index == 5 else PALETTE[3]
        ax.add_patch(Rectangle((0.5, y), 8, 0.65, facecolor=face, edgecolor=THEME["foreground"]))
        ax.text(4.5, y + 0.325, label, ha="center", va="center", color=THEME["foreground"])
        if index < len(stages) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (4.5, y),
                    (4.5, y - 0.35),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    color=THEME["foreground"],
                )
            )
    ax.set(xlim=(0, 9), ylim=(0.7, 10), title="Research phases - pass each gate before advancing")
    ax.axis("off")
    save_figure(fig, target / "phase_roadmap")
    print("Visual references:", target)


if __name__ == "__main__":
    main()
