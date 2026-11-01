"""Actual run curves and evaluation summaries with the project-only palette."""

from matplotlib import pyplot as plt

from .data_protocol import csv_bytes
from .theme import PALETTE, apply_theme, save_figure


def training_figures(run_path, history, best):
    if not history:
        return
    apply_theme()
    rows = [
        {
            "epoch": r["epoch"],
            "train_loss": r["training_loss"],
            "validation_loss": r["validation"]["classification_loss"],
            "validation_rank1": r["validation"]["macro_rank1"],
            "validation_map": r["validation"]["macro_map"],
            **{g["group"] + "_map": g["map"] for g in r["validation"]["per_group"]},
        }
        for r in history
    ]
    (run_path / "tables/learning_curve_figure_data.csv").write_bytes(csv_bytes(rows, list(rows[0])))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(
        [r["epoch"] for r in rows],
        [r["train_loss"] for r in rows],
        color=PALETTE[2],
        marker="o",
        label="Training objective",
    )
    axes[0].plot(
        [r["epoch"] for r in rows],
        [r["validation_loss"] for r in rows],
        color=PALETTE[4],
        linestyle="--",
        marker="s",
        label="Validation, no margin",
    )
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Original model loss")
    axes[0].legend()
    for group, color, marker, style in zip(
        ["high", "medium", "low"],
        [PALETTE[2], PALETTE[5], PALETTE[7]],
        ["o", "s", "^"],
        ["-", "--", ":"],
        strict=True,
    ):
        axes[1].plot(
            [r["epoch"] for r in rows],
            [100 * r[group + "_map"] for r in rows],
            color=color,
            marker=marker,
            linestyle=style,
            label=group,
        )
    axes[1].set(
        xlabel="Epoch",
        ylabel="Validation identity-macro mAP (%)",
        ylim=(0, 100),
        title="Held-out retrieval by count group",
    )
    axes[1].legend()
    save_figure(fig, run_path / "plots/learning_curves")
    (run_path / "tables/best_validation_figure_data.csv").write_bytes(
        csv_bytes(
            best["per_group"], ["group", "identities", "queries", "rank1", "map", "compactness"]
        )
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    selected = [g for g in best["per_group"] if g["group"] != "all"]
    for index, metric in enumerate(["rank1", "map"]):
        bars = ax.bar(
            [i + (index - 0.5) * 0.36 for i in range(len(selected))],
            [100 * g[metric] for g in selected],
            width=0.35,
            label=metric,
            color=PALETTE[2 + index],
            edgecolor=PALETTE[0],
            hatch=".." if index else "//",
        )
        ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(
        xticks=range(len(selected)),
        xticklabels=[g["group"] for g in selected],
        ylabel="Identity-macro retrieval (%)",
        ylim=(0, 110),
        title="Validation-selected checkpoint; no test selection",
    )
    ax.legend()
    save_figure(fig, run_path / "plots/validation_groups")
