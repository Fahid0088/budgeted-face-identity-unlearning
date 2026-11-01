"""Counts and data flow with explicit planned/observed labels; no photographs."""

from collections import Counter

from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .data_protocol import csv_bytes, read_csv
from .theme import PALETTE, apply_theme, save_figure


def data_figures(output, bundle=None):
    apply_theme()
    planned = bundle is None
    status = "PLANNED - INPUTS INCOMPLETE" if planned else "OBSERVED MANIFEST COUNTS"
    if planned:
        counts = [
            {"condition": condition, "split": split, "images": number, "status": status}
            for condition, train in (("imbalanced", 1120), ("balanced", 800))
            for split, number in (("train", train), ("validation", 400), ("test", 400))
        ]
    else:
        counts = [
            {
                "condition": condition,
                "split": split,
                "images": len(
                    read_csv(
                        bundle / (f"train_{condition}.csv" if split == "train" else f"{split}.csv")
                    )
                ),
                "status": status,
            }
            for condition in ("imbalanced", "balanced")
            for split in ("train", "validation", "test")
        ]
    (output / "tables" / "split_count_figure_data.csv").write_bytes(
        csv_bytes(counts, ["condition", "split", "images", "status"])
    )
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for j, condition in enumerate(("imbalanced", "balanced")):
        values = [r["images"] for r in counts if r["condition"] == condition]
        positions = [i + (j - 0.5) * 0.36 for i in range(3)]
        bars = ax.bar(
            positions,
            values,
            width=0.35,
            label=condition,
            color=PALETTE[2 + j],
            edgecolor=PALETTE[0],
            hatch="//" if j else "..",
        )
        ax.bar_label(bars, padding=3)
    ax.set_xticks(range(3), ["Training", "Validation", "Test"])
    ax.set_ylabel("Images")
    ax.set_ylim(0, 1320)
    ax.set_title(status + "\nIdentical held-outs across training conditions")
    ax.legend(loc="upper right")
    save_figure(fig, output / "plots" / "split_counts")
    nodes = [
        ("Licensed aligned JPEG + identity labels", 0.02, 0.73),
        ("Cached content + pixel + perceptual hashes", 0.02, 0.40),
        ("Deterministic duplicate-component exclusions", 0.02, 0.07),
        ("100 identities x 24 candidates", 0.54, 0.73),
        ("16 training candidates / 4 val / 4 test each", 0.54, 0.40),
        ("Fixed groups, K1/K5 requests, full LOO galleries", 0.54, 0.07),
    ]
    fig, ax = plt.subplots(figsize=(12.4, 5.4))
    ax.set(
        xlim=(0, 1), ylim=(0, 1), title=status + "\nLocal preparation; no face pixels in reports"
    )
    ax.axis("off")
    for index, (label, x, y) in enumerate(nodes):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                0.43,
                0.18,
                boxstyle="round,pad=0.012",
                facecolor=PALETTE[3 if index % 2 else 5],
                edgecolor=PALETTE[0],
            )
        )
        ax.text(x + 0.215, y + 0.09, label, ha="center", va="center", fontsize=10)
    for start, end in [
        ((0.235, 0.73), (0.235, 0.59)),
        ((0.235, 0.40), (0.235, 0.26)),
        ((0.46, 0.16), (0.52, 0.82)),
        ((0.755, 0.73), (0.755, 0.59)),
        ((0.755, 0.40), (0.755, 0.26)),
    ]:
        ax.add_patch(
            FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, color=PALETTE[0])
        )
    save_figure(fig, output / "plots" / "data_flow")
    (output / "tables" / "data_flow_figure_data.csv").write_bytes(
        csv_bytes(
            [
                {"node": i, "label": n[0], "x": n[1], "y": n[2], "status": status}
                for i, n in enumerate(nodes)
            ],
            ["node", "label", "x", "y", "status"],
        )
    )
    if not planned:
        counts_by_group = Counter(r["group"] for r in read_csv(bundle / "groups.csv"))
        (output / "tables" / "identity_group_counts.csv").write_bytes(
            csv_bytes(
                [{"group": g, "identities": n} for g, n in sorted(counts_by_group.items())],
                ["group", "identities"],
            )
        )
