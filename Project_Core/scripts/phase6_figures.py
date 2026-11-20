"""Phase 6 figures from saved logs and tables (theme palette only; markers and hatching carry identity too).

    python Project_Core/scripts/phase6_figures.py                       # compute and selection figures
    python Project_Core/scripts/phase6_figures.py --release <dir>       # adds the claim figure from claims.json

Compute figure: wall time per grid run from Logs/phase06/attempts.csv. The run that spans the 2026-11-17 laptop
sleep (deviation 17) is drawn as an excluded marker at the axis cap, not as data.
Selection figure: validation selection outcomes per arm and stratum, from the seal.
Claim figure: mean paired difference and one-sided 95% bound per claim and scope, from claims.json.
"""

import argparse
import csv
import json
import shutil
from collections import Counter

import numpy as np
from matplotlib import pyplot as plt

from face_unlearning.artifacts import Run
from face_unlearning.paths import ROOT
from face_unlearning.theme import PALETTE, apply_theme, save_figure

INK, DARK, TAN, SAND, BROWN, CLAY, CREAM, EMBER, RED = PALETTE
ARMS = (("no_repair", "No repair", INK, "o", ""), ("real_B25", "Real B25", EMBER, "s", "//"),
        ("proxy_P25", "Proxy P25", RED, "^", "\\\\"), ("uniform_B3R", "Uniform B3R", BROWN, "D", ".."),
        ("lu_weighted_B3R", "LU-weighted B3R", TAN, "v", "xx"),
        ("uniform_B3R_no_pilot", "Uniform B3R, no pilot", DARK, "P", "--"),
        ("damage_count_B3R", "Damage-count B3R", CLAY, "X", "++"), ("count_only_B3R", "Count-only B3R", SAND, "<", "oo"),
        ("shuffled_damage_B3R", "Shuffled damage B3R", BROWN, ">", "**"))
SLEEP_RUN = ("P6_rot2_medium_03", "real_B25", "1.0")
CAP = 900


def compute(run):
    rows = [r for r in csv.DictReader((ROOT / "Logs/phase06/attempts.csv").open(encoding="utf-8"))
            if r["status"] == "completed" and not r["plan_id"].endswith("_ckpt")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for arm, label, color, marker, _ in ARMS:
        idx = [i for i, r in enumerate(rows) if r["arm"] == arm and (r["cell"], r["arm"], r["gamma"]) != SLEEP_RUN]
        ax.scatter(idx, [float(rows[i]["wall_seconds"]) for i in idx], s=14, color=color, marker=marker,
                   label=label, linewidths=0.4, edgecolors=INK if color != INK else CREAM)
    sleep = [i for i, r in enumerate(rows) if (r["cell"], r["arm"], r["gamma"]) == SLEEP_RUN]
    ax.scatter(sleep, [CAP] * len(sleep), s=60, marker="x", color=RED, label="Excluded: laptop sleep (8169 s)")
    ax.set_ylim(0, CAP * 1.05)
    ax.set_xlabel("Grid run, in completion order")
    ax.set_ylabel("Wall time per run (s)")
    ax.set_title("Phase 6 grid: wall time per run on the RTX 4050 laptop")
    ax.legend(ncol=2, fontsize=7, frameon=False, loc="upper left")
    save_figure(fig, run.path / "plots/phase6_compute")
    with (run.path / "tables/phase6_compute.csv").open("x", newline="", encoding="utf-8") as s:
        w = csv.writer(s)
        w.writerow(["order", "cell", "arm", "gamma", "wall_seconds", "excluded"])
        for i, r in enumerate(rows):
            w.writerow([i, r["cell"], r["arm"], r["gamma"], r["wall_seconds"],
                        (r["cell"], r["arm"], r["gamma"]) == SLEEP_RUN])


def selection(run):
    seal = json.loads((ROOT / "Project_Guides/phase06_selection_seal.json").read_text(encoding="utf-8"))
    design = json.loads((ROOT / "Project_Guides/phase06_design.json").read_text(encoding="utf-8"))
    stratum = {c["cell"]: c["stratum"] for c in design["cells"]}
    counts = Counter((s["arm"], stratum[s["cell"]], s["status"]) for s in seal["selections"])
    arms = [a for a in ARMS if a[0] != "no_repair" and any(k[0] == a[0] for k in counts)]
    strata = ("high", "medium", "low")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
    for ax, g in zip(axes, strata, strict=True):
        x = np.arange(len(arms))
        sel = [counts[(a[0], g, "selected")] for a in arms]
        none = [sum(v for k, v in counts.items() if k[0] == a[0] and k[1] == g and k[2] != "selected") for a in arms]
        for i, a in enumerate(arms):
            ax.bar(x[i], sel[i], color=a[2], hatch=a[4], edgecolor=INK, linewidth=0.5)
            ax.bar(x[i], none[i], bottom=sel[i], color=CREAM, hatch="///", edgecolor=RED, linewidth=0.5)
        ax.set_xticks(x, [a[1] for a in arms], rotation=60, ha="right", fontsize=7)
        ax.set_title(f"{g.capitalize()} stratum")
    axes[0].set_ylabel("Cells (validation selection)")
    top = max(sum(v for k, v in counts.items() if k[0] == a[0] and k[1] == g) for a in arms for g in strata)
    axes[0].set_ylim(0, top + 2)
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(facecolor=CREAM, hatch="///", edgecolor=RED, label="No feasible gamma")],
                    frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Phase 6 validation selection: selected vs no feasible gamma")
    save_figure(fig, run.path / "plots/phase6_selection")
    with (run.path / "tables/phase6_selection.csv").open("x", newline="", encoding="utf-8") as s:
        w = csv.writer(s)
        w.writerow(["arm", "stratum", "status", "cells"])
        for (a, g, st), v in sorted(counts.items()):
            w.writerow([a, g, st, v])


def claim_figure(run, release):
    body = json.loads((ROOT / release / "claims.json").read_text(encoding="utf-8"))["claims"]
    names = list(body["pooled"])
    scopes = (("pooled", "Pooled", INK, "o"), ("high", "High", EMBER, "s"), ("medium", "Medium", BROWN, "D"),
              ("low", "Low", RED, "^"))
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(names) + 1.6))
    for j, (scope, label, color, marker) in enumerate(scopes):
        for i, name in enumerate(names):
            c = body[scope][name]
            if c["mean"] is None:
                continue
            side = "lower" if "lower_bound" in c else "upper"
            b = c[f"{side}_bound"]
            y = i + (j - 1.5) * 0.18
            ax.plot([c["mean"], b], [y, y], color=color, linewidth=1.4, linestyle="-" if c["pass"] else ":")
            ax.scatter([c["mean"]], [y], color=color, marker=marker, s=22, zorder=3,
                       label=label if i == 0 else None, edgecolors=INK if color != INK else CREAM, linewidths=0.4)
            ax.scatter([b], [y], color=color, marker="|", s=60, zorder=3)
            ax.scatter([c["threshold"]], [y], color=SAND, marker="d", s=14, zorder=2)
    ax.axvline(0, color=TAN, linewidth=0.8)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Mean paired difference (marker) to one-sided 95% bound (bar end); diamond = threshold")
    ax.set_title("Phase 6 test claims C1-C4 (solid = pass, dotted = fail)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save_figure(fig, run.path / "plots/phase6_claims")
    shutil.copy(ROOT / release / "claims.json", run.path / "tables/claims.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", default="")
    args = parser.parse_args()
    apply_theme()
    with Run("phase6_figures", {"classification": "phase6_figures", "release": args.release},
             "contribution_analysis") as run:
        compute(run)
        selection(run)
        if args.release:
            claim_figure(run, args.release)
        print("FIGURES", run.path)


if __name__ == "__main__":
    main()
