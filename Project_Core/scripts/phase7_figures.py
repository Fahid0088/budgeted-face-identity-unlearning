"""Phase 7 publication figures, regenerated only from the tables of one Phase 7 analysis run.

    python Project_Core/scripts/phase7_figures.py --analysis Runs/phase7_analysis/<stamp>_phase7_analysis_<id>

Theme palette only (face_unlearning.theme); method colours, markers and hatching follow phase6_figures.ARMS.
Each figure is saved as PNG (300 dpi), PDF and SVG with a figure-data CSV holding the plotted values, and
figure_index.json records the analysis run and source tables. Lower forgotten mAP is better; higher retained
mAP is better.
"""

import argparse
import csv
import importlib.util
import json
from collections import defaultdict

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from face_unlearning import phase7_stats as st
from face_unlearning.artifacts import Run, file_sha256
from face_unlearning.paths import ROOT
from face_unlearning.theme import PALETTE, apply_theme, save_figure

_spec = importlib.util.spec_from_file_location("f6", ROOT / "Project_Core/scripts/phase6_figures.py")
f6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f6)
INK, DARK, TAN, SAND, BROWN, CLAY, CREAM, EMBER, RED = PALETTE
ARM = {a[0]: {"label": a[1], "color": a[2], "marker": a[3], "hatch": a[4]} for a in f6.ARMS}
ARM["Original"] = {"label": "Original", "color": INK, "marker": "*", "hatch": ""}
ARM["retrain"] = {"label": "Retrain without target", "color": DARK, "marker": "h", "hatch": "||"}
STRATA = ("high", "medium", "low")
SMARK = {"high": (EMBER, "s"), "medium": (BROWN, "D"), "low": (RED, "^")}
INDEX = []


def hc(color):
    """Hatch line colour that stays visible on dark fills."""
    return CREAM if color in (INK, DARK) else INK


def rows(analysis, name):
    with (ROOT / analysis / "tables" / name).open(encoding="utf-8") as s:
        return list(csv.DictReader(s))


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def ci(vals, seed=80808):
    if len(vals) < 2:
        return (np.nan, np.nan)
    m = st.boot_means(vals, seed, 4000)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def out(run, fig, name, data, sources, caption):
    fig.set_layout_engine("constrained")
    save_figure(fig, run.path / f"plots/{name}")
    plt.close(fig)
    path = run.path / f"plots/{name}_data.csv"
    fields = []
    for r in data:
        fields += [k for k in r if k not in fields]
    with path.open("x", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=fields)
        w.writeheader()
        w.writerows(data)
    INDEX.append({"figure": name, "data": f"plots/{name}_data.csv", "sources": sources, "caption": caption})


def zero_loss(run, A):
    z = rows(A, "zero_loss_by_n.csv")
    t = rows(A, "trajectories_selected_validation.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.2, 1, 1, 1]})
    ax = axes[0]
    rng = np.random.default_rng(1)
    data = []
    for n in (4, 8, 16):
        y = [f(r["zero_loss_fraction"]) for r in z if int(r["n_forget_images"]) == n]
        x = np.log2(n) + rng.uniform(-0.15, 0.15, len(y))
        ax.scatter(x, y, s=8, color=EMBER if n == 4 else BROWN, marker="o" if n == 4 else "s", alpha=0.6,
                   linewidths=0)
        data.append({"n": n, "runs": len(y), "mean_zero_loss_fraction": np.mean(y), "min": min(y), "max": max(y)})
    ax.axvline(np.log2(6), color=RED, linestyle="--", linewidth=1)
    ax.text(np.log2(6) + 0.05, 0.5, "attainable only\nfor n <= 6 at m=0.2", fontsize=7, color=RED)
    ax.set_xticks(np.log2([4, 8, 16]), ["4", "8", "16"])
    ax.set_xlabel("Target training images n")
    ax.set_ylabel("Share of post-pilot updates at zero loss")
    ax.set_title("(a) Zero hinge loss by n, all 924 runs", fontsize=9)
    for ax, g in zip(axes[1:], STRATA, strict=True):
        for arm in ("no_repair", "real_B25", "proxy_P25", "uniform_B3R"):
            by = defaultdict(list)
            for r in t:
                if r["arm"] == arm and r["stratum"] == g:
                    by[int(r["step"])].append(f(r["forgotten_map"]))
            steps = sorted(by)
            m = [np.mean(by[s]) for s in steps]
            ax.plot(steps, m, color=ARM[arm]["color"], marker=ARM[arm]["marker"], markersize=4,
                    linestyle="-" if arm != "no_repair" else "--", label=ARM[arm]["label"])
            data += [{"panel": g, "arm": arm, "step": s, "mean_forgotten_map": v, "cells": len(by[s])}
                     for s, v in zip(steps, m, strict=True)]
        ax.set_xscale("log")
        ax.set_xticks([20, 50, 100, 250, 500], ["20", "50", "100", "250", "500"])
        ax.minorticks_off()
        ax.set_title(f"({'bcd'[STRATA.index(g)]}) {g.capitalize()} targets, validation", fontsize=9)
        ax.set_xlabel("Update step (log)")
        ax.set_ylim(0, 1)
    axes[1].set_ylabel("Forgotten mAP, 4 queries (lower = better)")
    axes[3].legend(fontsize=7, frameon=False, loc="upper right")
    out(run, fig, "p7_zero_loss_and_trajectories", data, ["zero_loss_by_n.csv", "trajectories_selected_validation.csv"],
        "(a) Share of post-pilot updates with zero HardDisp loss for every Phase 6 grid run, by target image count; "
        "zero loss is attainable only when m <= 1/(n-1). (b-d) Mean validation forgotten mAP over update steps for "
        "the selected endpoint of each arm, by target stratum. Validation only.")


def saturation(run, A):
    m = rows(A, "master_test.csv")
    arms = ("no_repair", "proxy_P25", "real_B25", "uniform_B3R")
    xlab = ("No repair\nB=0", "Proxy P25\nB=0, P=25", "Real B25\nB=25", "Uniform B3R\nB=297")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    data = []
    for row, (metric, name) in enumerate((("test_raw_retained_map", "Retained mAP, base gallery"),
                                          ("test_ext_raw_retained_map", "Retained mAP, with 2000 distractors"))):
        for ax, g in zip(axes[row], STRATA, strict=True):
            orig = [f(r[metric]) for r in m if r["arm"] == "Original" and r["stratum"] == g]
            ax.axhline(np.mean(orig), color=INK, linestyle=":", linewidth=1, label="Original")
            for i, arm in enumerate(arms):
                v = [f(r[metric]) for r in m if r["arm"] == arm and r["stratum"] == g and f(r[metric]) is not None]
                lo, hi = ci(v)
                ax.errorbar(i, np.mean(v), yerr=[[np.mean(v) - lo], [hi - np.mean(v)]], color=ARM[arm]["color"],
                            marker=ARM[arm]["marker"], markersize=7, capsize=3, linestyle="none",
                            markeredgecolor=INK, label=ARM[arm]["label"] if row == 0 and g == "high" else None)
                data.append({"metric": metric, "stratum": g, "arm": arm, "n_cells": len(v), "mean": np.mean(v),
                             "ci95_low": lo, "ci95_high": hi, "original_mean": np.mean(orig)})
            if row == 0:
                ax.set_title(f"{g.capitalize()} targets (n={'16' if g == 'high' else '8' if g == 'medium' else '4'}; "
                             "8 on balanced split)", fontsize=9)
            ax.set_xticks(range(4), xlab, fontsize=7)
        axes[row][0].set_ylabel(name + "\n(higher = better)", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Retained retrieval by anchor budget, sealed test (mean over available cells, 95% bootstrap CI)",
                 fontsize=10)
    out(run, fig, "p7_budget_saturation", data, ["master_test.csv"],
        "Test retained macro mAP for no repair, 25 proxy anchors, 25 real anchors and uniform B3R (297 images), by "
        "target stratum, on the base gallery and with distractors. Points are means over cells where the arm had a "
        "feasible gamma (missing cells not imputed); bars are 95% bootstrap intervals over cells. Dotted: Original. "
        "No intermediate budgets were run in Phase 6 (budget ladder cut before outcomes).")


def tradeoff(run, A):
    t = rows(A, "trajectories_selected_validation.csv")
    m = rows(A, "master_test.csv")
    arms = ("no_repair", "real_B25", "proxy_P25", "uniform_B3R")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7))
    data = []
    for row, view in enumerate(("raw", "centered")):
        fk = "forgotten_map" if view == "raw" else "centered_forgotten_map"
        rk = "retained_map" if view == "raw" else "centered_retained_map"
        for ax, g in zip(axes[row], STRATA, strict=True):
            for arm in arms:
                by = defaultdict(list)
                for r in t:
                    if r["arm"] == arm and r["stratum"] == g:
                        by[int(r["step"])].append((f(r[fk]), f(r[rk])))
                steps = sorted(by)
                xs = [np.mean([p[0] for p in by[s]]) for s in steps]
                ys = [np.mean([p[1] for p in by[s]]) for s in steps]
                ax.plot(xs, ys, color=ARM[arm]["color"], linestyle="--", linewidth=1, alpha=0.8)
                ax.scatter(xs, ys, color=ARM[arm]["color"], marker=ARM[arm]["marker"], s=10, alpha=0.6)
                data += [{"view": view, "stratum": g, "arm": arm, "source": "validation", "step": s,
                          "forgotten_map": x, "retained_map": y} for s, x, y in zip(steps, xs, ys, strict=True)]
                tk = f"test_{view}_forgotten_map", f"test_{view}_retained_map"
                v = [(f(r[tk[0]]), f(r[tk[1]])) for r in m if r["arm"] == arm and r["stratum"] == g
                     and f(r[tk[0]]) is not None]
                tx, ty = np.mean([p[0] for p in v]), np.mean([p[1] for p in v])
                ax.scatter([tx], [ty], color=ARM[arm]["color"], marker=ARM[arm]["marker"], s=90, edgecolors=INK,
                           linewidths=0.8, zorder=4, label=ARM[arm]["label"] if row == 0 and g == "high" else None)
                data.append({"view": view, "stratum": g, "arm": arm, "source": "test endpoint", "step": 500,
                             "forgotten_map": tx, "retained_map": ty, "n_cells": len(v)})
            o = [(f(r[f"test_{view}_forgotten_map"]), f(r[f"test_{view}_retained_map"])) for r in m
                 if r["arm"] == "Original" and r["stratum"] == g]
            ax.scatter([np.mean([p[0] for p in o])], [np.mean([p[1] for p in o])], marker="*", s=120, color=INK,
                       label="Original (test)" if row == 0 and g == "high" else None)
            ax.set_title(f"{g.capitalize()} targets, {view} view", fontsize=9)
            ax.set_xlabel(f"Forgotten mAP, {view} (lower = better)", fontsize=8)
        axes[row][0].set_ylabel(f"Retained mAP, {view} (higher = better)", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Forgetting-retention: validation trajectories (small markers, steps 20-500) and test endpoints "
                 "(large markers)", fontsize=10)
    out(run, fig, "p7_forgetting_retention", data, ["trajectories_selected_validation.csv", "master_test.csv"],
        "Mean forgetting-retention path on validation for the selected endpoint of each arm (steps 20 to 500) and "
        "the mean sealed-test endpoint, in raw and gallery-centered views, by target stratum. Lower-right is better.")


def covered(run, A):
    c = rows(A, "covered_uncovered_validation.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    data = []
    kinds = [("real_B25", "covered", "Real B25:\nidentity has an anchor"),
             ("real_B25", "uncovered", "Real B25:\nno anchor"),
             ("proxy_P25", "uncovered", "Proxy P25:\nno retained anchor"),
             ("uniform_B3R", "all_retained_covered", "Uniform B3R:\nevery identity covered")]
    rng = np.random.default_rng(2)
    for i, (arm, kind, label) in enumerate(kinds):
        v = [f(r["mean_change_from_no_repair"]) for r in c if r["arm"] == arm and r["kind"] == kind]
        lo, hi = ci(v)
        ax.bar(i, np.mean(v), color=ARM[arm]["color"], hatch=ARM[arm]["hatch"] if kind != "uncovered" or
               arm != "real_B25" else "xx", edgecolor=INK, linewidth=0.6, alpha=0.85)
        ax.errorbar(i, np.mean(v), yerr=[[np.mean(v) - lo], [hi - np.mean(v)]], color=INK, capsize=3)
        ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=7, color=INK, alpha=0.5, zorder=3)
        data.append({"arm": arm, "kind": kind, "n_cells": len(v), "mean": np.mean(v), "ci95_low": lo, "ci95_high": hi})
    ax.axhline(0, color=TAN, linewidth=0.8)
    ax.set_xticks(range(len(kinds)), [k[2] for k in kinds], fontsize=7)
    ax.set_ylabel("Retained identity mAP change\nfrom no repair (higher = better)")
    ax.set_title("Who recovers? Per-identity change from no repair, validation, step 500", fontsize=9)
    out(run, fig, "p7_covered_uncovered", data, ["covered_uncovered_validation.csv"],
        "Mean per-identity validation mAP change from the same cell's no-repair run, averaged within cell, for "
        "retained identities that had an anchor image and those that did not. Bars: mean over cells with 95% "
        "bootstrap interval; dots: cells. Validation only; exploratory.")


def paired_fig(run, A):
    p = rows(A, "paired_test.csv")
    claims = [("C1_real_B25", "Real B25 - no repair", 0.01), ("C1_proxy_P25", "Proxy P25 - no repair", 0.01),
              ("C2_real_B25_vs_uniform_B3R", "Real B25 - uniform B3R", -0.01),
              ("C3_proxy_P25_vs_real_B25", "Proxy P25 - real B25", -0.01),
              ("C3_proxy_P25_vs_uniform_B3R", "Proxy P25 - uniform B3R", -0.01)]
    fig, axes = plt.subplots(1, len(claims), figsize=(13, 4), sharey=False)
    data = []
    rng = np.random.default_rng(3)
    for ax, (name, label, thr) in zip(axes, claims, strict=True):
        for j, g in enumerate(STRATA):
            rr = [r for r in p if r["claim"] == name and r["stratum"] == g and r["available"] == "True"]
            col, mk = SMARK[g]
            for r in rr:
                x = j + rng.uniform(-0.2, 0.2)
                d = f(r["diff"])
                matched = r["matched"] == "True"
                ax.scatter(x, d, color=col if matched else CREAM, edgecolors=col, marker=mk, s=22, linewidths=1)
                data.append({"claim": name, "cell": r["cell"], "stratum": g, "diff": d, "matched": matched})
            if rr:
                ax.plot([j - 0.3, j + 0.3], [np.mean([f(r["diff"]) for r in rr])] * 2, color=INK, linewidth=1.5)
        ax.axhline(thr, color=RED, linestyle="--", linewidth=1)
        ax.axhline(0, color=TAN, linewidth=0.7)
        ax.set_xticks(range(3), [g.capitalize() for g in STRATA], fontsize=8)
        ax.set_title(label, fontsize=8)
    axes[0].set_ylabel("Paired test difference, retained mAP")
    handles = [Line2D([], [], color=SMARK[g][0], marker=SMARK[g][1], linestyle="none", label=g) for g in STRATA]
    handles += [Line2D([], [], color=EMBER, marker="o", markerfacecolor=CREAM, linestyle="none",
                       label="unmatched on forgetting"),
                Line2D([], [], color=RED, linestyle="--", label="margin"), Line2D([], [], color=INK, label="mean")]
    fig.legend(handles=handles, fontsize=7, frameon=False, loc="outside lower center", ncol=6)
    fig.suptitle("Per-target paired differences on the sealed test (one point per target on one original model)",
                 fontsize=10)
    out(run, fig, "p7_paired_differences", data, ["paired_test.csv"],
        "Paired test retained-mAP differences per primary cell for the frozen contrasts, by target stratum. Hollow "
        "markers: pair fails the frozen forgetting match. Dashed: frozen margin. Cells without a feasible gamma for "
        "either arm are absent (not imputed) and count as unmatched in C2 and C3.")


def count_groups(run, A):
    c = rows(A, "count_groups_test.csv")
    splits = ("original", "rot1", "rot2", "balanced")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    data = []
    for ax, sp in zip(axes, splits, strict=True):
        for k, arm in enumerate(("no_repair", "real_B25", "proxy_P25")):
            for j, g in enumerate(STRATA):
                v = [f(r["change_from_original"]) for r in c if r["split"] == sp and r["arm"] == arm and
                     r["count_group"] == g and r["view"] == "raw"]
                if not v:
                    continue
                ax.bar(j + (k - 1) * 0.27, np.mean(v), width=0.26, color=ARM[arm]["color"], hatch=ARM[arm]["hatch"],
                       edgecolor=INK, linewidth=0.5, label=ARM[arm]["label"] if sp == "original" and j == 0 else None)
                data.append({"split": sp, "arm": arm, "count_group": g, "cells": len(v), "mean_change": np.mean(v)})
        ax.axhline(0, color=TAN, linewidth=0.7)
        n = {"original": "16 / 8 / 4", "balanced": "8 / 8 / 8"}.get(sp, "16 / 8 / 4, rotated identities")
        ax.set_xticks(range(3), ["High", "Medium", "Low"], fontsize=8)
        ax.set_title(f"{sp} split\nimages per identity {n}", fontsize=8)
    axes[0].set_ylabel("Retained group mAP change from Original\n(test, raw; higher = better)", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    out(run, fig, "p7_count_rotation", data, ["count_groups_test.csv"],
        "Test retained mAP change from Original by retained-identity count group, on the original split, the two "
        "count-rotated splits and the balanced split. The groups in rot1 and rot2 contain different people at the "
        "same counts. Few cells on the rotated and balanced splits (2-4); descriptive.")


def proxy_scatter(run, A):
    p = rows(A, "paired_test.csv")
    gains = defaultdict(dict)
    for r in p:
        if r["claim"] in ("C1_real_B25", "C1_proxy_P25") and r["available"] == "True":
            gains[r["cell"]][r["claim"]] = (f(r["diff"]), r["stratum"])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    data = []
    for cell, d in gains.items():
        if len(d) < 2:
            continue
        x, g = d["C1_real_B25"]
        y = d["C1_proxy_P25"][0]
        ax.scatter(x, y, color=SMARK[g][0], marker=SMARK[g][1], s=28, edgecolors=INK, linewidths=0.4)
        data.append({"cell": cell, "stratum": g, "real_B25_gain": x, "proxy_P25_gain": y})
    lim = [0, max(max(r["real_B25_gain"], r["proxy_P25_gain"]) for r in data) * 1.1]
    ax.plot(lim, lim, color=TAN, linestyle="--", linewidth=1)
    ax.set_xlabel("Real B25 gain over no repair, retained mAP")
    ax.set_ylabel("Proxy P25 gain over no repair, retained mAP")
    ax.legend(handles=[Line2D([], [], color=SMARK[g][0], marker=SMARK[g][1], linestyle="none", label=g)
                       for g in STRATA] + [Line2D([], [], color=TAN, linestyle="--", label="equal gain")],
              fontsize=7, frameon=False, loc="upper left")
    ax.set_title(f"Proxy vs real anchors, sealed test ({len(data)} cells with both)", fontsize=9)
    out(run, fig, "p7_proxy_vs_real", data, ["paired_test.csv"],
        "Per-cell test retained-mAP gain over no repair for proxy anchors (zero retained images) against real "
        "anchors of equal count, for cells where both had a feasible gamma.")


def allocations(run, A):
    a = rows(A, "allocations_by_group.csv")
    arms = [x for x in ("uniform_B3R", "lu_weighted_B3R", "uniform_B3R_no_pilot", "damage_count_B3R",
                        "count_only_B3R", "shuffled_damage_B3R") if any(r["arm"] == x for r in a)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    data = []
    w = 0.8 / len(arms)
    for k, arm in enumerate(arms):
        for j, g in enumerate(STRATA):
            v = [f(r["mean_images_per_identity"]) for r in a if r["arm"] == arm and r["count_group"] == g]
            ax.bar(j + (k - len(arms) / 2 + 0.5) * w, np.mean(v), width=w, color=ARM[arm]["color"],
                   hatch=ARM[arm]["hatch"], edgecolor=INK, linewidth=0.5, label=ARM[arm]["label"] if j == 0 else None,
                   hatchcolor=hc(ARM[arm]["color"]))
            data.append({"arm": arm, "count_group": g, "cells": len(v), "mean_images_per_identity": np.mean(v)})
    ax.set_xticks(range(3), ["High (16)", "Medium (8)", "Low (4)"])
    ax.set_xlabel("Retained identity count group (training images)")
    ax.set_ylabel("Anchor images per identity at B=297")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.set_title("B3R allocations by count group (selected endpoints)", fontsize=9)
    out(run, fig, "p7_allocations", data, ["allocations_by_group.csv"],
        "Mean retained training images allocated per identity at B=3R=297, by count group and allocator, for "
        "the validation-selected endpoints. Allocation is decided before any outcome.")


def attacks(run, A):
    s = rows(A, "attacks_by_method.csv")
    arms = ("Original", "no_repair", "real_B25", "proxy_P25")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    data = []
    for ax, (key, label) in zip(axes[:2], (("prototype_target_top1", "Prototype attack: target top-1"),
                                           ("probe_target_acc", "Linear probe: target accuracy")), strict=True):
        for k, arm in enumerate(arms):
            for j, split in enumerate(("validation", "test")):
                r = next(x for x in s if x["arm"] == arm and x["split"] == split)
                ax.bar(k + (j - 0.5) * 0.38, f(r[key]), width=0.36, color=ARM[arm]["color"],
                       hatch="" if split == "validation" else "///",
                       edgecolor=INK, hatchcolor=hc(ARM[arm]["color"]), linewidth=0.5)
                data.append({"attack": key, "arm": arm, "split": split, "value": f(r[key]), "cells": r["n_cells"]})
        ax.set_xticks(range(4), [ARM[a]["label"] for a in arms], fontsize=7)
        ax.set_title(label + " (lower = better)", fontsize=8)
        ax.set_ylim(0, 1.05)
    ax = axes[2]
    for arm in arms:
        r = next(x for x in s if x["arm"] == arm and x["split"] == "test")
        y = [f(r["relearn25_forgotten_map"]), f(r["relearn100_forgotten_map"])]
        ax.plot([25, 100], y, color=ARM[arm]["color"], marker=ARM[arm]["marker"], label=ARM[arm]["label"])
        data += [{"attack": "relearning", "arm": arm, "split": "test", "steps": n, "forgotten_map": v}
                 for n, v in zip((25, 100), y, strict=True)]
    ax.set_xlabel("Relearning updates on retained data")
    ax.set_ylabel("Forgotten mAP after relearning")
    ax.set_title("Relearning attack, test (lower = better)", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, frameon=False)
    axes[0].legend(handles=[Patch(facecolor=CREAM, edgecolor=INK, label="validation"),
                            Patch(facecolor=CREAM, edgecolor=INK, hatch="///", label="test")], fontsize=7, frameon=False)
    fig.suptitle("Residual-identity attacks on the fixed 9-cell attack subset (real B25: 8 cells)", fontsize=10)
    out(run, fig, "p7_attacks", data, ["attacks_by_method.csv"],
        "Attack results, mean over the nine pre-fixed attack cells (real B25 missing on one: no feasible gamma). "
        "Prototype: nearest-prototype identification with five forget images (after Ha et al.). Probe: logistic "
        "regression on training embeddings (after the Illusion of Unlearning paper). Relearning: SGD on retained "
        "images only. Declared adaptations in phase6_attacks.py.")


def compute(run, A):
    c = [r for r in rows(A, "compute_by_run.csv") if r["excluded_sleep"] == "False" and f(r["wall_seconds"])]
    arms = [a[0] for a in f6.ARMS if any(r["arm"] == a[0] for r in c)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    data = []
    for i, arm in enumerate(arms):
        w = [f(r["wall_seconds"]) for r in c if r["arm"] == arm]
        v = [f(r["peak_reserved_gib"]) for r in c if r["arm"] == arm]
        b = axes[0].boxplot([w], positions=[i], widths=0.5, patch_artist=True, showfliers=False)
        b["boxes"][0].set(facecolor=ARM[arm]["color"], hatch=ARM[arm]["hatch"], edgecolor=INK,
                          hatchcolor=hc(ARM[arm]["color"]))
        for k in ("medians", "whiskers", "caps"):
            for line in b[k]:
                line.set_color(INK if ARM[arm]["color"] != INK else CREAM if k == "medians" else INK)
        axes[1].bar(i, max(v), color=ARM[arm]["color"], hatch=ARM[arm]["hatch"], edgecolor=INK, linewidth=0.5,
                    hatchcolor=hc(ARM[arm]["color"]))
        data.append({"arm": arm, "runs": len(w), "median_wall_seconds": np.median(w), "p10": np.quantile(w, 0.1),
                     "p90": np.quantile(w, 0.9), "max_peak_reserved_gib": max(v)})
    for ax in axes:
        ax.set_xticks(range(len(arms)), [ARM[a]["label"] for a in arms], rotation=55, ha="right", fontsize=7)
    axes[0].set_ylabel("Wall seconds per run")
    axes[0].set_title("Wall time per grid run (laptop sleep run excluded)", fontsize=9)
    axes[1].set_ylabel("Peak reserved VRAM (GiB)")
    axes[1].set_title("Peak reserved VRAM, RTX 4050 6 GB", fontsize=9)
    out(run, fig, "p7_runtime_vram", data, ["compute_by_run.csv"],
        "Per-run wall time (box: quartiles; whiskers 1.5 IQR) and maximum peak reserved VRAM by arm over the 924 "
        "Phase 6 grid runs; the run spanning the laptop sleep and the run without a ledger row are excluded from "
        "wall time (deviations 16 and 17).")


def sensitivity(run, A):
    cs = rows(A, "claims_sensitivity.csv")
    names = ["C2_real_B25_vs_uniform_B3R", "C3_proxy_P25_vs_real_B25", "C3_proxy_P25_vs_uniform_B3R"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    data = []
    y = 0
    labels = []
    for name in names:
        for scope in ("pooled", *STRATA):
            r = next(x for x in cs if x["claim"] == name and x["scope"] == scope)
            if f(r["mean"]) is None:
                continue
            col = INK if scope == "pooled" else SMARK[scope][0]
            ax.plot([f(r["seed_sweep_bound_min"]), f(r["seed_sweep_bound_max"])], [y, y], color=SAND, linewidth=6,
                    solid_capstyle="butt")
            ax.scatter(f(r["frozen_bound"]), y, marker="|", s=160, color=col, zorder=3)
            ax.scatter(f(r["hier_bound"]), y, marker="x", s=40, color=DARK, zorder=4)
            ax.scatter(f(r["mean"]), y, marker="o", s=26, color=col, zorder=3)
            mf = f(r["matched_fraction_incl_missing"])
            ax.text(0.004, y, f"matched {r['matched']}/{r['n_cells']}" + (" (< 2/3)" if mf is not None and mf < 2 / 3
                                                                           else ""), fontsize=7, va="center")
            labels.append(f"{name.split('_vs_')[0].replace('_', ' ')} vs {name.split('_vs_')[1].replace('_', ' ')}"
                          f" | {scope}")
            data.append({k: r[k] for k in ("claim", "scope", "mean", "frozen_bound", "hier_bound",
                                           "seed_sweep_bound_min", "seed_sweep_bound_max",
                                           "seed_sweep_bound_pass_share", "matched", "n_cells", "frozen_pass")})
            y += 1
    ax.axvline(-0.01, color=RED, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 0.02)
    ax.set_xlabel("Retained mAP difference: mean (dot), frozen 5% bound (bar), hierarchical bound (x),\n"
                  "bound range over 50 bootstrap seeds (band); dashed = -0.01 margin")
    ax.set_title("Non-inferiority claims C2 and C3: how robust is each verdict?", fontsize=9)
    out(run, fig, "p7_claim_sensitivity", data, ["claims_sensitivity.csv"],
        "Frozen one-sided 95% bootstrap bounds for C2 and C3 with the Phase 7 sensitivity analyses: two-stage "
        "bootstrap over original models then cells, and the spread of the frozen bound over 50 bootstrap seeds. "
        "The matching condition (at least two thirds of all cells matched, missing = unmatched) is printed.")


def shift(run, A):
    s = rows(A, "shared_shift_test.csv")
    arms = ("no_repair", "proxy_P25", "real_B25", "uniform_B3R")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    data = []
    for ax, (key, label) in zip(axes, (("centroid_cosine_mean", "Centroid cosine to Original (higher = closer)"),
                                       ("mean_displacement_norm", "Mean centroid displacement"),
                                       ("shared_share", "Share of displacement that is common")), strict=True):
        for i, arm in enumerate(arms):
            v = [f(r[key]) for r in s if r["arm"] == arm]
            lo, hi = ci(v)
            ax.bar(i, np.mean(v), color=ARM[arm]["color"], hatch=ARM[arm]["hatch"], edgecolor=INK, linewidth=0.5)
            ax.errorbar(i, np.mean(v), yerr=[[np.mean(v) - lo], [hi - np.mean(v)]], color=INK, capsize=3)
            data.append({"measure": key, "arm": arm, "cells": len(v), "mean": np.mean(v), "ci95_low": lo,
                         "ci95_high": hi})
        ax.set_xticks(range(4), [ARM[a]["label"] for a in arms], fontsize=7, rotation=20)
        ax.set_title(label, fontsize=8)
    fig.suptitle("Shared embedding shift of retained identities, released test embeddings (exploratory)", fontsize=10)
    out(run, fig, "p7_shared_shift", data, ["shared_shift_test.csv"],
        "For retained identities on the base test set: mean cosine between each identity's Original and updated "
        "centroid, mean centroid displacement, and the share of displacement explained by one common vector "
        "(1 = all identities moved together). Means over cells with 95% bootstrap intervals. Exploratory.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True)
    args = parser.parse_args()
    apply_theme()
    with Run("phase7_figures", {"classification": "phase7_figures", "analysis": args.analysis},
             "phase7_analysis") as run:
        for fn in (zero_loss, saturation, tradeoff, covered, paired_fig, count_groups, proxy_scatter, allocations,
                   attacks, compute, sensitivity, shift):
            fn(run, args.analysis)
            print("figure", fn.__name__, flush=True)
        tables = sorted({s for i in INDEX for s in i["sources"]})
        (run.path / "figure_index.json").write_text(json.dumps(
            {"analysis_run": args.analysis, "source_table_sha256": {t: file_sha256(ROOT / args.analysis / "tables" / t)
                                                                    for t in tables}, "figures": INDEX}, indent=1),
            encoding="utf-8")
        print("FIGURES", run.path)


if __name__ == "__main__":
    main()
