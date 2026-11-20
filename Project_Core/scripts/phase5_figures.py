"""Draw the Phase5 figures from saved analysis tables and copy each table beside its figure."""

import csv
import shutil

import numpy as np
from matplotlib import pyplot as plt

from face_unlearning.artifacts import Run
from face_unlearning.paths import ROOT
from face_unlearning.theme import PALETTE, apply_theme, save_figure

INK, BROWN, TAN, EMBER, RED = PALETTE[0], PALETTE[4], PALETTE[2], PALETTE[7], PALETTE[8]
REQUESTS_00 = ("K1_high_00", "K1_medium_00", "K1_low_00")
TITLES = {
    "K1_high_00": "High, n=16",
    "K1_medium_00": "Medium, n=8",
    "K1_low_00": "Low, n=4",
    "K1_high_01": "High, n=16",
    "K1_medium_01": "Medium, n=8",
    "K1_low_01": "Low, n=4",
}
FAMILIES = (
    ("random_cover", "Real anchors", INK, "o", "-"),
    ("proxy_mse", "Proxy anchors", EMBER, "s", "--"),
    ("proxy_mean", "Proxy, mean only", RED, "^", ":"),
    ("uniform", "Real, uniform B2R to B4R", BROWN, "D", "-."),
)


def latest(stage):
    runs = sorted((ROOT / "Runs/contribution_analysis").glob(f"*phase5_analysis_{stage}_*"))
    if not runs:
        raise FileNotFoundError(f"No analysis for stage {stage}")
    return runs[-1] / "tables"


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value):
    return float(value) if value not in ("", None) else float("nan")


def keep(run, source):
    shutil.copy(source, run.path / "tables" / source.name)
    return table(source)


def budget_curves(run):
    selected = keep(run, latest("C") / "anchor_selected.csv")
    candidates = table(latest("C") / "anchor_candidates.csv")
    reference = {r["request_id"]: r for r in candidates if r["family"] == "no_repair"}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6), sharex=True, sharey="row")
    views = (("retained_map", "Change in retained mAP\nfrom no repair, base gallery"),
             ("ext_retained_map", "Change in retained mAP\nfrom no repair, 2000 distractors"))  # fmt: skip
    for row_index, (field, label) in enumerate(views):
        for column, request_id in enumerate(REQUESTS_00):
            ax = axes[row_index][column]
            base = number(reference[request_id][field])
            for family, name, color, marker, style in FAMILIES:
                rows = sorted(
                    (r for r in selected if r["request_id"] == request_id and r["family"] == family),
                    key=lambda r: int(r["anchor_count"]),
                )
                points = [(int(r["anchor_count"]), number(r[field]) - base) for r in rows if r["run"]]
                if points:
                    ax.plot(*zip(*points, strict=True), color=color, marker=marker, linestyle=style,
                            linewidth=2, markersize=7, label=name)  # fmt: skip
            ax.axhline(0, color=TAN, linewidth=1)
            ax.set_xscale("log")
            ax.set_xticks([10, 25, 50, 99, 297])
            ax.set_xticklabels(["10", "25", "50", "99", "297"])
            ax.minorticks_off()
            if row_index == 0:
                ax.set_title(TITLES[request_id])
            else:
                ax.set_xlabel("Anchor images")
            if column == 0:
                ax.set_ylabel(label)
    axes[0][0].legend(loc="lower right", fontsize=8)
    axes[0][2].text(0.5, 0.06, "Real B25 and B99: no feasible gamma", transform=axes[0][2].transAxes,
                    ha="center", fontsize=8, color=INK)  # fmt: skip
    fig.suptitle("Retained gain by anchor count at each cell's selected gamma, _00 requests only")
    fig.tight_layout()
    save_figure(fig, run.path / "plots/phase5_budget_curves")


def coverage(run):
    rows = keep(run, latest("C") / "covered_uncovered.csv")
    rows = [r for r in rows if r["family"] == "random_cover" and int(r["anchor_count"]) < 99]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    styles = {"covered": (INK, "o", -0.08, "Has an anchor"), "uncovered": (EMBER, "s", 0.08, "No anchor")}
    for ax, request_id in zip(axes, REQUESTS_00, strict=True):
        counts = sorted({int(r["anchor_count"]) for r in rows if r["request_id"] == request_id})
        for label, (color, marker, shift, name) in styles.items():
            cells = {
                int(r["anchor_count"]): r
                for r in rows
                if r["request_id"] == request_id and r["identities"] == label
            }
            x = np.arange(len(counts)) + shift
            mean = np.array([number(cells[c]["mean_retained_map_change_vs_no_repair"]) for c in counts])
            low = np.array([number(cells[c]["low"]) for c in counts])
            high = np.array([number(cells[c]["high"]) for c in counts])
            ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=marker, color=color, capsize=3,
                        markersize=7, label=name)  # fmt: skip
        ax.axhline(0, color=TAN, linewidth=1)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels([f"B{c}" for c in counts])
        ax.set_title(TITLES[request_id])
    axes[0].set_ylabel("Change in identity mAP from no repair\n(mean, bootstrap 95% interval)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Identities without an anchor also recover (one selector draw, one seed, wide intervals)")
    fig.tight_layout()
    save_figure(fig, run.path / "plots/phase5_covered_uncovered")


def stage_a(run):
    rows = keep(run, latest("A") / "stage_a_contrasts.csv")
    arms = ("delta_0.05", "fixed_m1", "aug_base", "aug_delta_0.05")
    names = ("Margin, delta 0.05", "Margin m=1", "Augment", "Augment + margin")
    available = [(a, n) for a, n in zip(arms, names, strict=True) if any(r["arm"] == a for r in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=False)
    panels = (
        ("delta_ext_forgotten_map", "Forgotten mAP, extended raw", -0.05),
        ("delta_ext_centered_forgotten_map", "Forgotten mAP, extended centered", -0.05),
        ("delta_retained_map", "Retained mAP", -0.01),
    )
    width = 0.36
    for ax, (field, title, threshold) in zip(axes, panels, strict=True):
        for index, (request_id, color, hatch) in enumerate(
            (("K1_low_00", INK, ""), ("K1_low_01", EMBER, "//"))
        ):
            values = []
            for arm, _ in available:
                cell = [r for r in rows if r["request_id"] == request_id and r["arm"] == arm]
                values.append(number(cell[0][field]) if cell else float("nan"))
            ax.bar(np.arange(len(available)) + (index - 0.5) * width, values, width * 0.92, color=color,
                   hatch=hatch, label=request_id)  # fmt: skip
        ax.axhline(threshold, color=RED, linestyle="--", linewidth=1.5, label=f"Rule {threshold}")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(range(len(available)))
        ax.set_xticklabels([n for _, n in available], rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Change from base HardDisp")
    axes[0].legend(fontsize=8)
    fig.suptitle("H_A fails: removing the zero-loss state barely moves held-out forgetting")
    fig.tight_layout()
    save_figure(fig, run.path / "plots/phase5_stage_a")


def allocators(run):
    rows = keep(run, latest("D") / "allocator_comparisons.csv")
    rows = [
        r
        for r in rows
        if r["method"] == "damage_count"
        and r["budget_multiple"] == "3"
        and r["reference"] in {"count_only", "shuffled_damage"}
    ]
    requests = sorted({r["request_id"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    styles = {"count_only": (INK, "o", 0.13, "Against count only"),
              "shuffled_damage": (EMBER, "s", -0.13, "Against shuffled damage")}  # fmt: skip
    for reference, (color, marker, shift, name) in styles.items():
        cells = {r["request_id"]: r for r in rows if r["reference"] == reference}
        y = np.arange(len(requests)) + shift
        mean = np.array([number(cells[q]["paired_mean"]) for q in requests])
        low = np.array([number(cells[q]["paired_low"]) for q in requests])
        high = np.array([number(cells[q]["paired_high"]) for q in requests])
        ax.errorbar(mean, y, xerr=[mean - low, high - mean], fmt=marker, color=color, capsize=3,
                    markersize=7, label=name)  # fmt: skip
    ax.axvline(0, color=INK, linewidth=1)
    ax.axvline(0.005, color=RED, linestyle="--", linewidth=1.5, label="Saved rule 0.005")
    ax.set_yticks(range(len(requests)))
    ax.set_yticklabels(requests)
    ax.set_xlabel("Damage-count retained mAP advantage at B3R (paired identity bootstrap, 95%)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("H_D fails: allocation by damage does not beat its controls")
    fig.tight_layout()
    save_figure(fig, run.path / "plots/phase5_allocators")


def validity(run):
    rows = keep(run, latest("D") / "proxy_validity.csv")
    predictors = (("ce_signed", "CE damage", INK, "o"), ("drift", "Probe drift", EMBER, "s"),
                  ("probe_target_cosine", "Probe-target cosine", BROWN, "^"),
                  ("ap0", "Original mAP", RED, "D"))  # fmt: skip
    groups = ("high", "medium", "low")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for index, (key, name, color, marker) in enumerate(predictors):
        cells = {r["scope"]: r for r in rows if r["predictor"] == key}
        y = np.arange(len(groups)) + (index - 1.5) * 0.17
        mean = np.array([number(cells[g]["spearman_with_damage_500"]) for g in groups])
        low = np.array([number(cells[g]["low"]) for g in groups])
        high = np.array([number(cells[g]["high"]) for g in groups])
        ax.errorbar(mean, y, xerr=[mean - low, high - mean], fmt=marker, color=color, capsize=2,
                    markersize=6, label=name)  # fmt: skip
    ax.axvline(0, color=INK, linewidth=1)
    ax.axvline(0.3, color=RED, linestyle="--", linewidth=1.5, label="Saved rule 0.3")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{g.capitalize()} group" for g in groups])
    ax.set_xlabel("Spearman with retrieval damage at step 500, pooled over 4 requests")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5)
    ax.set_title("The one-image CE probe predicts damage only in the high group")
    fig.tight_layout()
    save_figure(fig, run.path / "plots/phase5_proxy_validity")


def stage_e(run):
    tables = latest("E")
    effects = keep(run, tables / "within_identity_effects.csv")
    targets = keep(run, tables / "targets_by_count.csv")
    keep(run, tables / "group_by_count_means.csv")
    keep(run, tables / "variance_shares.csv")
    keep(run, tables / "identity_by_condition.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    views = (("raw_base", "Base gallery", INK, "o"), ("raw_distractors", "With distractors", EMBER, "s"),
             ("centered_distractors", "Centered", BROWN, "^"))  # fmt: skip
    contrasts = ("n8_minus_n4", "n16_minus_n8", "n16_minus_n4")
    for index, (view, name, color, marker) in enumerate(views):
        cells = {r["contrast"]: r for r in effects if r["view"] == view}
        y = np.arange(len(contrasts)) + (index - 1) * 0.2
        mean = np.array([number(cells[c]["mean_change"]) for c in contrasts])
        low = np.array([number(cells[c]["low"]) for c in contrasts])
        high = np.array([number(cells[c]["high"]) for c in contrasts])
        axes[0].errorbar(mean, y, xerr=[mean - low, high - mean], fmt=marker, color=color, capsize=2,
                         markersize=6, label=name)  # fmt: skip
    axes[0].axvline(0, color=INK, linewidth=1)
    axes[0].set_yticks(range(len(contrasts)))
    axes[0].set_yticklabels(["n8 - n4", "n16 - n8", "n16 - n4"])
    axes[0].set_xlabel("Same-identity change in Original mAP")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    styles = (("-", "o", INK), ("--", "s", EMBER), (":", "^", BROWN), ("-.", "D", RED))
    for (identity, (style, marker, color)) in zip(sorted({r["target"] for r in targets}), styles, strict=True):
        rows = sorted((r for r in targets if r["target"] == identity), key=lambda r: int(r["n"]))
        n = [int(r["n"]) for r in rows]
        axes[1].plot(n, [int(r["zero_loss_logged_steps"]) for r in rows], color=color, marker=marker,
                     linestyle=style, linewidth=2, markersize=7, label=f"Target {identity}")  # fmt: skip
        axes[2].plot(n, [number(r["ext_forgotten_map"]) for r in rows], color=color, marker=marker,
                     linestyle=style, linewidth=2, markersize=7)  # fmt: skip
    for ax, label in ((axes[1], "Logged steps at zero forget loss"), (axes[2], "Forgotten mAP, extended raw")):
        ax.set_xscale("log")
        ax.set_xticks([4, 8, 16])
        ax.set_xticklabels(["4", "8", "16"])
        ax.minorticks_off()
        ax.set_xlabel("Target's training images")
        ax.set_ylabel(label)
    axes[1].legend(fontsize=7)
    fig.suptitle("Same people at different image counts (one seed per split, descriptive)")
    fig.tight_layout()
    save_figure(fig, run.path / "plots/phase5_count_control")


def stage_f(run):
    rows = keep(run, latest("F") / "stage_f_arms.csv")
    requests = ("K1_high_01", "K1_medium_01", "K1_low_01")
    arms = (("proxy_mse_P25", "Proxy P25, retained B=0", EMBER, "//"),
            ("random_cover_B25", "Real B25", INK, ""),
            ("uniform_B3R", "Uniform B3R", BROWN, ".."),
            ("lu_weighted_B3R", "Lu-inspired B3R", TAN, "xx"),
            ("uniform_B3R_no_pilot", "No-pilot uniform B3R", PALETTE[5], "\\\\"))  # fmt: skip
    keep(run, latest("F") / "stage_f_exploratory.csv")
    base = {r["request_id"]: r for r in rows if r["arm"] == "no_repair"}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, sharey="row")
    width = 0.16
    panels = (
        ("retained_map", "Retained mAP, base gallery", 0.01, "Rule: gain 0.01"),
        ("ext_retained_map", "Retained mAP, 2000 distractors", None, None),
        ("forgotten_map", "Forgotten mAP, 4 queries (saved rule)", 0.05, "Rule: at most +0.05"),
        ("ext_forgotten_map", "Forgotten mAP, extended queries (post hoc view)", 0.05, "Same tolerance"),
    )
    for ax, (field, title, threshold, line) in zip(axes.flat, panels, strict=True):
        for index, (arm, name, color, hatch) in enumerate(arms):
            values = []
            for request_id in requests:
                cell = [r for r in rows if r["request_id"] == request_id and r["arm"] == arm]
                values.append(number(cell[0][field]) - number(base[request_id][field]))
            ax.bar(np.arange(len(requests)) + (index - 2) * width, values, width * 0.9, color=color,
                   hatch=hatch, label=name)  # fmt: skip
        if threshold is not None:
            ax.axhline(threshold, color=RED, linestyle="--", linewidth=1.5, label=line)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(range(len(requests)))
        ax.set_xticklabels([f"{q}\n{TITLES[q]}" for q in requests], fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0][0].set_ylabel("Change from no repair")
    axes[1][0].set_ylabel("Change from no repair (above zero is worse)")
    fig.legend(*axes[1][0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=8)
    fig.suptitle("Stage F: neither P25 nor B25 passes the saved carry-over rule, though retained gains carry over")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, run.path / "plots/phase5_carryover")


def main():
    apply_theme()
    with Run("phase5_figures", {"classification": "phase5_figures"}, "contribution_analysis") as run:
        for draw in (budget_curves, coverage, stage_a, allocators, validity, stage_e, stage_f):
            draw(run)
        print("FIGURES", run.path)


if __name__ == "__main__":
    main()
