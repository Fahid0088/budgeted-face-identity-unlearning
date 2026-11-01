"""Themed Phase4 validation trade-offs, budget curves and allocation/exposure figures."""

import numpy as np
from matplotlib import pyplot as plt

from face_unlearning.artifacts import Run, write_json
from face_unlearning.data_protocol import csv_bytes, read_csv
from face_unlearning.paths import ROOT
from face_unlearning.theme import LINESTYLES, MARKERS, THEME, apply_theme, save_figure
from face_unlearning.unlearn_base import read_json

METHODS = ["random", "uniform", "count_only", "lu_weighted"]
NAMES = {
    "random": "Coverage random",
    "uniform": "Identity uniform",
    "count_only": "Count only",
    "lu_weighted": "Lu-inspired weights",
}
COLORS = {
    "random": THEME["method_colors"]["random"],
    "uniform": THEME["method_colors"]["uniform"],
    "count_only": THEME["method_colors"]["count_only"],
    "lu_weighted": THEME["method_colors"]["adaptive_weighting"],
}


def save_csv(path, rows):
    if rows:
        path.write_bytes(csv_bytes(rows, list(rows[0])))


def render(results, analysis, output):
    apply_theme()
    rows = read_csv(analysis / "tables/all_validation_endpoints.csv")
    selected = [r for r in results["selected"] if r["feasible"]]
    chosen = {r["run"] for r in selected}
    requests = ["K1_high_00", "K1_medium_00", "K1_low_00"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, request in zip(axes, requests, strict=True):
        reference = next(
            r for r in rows if r["request_id"] == request and r["method"] == "no_repair"
        )
        ax.scatter(
            float(reference["forgotten_map"]),
            float(reference["retained_map"]),
            color=THEME["method_colors"]["hard_dispersion"],
            marker="x",
            s=65,
            label="No repair, B=0",
        )
        for i, method in enumerate(METHODS):
            subset = [
                r
                for r in rows
                if r["request_id"] == request
                and r["method"] == method
                and r["protocol"] == "shared_pilot"
                and int(r["budget_multiple"]) == 3
            ]
            subset.sort(key=lambda r: float(r["gamma"]))
            ax.plot(
                [float(r["forgotten_map"]) for r in subset],
                [float(r["retained_map"]) for r in subset],
                color=COLORS[method],
                linestyle=LINESTYLES[i],
                linewidth=1.1,
            )
            for r in subset:
                ax.scatter(
                    float(r["forgotten_map"]),
                    float(r["retained_map"]),
                    marker=MARKERS[i],
                    s=65,
                    facecolor=COLORS[method] if r["run"] in chosen else THEME["background"],
                    edgecolor=COLORS[method],
                    linewidth=1.6,
                    label=NAMES[method] if float(r["gamma"]) == 0.1 else None,
                )
        ax.set_title(request)
        ax.set_xlabel("Forgotten validation mAP (lower is better)")
        ax.set_ylabel("Retained validation mAP (higher is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncols=5)
    fig.suptitle(
        "B=3R: all gamma candidates; filled markers are validation-selected feasible endpoints"
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    save_figure(fig, output / "plots/validation_tradeoffs")
    save_csv(
        output / "tables/figure_tradeoffs.csv",
        [r for r in rows if int(r["budget_multiple"]) == 3 and r["protocol"] == "shared_pilot"],
    )
    trajectory_data = []
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for j, request in enumerate(requests):
        reference = next(
            r for r in rows if r["request_id"] == request and r["method"] == "no_repair"
        )
        methods = [("no_repair", reference["run"], 0.0)] + [
            (r["method"], r["run"], r["gamma"])
            for r in selected
            if r["request_id"] == request and r["budget_multiple"] == 3
        ]
        for i, (method, folder, gamma) in enumerate(methods):
            current = read_csv(ROOT / folder / "tables/trajectory.csv")
            trajectory_data.extend(
                {"request_id": request, "method": method, "gamma": gamma, **r} for r in current
            )
            color = (
                THEME["method_colors"]["hard_dispersion"]
                if method == "no_repair"
                else COLORS[method]
            )
            name = "No repair" if method == "no_repair" else NAMES[method]
            for col, key in enumerate(["forgotten_map", "retained_map"]):
                axes[j, col].plot(
                    [int(r["step"]) for r in current],
                    [float(r[key]) for r in current],
                    color=color,
                    marker=MARKERS[i],
                    linestyle=LINESTYLES[i],
                    linewidth=1.6,
                    label=name,
                )
                axes[j, col].set_xlabel("Total updates (includes shared20)")
                axes[j, col].set_title(f"{request} | {'Forgotten' if col == 0 else 'Retained'} mAP")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncols=5)
    fig.suptitle(
        "All fixed validation steps of selected B3R endpoints; checkpoint selection remains step500"
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    save_figure(fig, output / "plots/validation_trajectories")
    save_csv(output / "tables/figure_validation_trajectories.csv", trajectory_data)
    # One calibration target across budgets: no CI or count-stratified robustness is implied.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    budget_data = []
    for i, method in enumerate(METHODS):
        subset = sorted(
            (r for r in selected if r["request_id"] == "K1_medium_00" and r["method"] == method),
            key=lambda r: r["budget_multiple"],
        )
        for ax, key, label in [
            (axes[0], "retained_map", "Retained validation mAP"),
            (axes[1], "forgotten_map", "Forgotten validation mAP"),
        ]:
            ax.plot(
                [r["budget_multiple"] for r in subset],
                [r[key] for r in subset],
                color=COLORS[method],
                marker=MARKERS[i],
                linestyle=LINESTYLES[i],
                linewidth=1.8,
                label=NAMES[method],
            )
            ax.set_xlabel("Unique retained images: B/R")
            ax.set_xticks([2, 3, 4], ["2R (198)", "3R (297)", "4R (396)"])
            ax.set_ylabel(label)
        budget_data.extend(subset)
    reference = next(
        r for r in rows if r["request_id"] == "K1_medium_00" and r["method"] == "no_repair"
    )
    for ax, key in zip(axes, ["retained_map", "forgotten_map"], strict=True):
        ax.axhline(
            float(reference[key]),
            color=THEME["method_colors"]["hard_dispersion"],
            linestyle=":",
            linewidth=1,
            label="No repair, B=0",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncols=5)
    fig.suptitle("K1_medium_00 only: validation-selected, fixed-step500 endpoints")
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    save_figure(fig, output / "plots/budget_curves")
    save_csv(output / "tables/figure_budget_curves.csv", budget_data)
    # Retained count-group deltas from ORIGINAL at B3R, individual request points plus means.
    group_data = []
    for row in selected:
        if row["budget_multiple"] != 3:
            continue
        folder = ROOT / row["run"] / "validation_000500"
        delta = read_csv(folder / "group_deltas.csv")
        for r in delta:
            if r["scope"] == "retained" and r["group"] != "all":
                group_data.append(
                    {
                        "method": row["method"],
                        "request_id": row["request_id"],
                        "group": r["group"],
                        "delta_map": float(r["delta_map"]),
                    }
                )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    groups = ["high", "medium", "low"]
    for i, method in enumerate(METHODS):
        means = []
        for j, group in enumerate(groups):
            vals = [
                r["delta_map"] for r in group_data if r["method"] == method and r["group"] == group
            ]
            x = j + (i - 1.5) * 0.15
            means.append(float(np.mean(vals)))
            ax.scatter([x] * len(vals), vals, color=COLORS[method], marker=MARKERS[i], s=38)
        ax.plot(
            [j + (i - 1.5) * 0.15 for j in range(3)],
            means,
            color=COLORS[method],
            linestyle=LINESTYLES[i],
            marker=MARKERS[i],
            label=NAMES[method],
        )
    ax.set_xticks(range(3), groups)
    ax.axhline(0, color=THEME["foreground"], linestyle=":", linewidth=1)
    ax.set_ylabel("Retained mAP change from Original")
    ax.set_xlabel("Retained training-count group")
    ax.set_title("B3R: request points and descriptive means; retained identity sets overlap")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=4)
    fig.tight_layout()
    save_figure(fig, output / "plots/retained_group_deltas")
    save_csv(output / "tables/figure_retained_group_deltas.csv", group_data)
    # Allocation and realized exposures expose the implicit identity sampling changes.
    allocation = []
    for row in selected:
        if row["request_id"] != "K1_medium_00" or row["budget_multiple"] != 3:
            continue
        selected_rows = read_csv(ROOT / row["run"] / "tables/allocations.csv")
        exposure = read_csv(ROOT / row["run"] / "tables/retained_exposures.csv")
        total_views = sum(
            int(r["tensor_accesses"]) for r in exposure if r["purpose"] == "protected_update"
        )
        for group in groups:
            a = [r for r in selected_rows if r["group"] == group]
            e = sum(
                int(r["tensor_accesses"])
                for r in exposure
                if r["purpose"] == "protected_update" and r["group"] == group
            )
            allocation.append(
                {
                    "method": row["method"],
                    "group": group,
                    "retained_identities": len(a),
                    "mean_selected_images_per_identity": float(
                        np.mean([int(r["selected_images"]) for r in a])
                    ),
                    "realized_update_view_fraction": e / total_views,
                    "unique_image_fraction": sum(int(r["selected_images"]) for r in a) / 297,
                }
            )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, method in enumerate(METHODS):
        subset = [
            next(r for r in allocation if r["method"] == method and r["group"] == g) for g in groups
        ]
        for ax, key, title in [
            (axes[0], "mean_selected_images_per_identity", "Allocated images per identity"),
            (
                axes[1],
                "realized_update_view_fraction",
                "Realized group share of retained update views",
            ),
        ]:
            x = np.arange(3) + (i - 1.5) * 0.18
            ax.bar(
                x,
                [r[key] for r in subset],
                width=0.17,
                color=COLORS[method],
                edgecolor=THEME["foreground"],
                hatch=["//", "..", "xx", "++"][i],
                label=NAMES[method],
            )
            ax.set_xticks(range(3), groups)
            ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncols=4)
    fig.suptitle(
        "B3R, medium target: allocation and sampling are distinct from class-loss weighting"
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    save_figure(fig, output / "plots/allocation_and_exposures")
    save_csv(output / "tables/figure_allocation_exposures.csv", allocation)
    write_json(
        output / "figure_manifest.json",
        {
            "formats": ["png", "pdf", "svg"],
            "palette": "Project_Core/configs/theme.json",
            "classification": "validation-only protected baseline adaptation",
            "figure_data": "tables/figure_*.csv",
            "uncertainty": "descriptive points/means; no confidence intervals",
        },
    )
    print("FIGURES", output, flush=True)


def main():
    results = read_json(ROOT / "Project_Guides/phase04_results.json")
    analysis = ROOT / results["analysis_run"]
    with Run(
        "phase04_figures",
        {
            "classification": "protected_adaptation_validation_figures",
            "analysis": results["analysis_run"],
        },
        "budget_figures",
    ) as run:
        render(results, analysis, run.path)
        write_json(
            ROOT / "Project_Guides/phase04_figures.json",
            {
                "figure_run": str(run.path.relative_to(ROOT)),
                "analysis_run": results["analysis_run"],
            },
        )


if __name__ == "__main__":
    main()
