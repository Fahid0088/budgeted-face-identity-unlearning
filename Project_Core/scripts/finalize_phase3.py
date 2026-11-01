"""Validate paired Phase3 evidence and save measured tables and themed plots."""

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_protocol import csv_bytes, read_csv
from face_unlearning.paths import CORE, ROOT
from face_unlearning.theme import LINESTYLES, MARKERS, THEME, apply_theme, save_figure
from face_unlearning.training_state import config_hash
from face_unlearning.unlearn_base import METHODS, read_json

COLORS = {
    "Original": "#282E2E",
    "GA": "#A60000",
    "RL": "#E56800",
    "Disp": "#877257",
    "HardDisp": "#574034",
}


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.write_bytes(csv_bytes(rows, fields))


def geometry(path):
    with np.load(path / "embeddings.npz") as data:
        raw = data["embeddings"].astype(np.float64)
        z = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        labels = data["identities"]
        matrix = z @ z.T
        between = matrix[labels[:, None] != labels[None, :]]
        centered = z - z.mean(0)
        eigen = np.maximum(np.linalg.eigvalsh(centered @ centered.T / len(z)), 0)
        # Independent NumPy AP/Rank1 over all queries, self exclusion, fixed gallery order.
        single = raw.astype(np.float32)
        single /= np.linalg.norm(single, axis=1, keepdims=True)
        score = single @ single.T
        aps = []
        rank1 = []
        for i in range(len(z)):
            eligible = np.delete(np.arange(len(z)), i)
            order = eligible[np.argsort(-score[i, eligible], kind="stable")]
            matches = labels[order] == labels[i]
            aps.append(
                float(
                    ((np.cumsum(matches) / np.arange(1, len(order) + 1)) * matches).sum()
                    / matches.sum()
                )
            )
            rank1.append(float(matches[0]))
        exported = read_csv(path / "per_query.csv")
        torch_z = F.normalize(torch.tensor(raw, dtype=torch.float32), dim=1)
        # Same frozen FP32 cosine arithmetic, independent NumPy sorting and AP reduction.
        exact_scores = torch.cat(
            [torch_z[i : i + 128] @ torch_z.T for i in range(0, len(z), 128)]
        ).numpy()
        exact_aps, exact_rank1 = [], []
        max_error = float(np.abs(score - exact_scores).max())
        tolerance = 2 * max_error + 1e-7
        non_tie_violations = 0
        for i in range(len(z)):
            eligible = np.delete(np.arange(len(z)), i)
            order = eligible[np.argsort(-exact_scores[i, eligible], kind="stable")]
            matches = labels[order] == labels[i]
            exact_aps.append(
                float(
                    ((np.cumsum(matches) / np.arange(1, len(order) + 1)) * matches).sum()
                    / matches.sum()
                )
            )
            exact_rank1.append(float(matches[0]))
            numpy_order = eligible[np.argsort(-score[i, eligible], kind="stable")]
            source_in_numpy_order = exact_scores[i, numpy_order]
            non_tie_violations += int(np.sum(np.diff(source_in_numpy_order) > tolerance))
        if max_error > 3e-6 or non_tie_violations:
            raise ValueError("Independent cosine discrepancy exceeds measured floating-point ties")
        return {
            "between_identity_mean_cosine": float(between.mean()),
            "mean_embedding_norm": float(np.linalg.norm(z.mean(0))),
            "centered_variance": float(eigen.sum()),
            "effective_covariance_rank": float(eigen.sum() ** 2 / np.square(eigen).sum()),
            "independent_ap_max_abs_diff": max(
                abs(a - float(r["ap"])) for a, r in zip(exact_aps, exported, strict=True)
            ),
            "independent_rank1_max_abs_diff": max(
                abs(a - float(r["rank1"])) for a, r in zip(exact_rank1, exported, strict=True)
            ),
            "numpy_cosine_max_abs_diff": max_error,
            "numpy_full_recompute_ap_max_abs_diff": max(
                abs(a - float(r["ap"])) for a, r in zip(aps, exported, strict=True)
            ),
            "numpy_full_recompute_macro_map_delta": float(
                np.mean(aps) - np.mean([float(r["ap"]) for r in exported])
            ),
            "numeric_tie_tolerance": tolerance,
            "non_tie_rank_inversions": non_tie_violations,
        }


def plots(output, trajectory, endpoints):
    apply_theme()
    requests = list(dict.fromkeys(row["request_id"] for row in trajectory))
    metrics = [
        ("forgotten_map", "Forgotten mAP"),
        ("forgotten_head_accuracy", "Forgotten head accuracy"),
        ("forgotten_compactness", "Forgotten compactness"),
        ("retained_map", "Retained mAP"),
    ]
    fig, axes = plt.subplots(len(requests), 4, figsize=(16, 10), squeeze=False)
    for index, request in enumerate(requests):
        for column, (key, title) in enumerate(metrics):
            ax = axes[index, column]
            for m, method in enumerate(METHODS):
                selected = [
                    r for r in trajectory if r["request_id"] == request and r["method"] == method
                ]
                x = [int(r["step"]) for r in selected]
                y = [float(r[key]) for r in selected]
                if method == "Original":
                    x = [0, 1000]
                    y = y * 2
                ax.plot(
                    x,
                    y,
                    color=COLORS[method],
                    marker=MARKERS[m],
                    linestyle=LINESTYLES[m],
                    markersize=4,
                    linewidth=1.5,
                    label=method,
                )
            ax.set_xscale("symlog", linthresh=5)
            ax.set_xticks([0, 5, 25, 100, 1000], labels=["0", "5", "25", "100", "1000"])
            ax.set_xlabel("Optimizer updates")
            ax.set_title(f"{request.replace('K1_', '')} | {title}")
            if "compactness" not in key:
                ax.set_ylim(-0.03, 1.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncols=5)
    fig.suptitle("Base adaptation: all fixed validation trajectories (one original seed)", y=1.01)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_figure(fig, output / "plots/validation_trajectories")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    keys = [
        ("forgotten_map", "Forgotten test mAP"),
        ("retained_delta_map", "Retained test mAP change"),
        ("forgotten_compactness", "Forgotten test compactness"),
    ]
    for ax, (key, title) in zip(axes, keys, strict=True):
        for g, request in enumerate(requests):
            values = [
                next(r[key] for r in endpoints if r["method"] == m and r["request_id"] == request)
                for m in METHODS
            ]
            ax.plot(
                range(len(METHODS)),
                values,
                color=THEME["series"][g],
                marker=MARKERS[g],
                linestyle=LINESTYLES[g],
                label=request,
                linewidth=1.2,
            )
        ax.set_xticks(range(len(METHODS)), METHODS)
        ax.set_title(title)
        if "delta" in key:
            ax.axhline(0, color=COLORS["Original"], linestyle=":", linewidth=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncols=3)
    fig.suptitle("Fixed endpoints, n=3 target identities; these are not three training seeds")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    save_figure(fig, output / "plots/fixed_test_endpoints")


def main():
    config = read_json(CORE / "configs/base_main.json")
    torch.set_num_threads(config["threads"])
    release_path = ROOT / "Project_Guides/phase03_test_release.json"
    release = read_json(release_path)
    release_hash = file_sha256(release_path)
    if release["config_sha256"] != config_hash(config):
        raise ValueError("Config/release mismatch")
    completed = []
    trajectory = []
    endpoints = []
    deltas = []
    profiles = []
    diagnostics = []
    updates_all = []
    initial_embeddings = None
    paired_batches = {}
    for entry in release["entries"]:
        source = ROOT / entry["source_run"]
        summary = read_json(source / "summary.json")
        if file_sha256(ROOT / entry["checkpoint"]) != entry["checkpoint_sha256"]:
            raise ValueError("Changed checkpoint")
        if not summary["bn_buffers_unchanged"] or summary["checkpoint_reload_max_abs_diff"] != 0:
            raise ValueError("State policy/reload failure")
        if entry["method"] in {"Original", "Disp", "HardDisp"} and not summary["head_unchanged"]:
            raise ValueError("Frozen head changed")
        if entry["method"] in {"Disp", "HardDisp", "GA"} and summary["retain_access"] is not None:
            raise ValueError("Retained image access in zero-retain method")
        if summary["original_sha256"] != config["original_sha256"]:
            raise ValueError("Unpaired original")
        trajectory.extend(read_csv(source / "tables/trajectory.csv"))
        with np.load(source / "validation_000000/embeddings.npz") as data:
            if initial_embeddings is None:
                initial_embeddings = data["embeddings"].copy()
            elif not np.array_equal(initial_embeddings, data["embeddings"]):
                raise ValueError("Paired original validation embeddings differ")
        if entry["method"] != "Original":
            for u in read_csv(source / "tables/updates.csv"):
                updates_all.append(
                    {"request_id": entry["request_id"], "method": entry["method"], **u}
                )
            import json

            with (source / "batches.jsonl").open(encoding="utf-8") as stream:
                batches = [json.loads(line) for line in stream]
            expected_counts = {"high": 16, "medium": 8, "low": 4}
            expected = next(
                n for g, n in expected_counts.items() if f"_{g}_" in entry["request_id"]
            )
            for batch in batches:
                ids = batch["forget_image_ids"]
                if len(ids) != expected or len(set(ids)) != expected:
                    raise ValueError("Wrong distinct image count or duplicated originals")
                if batch["directed_positive_pairs"] != expected * (expected - 1):
                    raise ValueError("Positive pair accounting mismatch")
                if entry["method"] != "RL" and batch["retain_image_ids"]:
                    raise ValueError("Unexpected retained training image optimization")
                key = (entry["request_id"], batch["step"])
                pair = (ids, batch["forget_view_ids"])
                if key in paired_batches and pair != paired_batches[key]:
                    raise ValueError("Unpaired forget batch/image augmentations")
                paired_batches[key] = pair
        evaluations = []
        for path in (ROOT / "Runs/base_evaluation").glob("*/summary.json"):
            row = read_json(path)
            if (
                row["release_sha256"] == release_hash
                and row["request_id"] == entry["request_id"]
                and row["method"] == entry["method"]
            ):
                evaluations.append((path, row))
        if len(evaluations) != 1:
            raise ValueError("Need one sealed test endpoint per method/request")
        path, test = evaluations[0]
        row = {
            "request_id": entry["request_id"],
            "method": entry["method"],
            "steps": entry["steps"],
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "training_run": entry["source_run"],
            "test_run": str(path.parent.relative_to(ROOT)),
        }
        row.update(
            {
                f"{scope}_{k}": v
                for scope in ("forgotten", "retained", "all")
                for k, v in test["subsets"][scope].items()
                if not k.startswith("head_ce")
            }
        )
        for delta in test["subsets"]["group_deltas"]:
            deltas.append({"request_id": entry["request_id"], "method": entry["method"], **delta})
            if delta["scope"] == "retained" and delta["group"] == "all":
                row["retained_delta_map"] = delta["delta_map"]
                row["retained_delta_rank1"] = delta["delta_rank1"]
        endpoints.append(row)
        profile = {
            k: summary[k]
            for k in (
                "method",
                "request_id",
                "steps",
                "update_seconds",
                "data_seconds",
                "evaluation_seconds",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            )
        }
        profile["wall_seconds"] = read_json(source / "metadata.json")["wall_seconds"]
        for scope in ["forget", "retain"]:
            access = summary[f"{scope}_access"]
            profile[f"{scope}_unique_images"] = (
                0 if access is None else access["decoded_unique_images"]
            )
            profile[f"{scope}_cpu_cache_bytes"] = 0 if access is None else access["cpu_cache_bytes"]
            profile[f"{scope}_views"] = 0 if access is None else access["tensor_accesses"]
        profiles.append(profile)
        diagnostic = geometry(source / f"validation_{summary['steps']:06d}")
        if (
            diagnostic["independent_rank1_max_abs_diff"]
            or diagnostic["independent_ap_max_abs_diff"] > 1e-6
        ):
            raise ValueError("Independent NumPy retrieval differs from exported metrics")
        diagnostics.append(
            {"request_id": entry["request_id"], "method": entry["method"], **diagnostic}
        )
        completed.append({**entry, "test_run": str(path.parent.relative_to(ROOT))})
    average = []
    numeric = [
        "forgotten_rank1",
        "forgotten_map",
        "forgotten_head_accuracy",
        "forgotten_compactness",
        "retained_rank1",
        "retained_map",
        "retained_delta_map",
        "retained_head_accuracy",
    ]
    for method in METHODS:
        selected = [r for r in endpoints if r["method"] == method]
        average.append(
            {
                "method": method,
                "requests": len(selected),
                **{k: float(np.mean([r[k] for r in selected])) for k in numeric},
            }
        )
    with Run(
        "phase03_analysis",
        {"classification": "base_adaptation", "release_sha256": release_hash},
        "base_analysis",
    ) as run:
        write_csv(run.path / "tables/validation_trajectories.csv", trajectory)
        write_csv(run.path / "tables/test_endpoints.csv", endpoints)
        write_csv(run.path / "tables/test_descriptive_means.csv", average)
        write_csv(run.path / "tables/test_group_deltas.csv", deltas)
        write_csv(run.path / "tables/runtime_and_access.csv", profiles)
        write_csv(run.path / "tables/validation_geometry_diagnostics.csv", diagnostics)
        write_csv(run.path / "tables/optimization_trajectories.csv", updates_all)
        apply_theme()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, method in zip(axes, ["Disp", "HardDisp"], strict=True):
            for g, request in enumerate(config["requests"]):
                selected = [
                    r for r in updates_all if r["method"] == method and r["request_id"] == request
                ]
                ax.plot(
                    [int(r["step"]) for r in selected],
                    [float(r["loss"]) for r in selected],
                    color=THEME["series"][g],
                    linestyle=LINESTYLES[g],
                    label=request,
                    linewidth=1,
                )
            ax.set_title(f"{method}: measured optimization loss")
            ax.set_xlabel("Optimizer updates")
            ax.set_ylabel("Normalized positive-pair hinge loss")
            ax.set_xscale("symlog", linthresh=5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncols=3)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        save_figure(fig, run.path / "plots/optimization_losses")
        plots(run.path, trajectory, endpoints)
        report = {
            "classification": "base_adaptation",
            "phase": 3,
            "completed_runs": completed,
            "descriptive_means": average,
            "independent_target_requests": 3,
            "original_seeds_used": [42],
            "updates": sum(p["steps"] for p in profiles),
            "optimization_seconds": sum(p["update_seconds"] for p in profiles),
            "data_seconds": sum(p["data_seconds"] for p in profiles),
            "validation_seconds": sum(p["evaluation_seconds"] for p in profiles),
            "main_wall_seconds": sum(p["wall_seconds"] for p in profiles),
            "peak_reserved_bytes": max(p["peak_reserved_bytes"] for p in profiles),
            "fidelity_limitation": "different model/pretraining/preprocessing/CosFace/splits/K1/gallery; no author numeric reproduction",
            "test_selection": "all source endpoints frozen before test; no checkpoint or test-driven selection",
        }
        write_json(run.path / "summary.json", report)
        table = "| Method | Forgotten mAP | Forgotten R1 | Head accuracy | Compactness | Retained mAP | Retained delta |\n|---|---:|---:|---:|---:|---:|---:|\n"
        for r in average:
            table += f"|{r['method']}|{r['forgotten_map']:.4f}|{r['forgotten_rank1']:.4f}|{r['forgotten_head_accuracy']:.4f}|{r['forgotten_compactness']:.4f}|{r['retained_map']:.4f}|{r['retained_delta_map']:+.4f}|\n"
        evidence = str(run.path.relative_to(ROOT)).replace("\\", "/")
        write_json(
            ROOT / "Project_Guides/phase03_results.json", {"analysis_run": evidence, **report}
        )
        (run.path / "tables/report_table.md").write_text(table, encoding="utf-8")
        print("ANALYSIS:", run.path, flush=True)
        print(table, flush=True)


if __name__ == "__main__":
    main()
