"""Build machine-generated Phase5 tables from run summaries and apply the saved pass rules."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from face_unlearning.artifacts import Run, write_json
from face_unlearning.data_protocol import csv_bytes
from face_unlearning.paths import ROOT
from face_unlearning.unlearn_base import read_json

PLAN = ROOT / "Project_Guides/phase05_run_plan.json"
TOLERANCE = {"forgotten_map": 0.05, "forgotten_rank1": 0.25, "forgotten_compactness": 0.10}


def reference_rows():
    runs = sorted((ROOT / "Runs/contribution_pilot").glob("*phase5_reference_views*/tables"))
    if not runs:
        raise FileNotFoundError("Reference views are missing")
    with (runs[-1] / "reference_views.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream)), str(runs[-1].parent.relative_to(ROOT))


def collect():
    table = []
    for path in sorted((ROOT / "Runs/contribution_pilot").glob("*/summary.json")):
        summary = read_json(path)
        if not summary.get("entry_key") or not summary.get("training_complete"):
            continue
        if read_json(path.parent / "metadata.json")["status"] != "completed":
            continue
        entry = summary["entry"]
        validation = summary["validation"]
        extended = summary["extended"]
        anchors = entry.get("anchors", {"source": "none"})
        row = {
            "run": str(path.parent.relative_to(ROOT)),
            "stage": entry["stage"],
            "arm": entry["arm"],
            "request_id": entry["request_id"],
            "bundle": entry.get("overrides", {}).get("rotation_name", "base"),
            "protocol": entry["protocol"],
            "gamma": entry["gamma"],
            "anchor_source": anchors["source"],
            "anchor_selector": anchors.get("selector", ""),
            "anchor_loss": anchors.get("loss", ""),
            "anchor_count": summary["retained_access"] + summary["proxy_access"],
            "retained_access": summary["retained_access"],
            "proxy_access": summary["proxy_access"],
            "forget_access": summary["forget_access"],
            "n_forget_images": summary["n_forget_images"],
            "margin_used": summary["margin_used"],
            "zero_loss_logged_steps": summary["zero_loss_logged_steps"],
            "actual_updates": summary["actual_post_pilot_updates"],
            "first_zero_loss_step": summary["first_zero_loss_step"],
            "last20_forget_loss": summary["last20_forget_loss"],
            "last20_gradient_norm": summary["last20_gradient_norm"],
            "forgotten_map": validation["forgotten_map"],
            "forgotten_rank1": validation["forgotten_rank1"],
            "forgotten_compactness": validation["forgotten_compactness"],
            "retained_map": validation["retained_map"],
            "retained_rank1": validation["retained_rank1"],
            "centered_forgotten_map": validation["centered_forgotten_map"],
            "centered_forgotten_rank1": validation["centered_forgotten_rank1"],
            "centered_retained_map": validation["centered_retained_map"],
            "centered_forgotten_compactness": validation["centered_forgotten_compactness"],
            "cached_forgotten_map": validation["cached_forgotten_map"],
            "cached_retained_map": validation["cached_retained_map"],
            "ext_forgotten_queries": extended["forgotten_queries"],
            "ext_forgotten_map": extended["raw"]["forgotten"]["map"],
            "ext_forgotten_rank1": extended["raw"]["forgotten"]["rank1"],
            "ext_retained_map": extended["raw"]["retained"]["map"],
            "ext_centered_forgotten_map": extended["centered"]["forgotten"]["map"],
            "ext_centered_forgotten_rank1": extended["centered"]["forgotten"]["rank1"],
            "ext_centered_retained_map": extended["centered"]["retained"]["map"],
            "ext_unseen_map": extended["raw"]["unseen_utility"]["map"],
            "ext_centered_unseen_map": extended["centered"]["unseen_utility"]["map"],
            "ext_retained_high_map": extended["raw"].get("retained_high", {}).get("map", ""),
            "ext_retained_medium_map": extended["raw"].get("retained_medium", {}).get("map", ""),
            "ext_retained_low_map": extended["raw"].get("retained_low", {}).get("map", ""),
            "update_seconds": summary["update_seconds"],
            "peak_reserved_bytes": summary["peak_reserved_bytes"],
        }
        table.append(row)
    return table


def stage_a(table, reference):
    plan = read_json(PLAN)["stages"]["A"]
    rows = [r for r in table if r["stage"] == "A"]
    base = {r["request_id"]: r for r in rows if r["arm"] == "base"}
    original = {r["request_id"]: r for r in reference if r["method"] == "original"}
    contrasts = []
    for row in rows:
        reference_row = base.get(row["request_id"])
        if reference_row is None or row["arm"] == "base":
            continue
        contrasts.append(
            {
                "request_id": row["request_id"],
                "arm": row["arm"],
                "n": row["n_forget_images"],
                "margin_used": row["margin_used"],
                "zero_loss_steps": row["zero_loss_logged_steps"],
                "last20_gradient_norm": row["last20_gradient_norm"],
                "ext_queries": row["ext_forgotten_queries"],
                "original_ext_forgotten_map": float(
                    original[row["request_id"]]["ext_raw_forgotten_map"]
                ),
                "base_ext_forgotten_map": reference_row["ext_forgotten_map"],
                "arm_ext_forgotten_map": row["ext_forgotten_map"],
                "delta_ext_forgotten_map": row["ext_forgotten_map"]
                - reference_row["ext_forgotten_map"],
                "base_ext_centered_forgotten_map": reference_row["ext_centered_forgotten_map"],
                "arm_ext_centered_forgotten_map": row["ext_centered_forgotten_map"],
                "delta_ext_centered_forgotten_map": row["ext_centered_forgotten_map"]
                - reference_row["ext_centered_forgotten_map"],
                "delta_4query_forgotten_map": row["forgotten_map"] - reference_row["forgotten_map"],
                "delta_4query_centered_forgotten_map": row["centered_forgotten_map"]
                - reference_row["centered_forgotten_map"],
                "delta_retained_map": row["retained_map"] - reference_row["retained_map"],
                "delta_ext_retained_map": row["ext_retained_map"] - reference_row["ext_retained_map"],
                "delta_ext_unseen_map": row["ext_unseen_map"] - reference_row["ext_unseen_map"],
            }
        )

    def passes(contrast):
        return (
            contrast["delta_ext_forgotten_map"] <= -0.05
            and contrast["delta_ext_centered_forgotten_map"] <= -0.05
            and contrast["delta_retained_map"] >= -0.01
        )

    decisions = []
    arms = sorted({c["arm"] for c in contrasts})
    for arm in arms:
        low = [c for c in contrasts if c["arm"] == arm and c["request_id"].startswith("K1_low")]
        others = [
            c
            for c in contrasts
            if c["arm"] == arm
            and not c["request_id"].startswith("K1_low")
            and (c["margin_used"] != 0.2)
        ]
        low_pass = [passes(c) for c in low]
        regression = [c["delta_retained_map"] >= -0.01 for c in others]
        decisions.append(
            {
                "arm": arm,
                "low_requests": len(low),
                "low_requests_passing": sum(low_pass),
                "no_regression_checks": len(others),
                "no_regression_passing": sum(regression),
                "verdict": "pass"
                if len(low) == 2 and all(low_pass) and all(regression)
                else "inconclusive"
                if any(low_pass)
                else "fail",
            }
        )
    return contrasts, decisions, plan["pass_rule"]


def phase4_endpoints():
    path = ROOT / "Runs/budget_analysis/20261023T150939381041Z_phase04_final_f2873e/tables"
    with (path / "all_validation_endpoints.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def anchor_candidates(table, reference):
    """Unified candidate rows: new Phase5 runs plus reused Phase4 shared-pilot endpoints."""
    candidates = []
    views = {r["run"]: r for r in reference if r["run"] != "ORIGINAL"}
    for row in phase4_endpoints():
        if row["protocol"] != "shared_pilot" or row["method"] not in {"no_repair", "uniform"}:
            continue
        view = views[row["run"]]
        budget = int(row["budget"])
        candidates.append(
            {
                "request_id": row["request_id"],
                "family": row["method"] if budget else "no_repair",
                "anchor_count": budget,
                "gamma": float(row["gamma"]),
                "run": row["run"],
                "forgotten_map": float(row["forgotten_map"]),
                "forgotten_rank1": float(row["forgotten_rank1"]),
                "forgotten_compactness": float(row["forgotten_compactness"]),
                "retained_map": float(row["retained_map"]),
                "centered_forgotten_map": float(view["centered_forgotten_map"]),
                "centered_retained_map": float(view["centered_retained_map"]),
                "ext_forgotten_map": float(view["ext_raw_forgotten_map"]),
                "ext_centered_forgotten_map": float(view["ext_centered_forgotten_map"]),
                "ext_retained_map": float(view["ext_raw_retained_map"]),
                "ext_centered_retained_map": float(view["ext_centered_retained_map"]),
                "ext_unseen_map": float(view["ext_raw_unseen_map"]),
                "source": "phase4",
            }
        )
    for row in table:
        if row["stage"] not in {"B", "C"} and row["arm"] != "regression_uniform_b3":
            continue
        if row["arm"] == "regression_uniform_b3":
            continue
        if row["anchor_source"] == "proxy":
            family = f"proxy_{row['anchor_loss']}"
        elif row["anchor_loss"] == "mean":
            family = "retained_mean"
        else:
            family = row["anchor_selector"]
        candidates.append(
            {
                "request_id": row["request_id"],
                "family": family,
                "anchor_count": row["anchor_count"],
                "gamma": row["gamma"],
                "run": row["run"],
                "forgotten_map": row["forgotten_map"],
                "forgotten_rank1": row["forgotten_rank1"],
                "forgotten_compactness": row["forgotten_compactness"],
                "retained_map": row["retained_map"],
                "centered_forgotten_map": row["centered_forgotten_map"],
                "centered_retained_map": row["centered_retained_map"],
                "ext_forgotten_map": row["ext_forgotten_map"],
                "ext_centered_forgotten_map": row["ext_centered_forgotten_map"],
                "ext_retained_map": row["ext_retained_map"],
                "ext_centered_retained_map": row["ext_centered_retained_map"],
                "ext_unseen_map": row["ext_unseen_map"],
                "source": "phase5",
            }
        )
    return candidates


def feasible(row, reference, prefix=""):
    return (
        row[f"{prefix}forgotten_map"] <= reference[f"{prefix}forgotten_map"] + 0.05
        and row["forgotten_rank1"] <= reference["forgotten_rank1"] + 0.25
        and row["forgotten_compactness"] <= reference["forgotten_compactness"] + 0.10
    )


def matched(a, b):
    return (
        abs(a["forgotten_map"] - b["forgotten_map"]) <= 0.05
        and abs(a["forgotten_rank1"] - b["forgotten_rank1"]) <= 0.25
        and abs(a["forgotten_compactness"] - b["forgotten_compactness"]) <= 0.10
    )


def select_cells(candidates):
    """Highest retained mAP among feasible gammas per request, family and anchor count."""
    references = {c["request_id"]: c for c in candidates if c["family"] == "no_repair"}
    cells = defaultdict(list)
    for row in candidates:
        if row["family"] != "no_repair":
            row["feasible"] = feasible(row, references[row["request_id"]])
            cells[(row["request_id"], row["family"], row["anchor_count"])].append(row)
    selected = []
    for key, rows in sorted(cells.items(), key=str):
        options = [r for r in rows if r["feasible"]]
        pick = max(options, key=lambda r: (r["retained_map"], -r["gamma"])) if options else None
        selected.append(
            {
                "request_id": key[0],
                "family": key[1],
                "anchor_count": key[2],
                "candidates": len(rows),
                "feasible_candidates": len(options),
                "selected_gamma": None if pick is None else pick["gamma"],
                **{
                    field: None if pick is None else pick[field]
                    for field in (
                        "forgotten_map",
                        "forgotten_rank1",
                        "forgotten_compactness",
                        "retained_map",
                        "centered_forgotten_map",
                        "centered_retained_map",
                        "ext_forgotten_map",
                        "ext_centered_forgotten_map",
                        "ext_retained_map",
                        "ext_centered_retained_map",
                        "ext_unseen_map",
                        "run",
                    )
                },
            }
        )
    return selected, references


def covered_uncovered(selected, references, groups):
    """Within one run: retrieval and drift change for identities with and without an anchor."""
    rows = []
    for cell in selected:
        if cell["run"] is None or cell["family"] not in {"random_cover", "stratified_cover"}:
            continue
        run = ROOT / cell["run"]
        allocation = {
            r["identity"]: int(r["selected_images"])
            for r in csv.DictReader((run / "tables/allocations.csv").open(encoding="utf-8"))
        }
        reference = ROOT / references[cell["request_id"]]["run"]

        def per_identity(path):
            with (path / "validation_000500/per_identity.csv").open(encoding="utf-8") as stream:
                return {r["identity"]: float(r["map"]) for r in csv.DictReader(stream)}

        ours, base = per_identity(run), per_identity(reference)
        for label, keep in (("covered", True), ("uncovered", False)):
            values = [
                ours[i] - base[i]
                for i, count in allocation.items()
                if (count > 0) == keep and i in ours
            ]
            if not values:
                continue
            rng = np.random.default_rng(3)
            sample = np.array(values)
            boots = [
                sample[rng.integers(0, len(sample), len(sample))].mean() for _ in range(2000)
            ]
            rows.append(
                {
                    "request_id": cell["request_id"],
                    "family": cell["family"],
                    "anchor_count": cell["anchor_count"],
                    "gamma": cell["selected_gamma"],
                    "identities": label,
                    "count": len(values),
                    "mean_retained_map_change_vs_no_repair": float(sample.mean()),
                    "low": float(np.percentile(boots, 2.5)),
                    "high": float(np.percentile(boots, 97.5)),
                }
            )
    return rows


def stage_b(table, reference):
    candidates = anchor_candidates(table, reference)
    selected, references = select_cells(candidates)
    contrasts = []
    for cell in selected:
        anchor = next(
            (
                c
                for c in selected
                if c["request_id"] == cell["request_id"]
                and c["family"] == "uniform"
                and c["anchor_count"] == 297
            ),
            None,
        )
        no_repair = references[cell["request_id"]]
        row = {k: cell[k] for k in ("request_id", "family", "anchor_count", "selected_gamma")}
        if cell["run"] is None or anchor is None or anchor["run"] is None:
            row.update(status="no feasible candidate")
            contrasts.append(row)
            continue
        row.update(
            status="ok",
            retained_map=cell["retained_map"],
            forgotten_map=cell["forgotten_map"],
            gain_vs_no_repair=cell["retained_map"] - no_repair["retained_map"],
            gain_ext_vs_no_repair=cell["ext_retained_map"] - no_repair["ext_retained_map"],
            gap_to_B297=cell["retained_map"] - anchor["retained_map"],
            ext_gap_to_B297=cell["ext_retained_map"] - anchor["ext_retained_map"],
            forgotten_gap_to_B297=cell["forgotten_map"] - anchor["forgotten_map"],
            matched_to_B297=matched(cell, anchor),
            within_margin=cell["retained_map"] >= anchor["retained_map"] - 0.01,
            centered_forgotten_gap_to_B297=cell["centered_forgotten_map"]
            - anchor["centered_forgotten_map"],
            ext_centered_forgotten_gap_to_B297=cell["ext_centered_forgotten_map"]
            - anchor["ext_centered_forgotten_map"],
            unseen_gap_to_B297=cell["ext_unseen_map"] - anchor["ext_unseen_map"],
        )
        contrasts.append(row)
    return candidates, selected, contrasts, references


def decide_b(contrasts):
    """Saved H_B rule: some B <= 99 is feasible, matched to B297 and within 0.01 on two of three."""
    requests = []
    for request_id in sorted({c["request_id"] for c in contrasts}):
        cells = [
            c
            for c in contrasts
            if c["request_id"] == request_id
            and c["family"] in {"random_cover", "stratified_cover"}
            and c["anchor_count"] <= 99
        ]
        passing = [
            c["anchor_count"]
            for c in cells
            if c["status"] == "ok" and c["matched_to_B297"] and c["within_margin"]
        ]
        requests.append(
            {
                "request_id": request_id,
                "cells": len(cells),
                "feasible_cells": sum(c["status"] == "ok" for c in cells),
                "passing_counts": sorted(set(passing)),
                "smallest_passing": min(passing) if passing else None,
            }
        )
    passing = [r["smallest_passing"] for r in requests if r["smallest_passing"] is not None]
    verdict = {
        "requests": len(requests),
        "requests_passing": len(passing),
        "h_b_pass": len(passing) >= 2,
        "strong": sum(value <= 25 for value in passing) >= 2,
    }
    return requests, verdict


def decide_c(selected, references, family="proxy_mse"):
    """Saved H_C rule, per request and proxy count, against real anchors of equal count."""
    real = {
        (c["request_id"], c["anchor_count"]): c
        for c in selected
        if c["family"] == "random_cover" and c["run"] is not None
    }
    cells = []
    for cell in selected:
        if cell["family"] != family:
            continue
        row = {
            "request_id": cell["request_id"],
            "family": family,
            "anchor_count": cell["anchor_count"],
            "selected_gamma": cell["selected_gamma"],
            "feasible": cell["run"] is not None,
            "real_available": False,
            "matched": False,
            "within_margin": False,
            "above_no_repair": False,
        }
        other = real.get((cell["request_id"], cell["anchor_count"]))
        if cell["run"] is not None:
            no_repair = references[cell["request_id"]]
            row.update(
                retained_map=cell["retained_map"],
                ext_retained_map=cell["ext_retained_map"],
                gain_vs_no_repair=cell["retained_map"] - no_repair["retained_map"],
                gain_ext_vs_no_repair=cell["ext_retained_map"] - no_repair["ext_retained_map"],
                above_no_repair=cell["retained_map"] >= no_repair["retained_map"] + 0.01,
            )
            if other is not None:
                row.update(
                    real_available=True,
                    real_retained_map=other["retained_map"],
                    gap_to_real=cell["retained_map"] - other["retained_map"],
                    ext_gap_to_real=cell["ext_retained_map"] - other["ext_retained_map"],
                    forgotten_gap_to_real=cell["forgotten_map"] - other["forgotten_map"],
                    matched=matched(cell, other),
                    within_margin=cell["retained_map"] >= other["retained_map"] - 0.01,
                )
        row["passes"] = bool(
            row["feasible"]
            and row["real_available"]
            and row["matched"]
            and row["within_margin"]
            and row["above_no_repair"]
        )
        cells.append(row)
    passing = sorted({c["request_id"] for c in cells if c["passes"]})
    return cells, {
        "family": family,
        "requests_seen": len({c["request_id"] for c in cells}),
        "requests_passing": passing,
        "passes_rule": len(passing) >= 2,
    }


F_REQUESTS = ("K1_high_01", "K1_medium_01", "K1_low_01")
F_SURVIVORS = ("proxy_mse_P25", "random_cover_B25")
F_ARMS = (*F_SURVIVORS, "damage_count_B3R", "lu_weighted_B3R", "uniform_B3R_no_pilot")
F_FIELDS = (
    "forgotten_map",
    "forgotten_rank1",
    "forgotten_compactness",
    "centered_forgotten_map",
    "ext_forgotten_map",
    "ext_centered_forgotten_map",
    "retained_map",
    "centered_retained_map",
    "ext_retained_map",
    "ext_unseen_map",
    "retained_access",
    "proxy_access",
)


def stage_f(table):
    """Carry-over test on rep 01 at gammas fixed from rep 00, plus exploratory augmentation arms."""
    arms = {}
    for row in table:
        if row["request_id"] not in F_REQUESTS:
            continue
        if row["stage"] == "F" or (
            row["stage"] == "D" and row["request_id"] == "K1_medium_01"
        ):
            arms[(row["request_id"], row["arm"])] = row
    rows = []
    for request_id in F_REQUESTS:
        no_repair = arms[(request_id, "no_repair")]
        uniform = arms[(request_id, "uniform_B3R")]
        for arm in ("no_repair", "uniform_B3R", *F_ARMS):
            current = arms.get((request_id, arm))
            if current is None:
                continue
            is_feasible = feasible(current, no_repair)
            is_matched = matched(current, uniform)
            gain = current["retained_map"] - no_repair["retained_map"]
            within = current["retained_map"] >= uniform["retained_map"] - 0.01
            rows.append(
                {
                    "request_id": request_id,
                    "arm": arm,
                    "gamma": current["gamma"],
                    "feasible": is_feasible,
                    "matched_to_uniform": is_matched,
                    "gain_vs_no_repair": gain,
                    "gain_ext_vs_no_repair": current["ext_retained_map"] - no_repair["ext_retained_map"],
                    "gap_to_uniform": current["retained_map"] - uniform["retained_map"],
                    "ext_gap_to_uniform": current["ext_retained_map"] - uniform["ext_retained_map"],
                    "survives": is_feasible and is_matched and gain >= 0.01 and within,
                    **{field: current[field] for field in F_FIELDS},
                    "run": current["run"],
                }
            )
    survivors = {
        arm: sorted(r["request_id"] for r in rows if r["arm"] == arm and r["survives"])
        for arm in (*F_SURVIVORS, "damage_count_B3R")
    }
    exploratory = []
    base = {r["request_id"]: r for r in table if r["stage"] == "A" and r["arm"] == "base"}
    for row in table:
        if row["stage"] != "F" or not row["arm"].startswith("exploratory_"):
            continue
        reference = base[row["request_id"]]
        delta_raw = row["ext_forgotten_map"] - reference["ext_forgotten_map"]
        delta_centered = row["ext_centered_forgotten_map"] - reference["ext_centered_forgotten_map"]
        delta_retained = row["retained_map"] - reference["retained_map"]
        exploratory.append(
            {
                "request_id": row["request_id"],
                "arm": row["arm"],
                "gamma": row["gamma"],
                "delta_ext_forgotten_map": delta_raw,
                "delta_ext_centered_forgotten_map": delta_centered,
                "delta_retained_map": delta_retained,
                "delta_ext_retained_map": row["ext_retained_map"] - reference["ext_retained_map"],
                "delta_4query_forgotten_map": row["forgotten_map"] - reference["forgotten_map"],
                "lead": delta_raw <= -0.05 and delta_centered <= -0.05 and delta_retained >= 0,
                "run": row["run"],
            }
        )
    verdict = {
        "requests_surviving": survivors,
        "survives_rule": {arm: len(values) >= 2 for arm, values in survivors.items()},
        "exploratory_note": "Post hoc and not eligible for a gate",
    }
    return rows, exploratory, verdict


D_GAMMA = {"K1_high_00": 1.0, "K1_medium_00": 0.1, "K1_low_00": 0.01, "K1_medium_01": 0.1}


def allocator_runs(table):
    """Every B-multiple arm per request: Phase4 endpoints plus Stage D runs."""
    arms = {}
    for row in phase4_endpoints():
        if row["protocol"] != "shared_pilot" or row["method"] == "full_retain":
            continue
        if row["method"] != "no_repair" and float(row["gamma"]) != D_GAMMA[row["request_id"]]:
            continue
        key = (row["request_id"], row["method"], int(row["budget_multiple"]))
        arms[key] = {
            "run": row["run"],
            "forgotten_map": float(row["forgotten_map"]),
            "forgotten_rank1": float(row["forgotten_rank1"]),
            "forgotten_compactness": float(row["forgotten_compactness"]),
            "retained_map": float(row["retained_map"]),
        }
    for row in table:
        if row["stage"] != "D":
            continue
        if row["arm"] == "no_repair":
            key = (row["request_id"], "no_repair", 3)
        else:
            name, multiple = row["arm"].rsplit("_B", 1)
            key = (row["request_id"], name, int(multiple.removesuffix("R")))
        arms[key] = {
            "run": row["run"],
            "forgotten_map": row["forgotten_map"],
            "forgotten_rank1": row["forgotten_rank1"],
            "forgotten_compactness": row["forgotten_compactness"],
            "retained_map": row["retained_map"],
        }
    return arms


def per_identity_map(run, step=500):
    path = ROOT / run / f"validation_{step:06d}/per_identity.csv"
    with path.open(encoding="utf-8") as stream:
        return {r["identity"]: float(r["map"]) for r in csv.DictReader(stream)}


def paired_interval(left, right, exclude, seed=4, resamples=2000):
    identities = sorted((set(left) & set(right)) - exclude)
    differences = np.array([right[i] - left[i] for i in identities])
    rng = np.random.default_rng(seed)
    boots = [
        differences[rng.integers(0, len(differences), len(differences))].mean()
        for _ in range(resamples)
    ]
    return float(differences.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def spearman_interval(x, y, seed=5, resamples=2000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        pick = rng.integers(0, len(x), len(x))
        if np.ptp(x[pick]) and np.ptp(y[pick]):
            values.append(spearmanr(x[pick], y[pick]).statistic)
    return (
        float(spearmanr(x, y).statistic),
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def stage_d(table):
    arms = allocator_runs(table)
    bundle = ROOT / "Data/manifests/celeba100_5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac"
    requests = {r["request_id"]: r for r in read_json(bundle / "requests.json")}
    groups = {r["identity"]: r["group"] for r in csv.DictReader((bundle / "groups.csv").open(encoding="utf-8"))}
    comparisons = []
    for (request_id, method, multiple), arm in sorted(arms.items()):
        if method in {"no_repair", "count_only", "uniform", "random", "lu_weighted"}:
            continue
        target = set(requests[request_id]["forgotten_identities"])
        mine = per_identity_map(arm["run"])
        for reference in ("count_only", "shuffled_damage", "uniform", "random"):
            other = arms.get((request_id, reference, multiple))
            if other is None or reference == method:
                continue
            mean, low, high = paired_interval(per_identity_map(other["run"]), mine, target)
            comparisons.append(
                {
                    "request_id": request_id,
                    "budget_multiple": multiple,
                    "method": method,
                    "reference": reference,
                    "retained_map": arm["retained_map"],
                    "reference_retained_map": other["retained_map"],
                    "gain": arm["retained_map"] - other["retained_map"],
                    "paired_mean": mean,
                    "paired_low": low,
                    "paired_high": high,
                    "forgotten_map": arm["forgotten_map"],
                    "reference_forgotten_map": other["forgotten_map"],
                    "matched": matched(arm, other),
                }
            )
    b3 = [r for r in comparisons if r["budget_multiple"] == 3 and r["method"] == "damage_count"]
    verdict_rows = []
    for request_id in sorted({r["request_id"] for r in b3}):
        rows = {r["reference"]: r for r in b3 if r["request_id"] == request_id}
        wins = all(
            rows[k]["matched"] and rows[k]["gain"] >= 0.005 for k in ("count_only", "shuffled_damage")
        )
        excludes_zero = all(rows[k]["paired_low"] > 0 for k in ("count_only", "shuffled_damage"))
        verdict_rows.append(
            {"request_id": request_id, "wins_both": wins, "interval_excludes_zero": excludes_zero}
        )
    # Proxy validity, per identity, with scores taken from each request's damage_count run.
    scores, validity = [], []
    for request_id in sorted({r["request_id"] for r in b3}):
        run = arms[(request_id, "damage_count", 3)]["run"]
        reference = arms.get((request_id, "no_repair", 3))
        if reference is None:
            continue
        with (ROOT / run / "tables/probe_scores.csv").open(encoding="utf-8") as stream:
            probe = {r["identity"]: r for r in csv.DictReader(stream)}
        pilot_dir = read_json(ROOT / run / "resolved_config.json")["pilot_run"]
        ap0 = per_identity_map(pilot_dir, 0)
        ap20 = per_identity_map(reference["run"], 20)
        ap500 = per_identity_map(reference["run"])
        for identity, values in probe.items():
            scores.append(
                {
                    "request_id": request_id,
                    "identity": identity,
                    "group": groups[identity],
                    "n": {"high": 16, "medium": 8, "low": 4}[groups[identity]],
                    "ce_signed": float(values["ce_signed"]),
                    "drift": float(values["drift"]),
                    "head_cosine": float(values["head_cosine_signed"]),
                    "probe_target_cosine": float(values["probe_target_cosine_signed"]),
                    "ce_before": float(values["ce_before"]),
                    "ap0": ap0[identity],
                    "damage_500": ap0[identity] - ap500[identity],
                    "damage_20": ap0[identity] - ap20[identity],
                }
            )
    for scope in ("all", "high", "medium", "low"):
        chosen = [r for r in scores if scope == "all" or r["group"] == scope]
        for predictor in ("ce_signed", "drift", "head_cosine", "probe_target_cosine", "ce_before", "n", "ap0"):
            if predictor == "n" and scope != "all":
                continue
            rho, low, high = spearman_interval([r[predictor] for r in chosen], [r["damage_500"] for r in chosen])
            validity.append(
                {
                    "scope": scope,
                    "predictor": predictor,
                    "observations": len(chosen),
                    "spearman_with_damage_500": rho,
                    "low": low,
                    "high": high,
                }
            )
    ce_groups = [
        r for r in validity if r["predictor"] == "ce_signed" and r["scope"] != "all"
    ]
    verdict = {
        "requests_winning_both": sum(r["wins_both"] for r in verdict_rows),
        "requests_interval_excluding_zero": sum(r["interval_excludes_zero"] for r in verdict_rows),
        "b3r_requests": len(verdict_rows),
        "ce_groups_meeting_validity": sum(
            r["spearman_with_damage_500"] is not None and r["spearman_with_damage_500"] >= 0.3
            for r in ce_groups
        ),
    }
    verdict["h_d_pass"] = (
        verdict["requests_winning_both"] >= 3
        and verdict["requests_interval_excluding_zero"] >= 2
        and verdict["ce_groups_meeting_validity"] >= 2
    )
    return comparisons, verdict_rows, scores, validity, verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    with Run(f"phase5_analysis_{args.stage}", {"stage": args.stage}, "contribution_analysis") as run:
        table = collect()
        reference, reference_run = reference_rows()
        (run.path / "tables/all_runs.csv").write_bytes(csv_bytes(table, list(table[0])))
        result = {"stage": args.stage, "reference_run": reference_run, "runs_seen": len(table)}
        if args.stage == "A":
            contrasts, decisions, rule = stage_a(table, reference)
            (run.path / "tables/stage_a_contrasts.csv").write_bytes(
                csv_bytes(contrasts, list(contrasts[0]))
            )
            (run.path / "tables/stage_a_decisions.csv").write_bytes(
                csv_bytes(decisions, list(decisions[0]))
            )
            result.update(pass_rule=rule, decisions=decisions)
        if args.stage in {"B", "C"}:
            candidates, selected, contrasts, references = stage_b(table, reference)
            groups = {
                r["identity"]: r["group"]
                for r in csv.DictReader(
                    (
                        ROOT
                        / "Data/manifests/celeba100_5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac/groups.csv"
                    ).open(encoding="utf-8")
                )
            }
            coverage = covered_uncovered(selected, references, groups)
            for name, rows in (
                ("anchor_candidates", candidates),
                ("anchor_selected", selected),
                ("anchor_contrasts", contrasts),
                ("covered_uncovered", coverage),
            ):
                if rows:
                    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
                    (run.path / f"tables/{name}.csv").write_bytes(csv_bytes(rows, fields))
            b_requests, b_verdict = decide_b(contrasts)
            (run.path / "tables/stage_b_decisions.csv").write_bytes(
                csv_bytes(b_requests, list(b_requests[0]))
            )
            result.update(contrasts=contrasts, covered_uncovered=coverage, h_b=b_verdict)
            if args.stage == "C":
                proxy_cells, h_c = decide_c(selected, references)
                mean_cells, mean_only = decide_c(selected, references, "proxy_mean")
                retained_mean_cells, retained_mean = decide_c(selected, references, "retained_mean")
                rows = proxy_cells + mean_cells + retained_mean_cells
                fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
                (run.path / "tables/stage_c_decisions.csv").write_bytes(csv_bytes(rows, fields))
                result.update(
                    h_c=h_c, h_c_cells=proxy_cells, mean_only=mean_only, retained_mean=retained_mean
                )
        if args.stage == "D":
            comparisons, verdict_rows, scores, validity, verdict = stage_d(table)
            for name, rows in (
                ("allocator_comparisons", comparisons),
                ("allocator_requests", verdict_rows),
                ("proxy_scores", scores),
                ("proxy_validity", validity),
            ):
                (run.path / f"tables/{name}.csv").write_bytes(csv_bytes(rows, list(rows[0])))
            result.update(verdict=verdict, requests=verdict_rows)
        if args.stage == "F":
            rows, exploratory, verdict = stage_f(table)
            (run.path / "tables/stage_f_arms.csv").write_bytes(csv_bytes(rows, list(rows[0])))
            if exploratory:
                (run.path / "tables/stage_f_exploratory.csv").write_bytes(
                    csv_bytes(exploratory, list(exploratory[0]))
                )
            result.update(verdict=verdict, arms=rows, exploratory=exploratory)
        write_json(run.path / "summary.json", result)
        print(json.dumps(result, indent=2))
        print("ANALYSIS", run.path)


if __name__ == "__main__":
    main()
