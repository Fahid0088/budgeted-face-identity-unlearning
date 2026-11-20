"""Explain the Stage F verdict and size Phase6 from saved runs. No training, no test data.

Everything named post hoc here is a diagnostic. It was written after Stage F results and cannot
change a saved verdict.
"""

import json
import math
from collections import defaultdict

import numpy as np
from analyze_phase5 import F_REQUESTS, anchor_candidates, collect, feasible, reference_rows, stage_f
from scipy.stats import chi2, t

from face_unlearning.artifacts import Run, write_json
from face_unlearning.data_protocol import csv_bytes

STRATA = ("high", "medium", "low")
CARRIED_GAMMA = {
    "proxy_mse_P25": {"high": 1.0, "medium": 1.0, "low": 0.01},
    "random_cover_B25": {"high": 1.0, "medium": 0.1, "low": 0.01},
    "uniform_B3R": {"high": 1.0, "medium": 0.1, "low": 0.01},
}
CANDIDATE_KEY = {
    "proxy_mse_P25": ("proxy_mse", 25),
    "random_cover_B25": ("random_cover", 25),
    "uniform_B3R": ("uniform", 297),
}
RANK_TOLERANCE = 0.25
MAP_TOLERANCE = 0.05
COMPACT_TOLERANCE = 0.10
TARGET_GRID = (6, 9, 12, 18, 24, 36)


def extended_feasible(row, reference):
    """Post hoc: the saved tolerances, with mAP and Rank-1 read from the extended queries."""
    return (
        row["ext_forgotten_map"] <= reference["ext_forgotten_map"] + MAP_TOLERANCE
        and row["ext_forgotten_rank1"] <= reference["ext_forgotten_rank1"] + RANK_TOLERANCE
        and row["forgotten_compactness"] <= reference["forgotten_compactness"] + COMPACT_TOLERANCE
    )


def extended_matched(a, b):
    return (
        abs(a["ext_forgotten_map"] - b["ext_forgotten_map"]) <= MAP_TOLERANCE
        and abs(a["ext_forgotten_rank1"] - b["ext_forgotten_rank1"]) <= RANK_TOLERANCE
        and abs(a["forgotten_compactness"] - b["forgotten_compactness"]) <= COMPACT_TOLERANCE
    )


def carryover_decomposition(table, arms):
    """Which clause of the saved rule failed, and what the extended queries say about it."""
    runs = {r["run"]: r for r in table}
    no_repair = {r["request_id"]: r for r in arms if r["arm"] == "no_repair"}
    uniform = {r["request_id"]: r for r in arms if r["arm"] == "uniform_B3R"}
    rows = []
    for arm in arms:
        if arm["arm"] == "no_repair":
            continue
        request_id = arm["request_id"]
        reference, control = no_repair[request_id], uniform[request_id]
        current, base, peer = runs[arm["run"]], runs[reference["run"]], runs[control["run"]]
        rows.append(
            {
                "request_id": request_id,
                "arm": arm["arm"],
                "gamma": arm["gamma"],
                "delta_forgotten_map": arm["forgotten_map"] - reference["forgotten_map"],
                "delta_forgotten_rank1": arm["forgotten_rank1"] - reference["forgotten_rank1"],
                "delta_forgotten_compactness": arm["forgotten_compactness"]
                - reference["forgotten_compactness"],
                "delta_ext_forgotten_map": arm["ext_forgotten_map"] - reference["ext_forgotten_map"],
                "delta_ext_forgotten_rank1": current["ext_forgotten_rank1"]
                - base["ext_forgotten_rank1"],
                "delta_ext_centered_forgotten_map": arm["ext_centered_forgotten_map"]
                - reference["ext_centered_forgotten_map"],
                "saved_feasible": arm["feasible"],
                "saved_matched": arm["matched_to_uniform"],
                "gain": arm["gain_vs_no_repair"],
                "gap_to_uniform": arm["gap_to_uniform"],
                "gain_clause": arm["gain_vs_no_repair"] >= 0.01,
                "margin_clause": arm["gap_to_uniform"] >= -0.01,
                "saved_survives": arm["survives"],
                "posthoc_ext_feasible": extended_feasible(current, base),
                "posthoc_ext_matched": extended_matched(current, peer),
                "posthoc_ext_survives": extended_feasible(current, base)
                and extended_matched(current, peer)
                and arm["gain_vs_no_repair"] >= 0.01
                and arm["gap_to_uniform"] >= -0.01,
                "ext_forgotten_queries": current["ext_forgotten_queries"],
            }
        )
    return rows


def development_feasibility(candidates):
    """Post hoc: rep 00 feasibility under the saved 4-query rule and with extended mAP swapped in."""
    references = {c["request_id"]: c for c in candidates if c["family"] == "no_repair"}
    rows = []
    for row in candidates:
        if row["family"] not in {"random_cover", "proxy_mse", "uniform"}:
            continue
        reference = references[row["request_id"]]
        rows.append(
            {
                "request_id": row["request_id"],
                "family": row["family"],
                "anchor_count": row["anchor_count"],
                "gamma": row["gamma"],
                "feasible_saved": feasible(row, reference),
                "feasible_ext_map": feasible(row, reference, "ext_"),
                "delta_forgotten_map": row["forgotten_map"] - reference["forgotten_map"],
                "delta_ext_forgotten_map": row["ext_forgotten_map"] - reference["ext_forgotten_map"],
                "retained_gain": row["retained_map"] - reference["retained_map"],
                "run": row["run"],
            }
        )
    return sorted(
        rows, key=lambda r: (r["request_id"], r["family"], r["anchor_count"], r["gamma"])
    )


def stratum(request_id):
    return request_id.split("_")[1]


def carried_values(candidates, arms):
    """One row per request and arm at the carried gamma, on rep 00 and rep 01 alike."""
    values = {}
    references = {c["request_id"]: c for c in candidates if c["family"] == "no_repair"}
    for row in candidates:
        for arm, (family, count) in CANDIDATE_KEY.items():
            request_id = row["request_id"]
            if (
                request_id.endswith("_00")
                and row["family"] == family
                and row["anchor_count"] == count
                and row["gamma"] == CARRIED_GAMMA[arm][stratum(request_id)]
            ):
                values[(request_id, arm)] = row
    for request_id, row in references.items():
        if request_id.endswith("_00"):
            values[(request_id, "no_repair")] = row
    for row in arms:
        if row["arm"] in CARRIED_GAMMA or row["arm"] == "no_repair":
            values[(row["request_id"], row["arm"])] = row
    return values


def paired_contrasts(values):
    """Paired differences for the contrasts Phase6 must power."""
    contrasts = (
        ("random_cover_B25", "uniform_B3R"),
        ("proxy_mse_P25", "uniform_B3R"),
        ("proxy_mse_P25", "random_cover_B25"),
        ("random_cover_B25", "no_repair"),
        ("proxy_mse_P25", "no_repair"),
        ("uniform_B3R", "no_repair"),
    )
    requests = [f"K1_{s}_{rep}" for s in STRATA for rep in ("00", "01")]
    rows = []
    for left, right in contrasts:
        for metric in ("retained_map", "ext_retained_map", "forgotten_map", "ext_forgotten_map",
                       "ext_centered_forgotten_map"):  # fmt: skip
            for request_id in requests:
                a, b = values.get((request_id, left)), values.get((request_id, right))
                if a is None or b is None:
                    continue
                rows.append(
                    {
                        "contrast": f"{left} - {right}",
                        "metric": metric,
                        "request_id": request_id,
                        "stratum": stratum(request_id),
                        "difference": a[metric] - b[metric],
                    }
                )
    return rows


def targets_needed(sd, effect, alpha=0.05, power=0.80, limit=2000):
    """Smallest paired count where a one-sided t test reaches the power, by the usual approximation."""
    if effect <= 0:
        return None
    for n in range(3, limit):
        if (t.ppf(1 - alpha, n - 1) + t.ppf(power, n - 1)) * sd / math.sqrt(n) <= effect:
            return n
    return None


def detectable(sd, n, alpha=0.05, power=0.80):
    return (t.ppf(1 - alpha, n - 1) + t.ppf(power, n - 1)) * sd / math.sqrt(n)


def sizing(contrast_rows):
    grouped = defaultdict(list)
    for row in contrast_rows:
        grouped[(row["contrast"], row["metric"])].append(row)
    summary = []
    for (contrast, metric), rows in sorted(grouped.items()):
        differences = np.array([r["difference"] for r in rows])
        n = len(differences)
        sd = float(differences.std(ddof=1))
        within = defaultdict(list)
        for row in rows:
            within[row["stratum"]].append(row["difference"])
        pooled = [v for v in within.values() if len(v) > 1]
        within_sd = (
            math.sqrt(sum((len(v) - 1) * np.var(v, ddof=1) for v in pooled)
                      / sum(len(v) - 1 for v in pooled))
            if pooled
            else float("nan")
        )  # fmt: skip
        upper = sd * math.sqrt((n - 1) / chi2.ppf(0.2, n - 1))
        summary.append(
            {
                "contrast": contrast,
                "metric": metric,
                "requests": n,
                "mean": float(differences.mean()),
                "minimum": float(differences.min()),
                "maximum": float(differences.max()),
                "paired_sd": sd,
                "within_stratum_sd": within_sd,
                "sd_upper_80": upper,
                "targets_for_0.01": targets_needed(sd, 0.01),
                "targets_for_0.01_at_upper_sd": targets_needed(upper, 0.01),
                "targets_for_0.005": targets_needed(sd, 0.005),
                **{f"detectable_at_{g}": detectable(upper, g) for g in TARGET_GRID},
            }
        )
    return summary


def changes_from_original(table, reference):
    """Every base-split run against the same request's Original. Stage E has its own originals."""
    views = (
        ("raw_forgotten_map", "forgotten_map"),
        ("raw_forgotten_rank1", "forgotten_rank1"),
        ("raw_retained_map", "retained_map"),
        ("centered_forgotten_map", "centered_forgotten_map"),
        ("centered_forgotten_rank1", "centered_forgotten_rank1"),
        ("centered_retained_map", "centered_retained_map"),
        ("cached_forgotten_map", "cached_forgotten_map"),
        ("cached_retained_map", "cached_retained_map"),
        ("ext_raw_forgotten_map", "ext_forgotten_map"),
        ("ext_raw_retained_map", "ext_retained_map"),
        ("ext_centered_forgotten_map", "ext_centered_forgotten_map"),
        ("ext_centered_retained_map", "ext_centered_retained_map"),
        ("ext_raw_unseen_map", "ext_unseen_map"),
    )
    originals = {r["request_id"]: r for r in reference if r["run"] == "ORIGINAL"}
    rows = []
    for row in table:
        original = originals.get(row["request_id"])
        if row["bundle"] != "base" or original is None:
            continue
        cell = {key: row[key] for key in ("run", "stage", "arm", "request_id", "gamma")}
        for source, field in views:
            value = original[source]
            cell[f"{field}_change"] = row[field] - float(value) if value != "" else ""
        rows.append(cell)
    return rows


def costs(table):
    groups = defaultdict(list)
    for row in table:
        if row["stage"] not in {"B", "C", "D", "F"}:
            continue
        kind = "proxy" if row["anchor_source"] == "proxy" else ("no_repair" if not row["gamma"] else "real")
        groups[kind].append(row)
    return [
        {
            "kind": kind,
            "runs": len(rows),
            "median_update_seconds": float(np.median([r["update_seconds"] for r in rows])),
            "max_peak_reserved_gib": float(max(r["peak_reserved_bytes"] for r in rows)) / 2**30,
        }
        for kind, rows in sorted(groups.items())
    ]


def main():
    with Run("phase5_freeze_inputs", {"classification": "phase5_diagnostic"}, "contribution_analysis") as run:
        table = collect()
        reference, reference_run = reference_rows()
        candidates = anchor_candidates(table, reference)
        arms, _, verdict = stage_f(table)
        decomposition = carryover_decomposition(table, arms)
        development = development_feasibility(candidates)
        contrast_rows = paired_contrasts(carried_values(candidates, arms))
        summary = sizing(contrast_rows)
        cost = costs(table)
        for name, rows in (
            ("carryover_decomposition", decomposition),
            ("development_feasibility", development),
            ("paired_differences", contrast_rows),
            ("paired_summary", summary),
            ("run_costs", cost),
            ("changes_from_original", changes_from_original(table, reference)),
        ):
            (run.path / f"tables/{name}.csv").write_bytes(csv_bytes(rows, list(rows[0])))
        posthoc = {
            arm: sorted(
                r["request_id"]
                for r in decomposition
                if r["arm"] == arm and r["posthoc_ext_survives"] and r["request_id"] in F_REQUESTS
            )
            for arm in {r["arm"] for r in decomposition}
        }
        counts = defaultdict(lambda: {"saved": 0, "extended": 0, "total": 0})
        for row in development:
            cell = counts[f"{row['family']}"]
            cell["total"] += 1
            cell["saved"] += row["feasible_saved"]
            cell["extended"] += row["feasible_ext_map"]
        result = {
            "note": "Post hoc diagnostic written after Stage F. It cannot change a saved verdict.",
            "reference_run": reference_run,
            "saved_verdict": verdict,
            "posthoc_requests_surviving_on_extended_queries": posthoc,
            "development_candidate_feasibility": dict(counts),
            "costs": cost,
        }
        write_json(run.path / "summary.json", result)
        print(json.dumps(result, indent=2))
        print("FREEZE", run.path)


if __name__ == "__main__":
    main()
