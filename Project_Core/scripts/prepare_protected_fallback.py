"""Add equal-effort low-gamma fallback only after all candidates in a cell complete."""

import argparse

from face_unlearning.artifacts import write_json
from face_unlearning.paths import CORE, ROOT
from face_unlearning.training_state import config_hash
from face_unlearning.unlearn_base import read_json

METHODS = ["random", "uniform", "count_only", "lu_weighted"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument("--budget-multiple", type=int, default=3)
    args = parser.parse_args()
    config = read_json(CORE / "configs/protected_main.json")
    summaries = []
    for p in (ROOT / "Runs/budget_baselines").glob("*/summary.json"):
        row = read_json(p)
        if row["config_sha256"] == config_hash(config) and row["request_id"] == args.request:
            summaries.append(row)
    reference = next(s for s in summaries if s["method"] == "no_repair")["validation"]

    def feasible(s):
        v = s["validation"]
        return (
            v["forgotten_map"] <= reference["forgotten_map"] + 0.05 + 1e-12
            and v["forgotten_rank1"] <= reference["forgotten_rank1"] + 0.25 + 1e-12
            and v["forgotten_compactness"] <= reference["forgotten_compactness"] + 0.1 + 1e-12
        )

    grids_path = CORE / "configs/protected_gamma_grid.json"
    grids = read_json(grids_path) if grids_path.exists() else {"default": [0.1, 1.0], "cells": {}}
    key = f"{args.request}:B{args.budget_multiple}"
    existing = grids["cells"].get(key, grids["default"])
    for method in METHODS:
        candidates = [
            s
            for s in summaries
            if s["method"] == method
            and s["budget_multiple"] == args.budget_multiple
            and s["protocol"] == "shared_pilot"
        ]
        if {s["gamma"] for s in candidates} != set(existing):
            raise ValueError("Existing equal grid incomplete; do not adapt early")
    if all(
        any(
            feasible(s)
            for s in summaries
            if s["method"] == m
            and s["budget_multiple"] == args.budget_multiple
            and s["protocol"] == "shared_pilot"
        )
        for m in METHODS
    ):
        raise ValueError("All methods already feasible; fallback not justified")
    if not 0 < args.gamma < min(existing):
        raise ValueError("Fallback must be a smaller positive gamma")
    grids["cells"][key] = sorted([*existing, args.gamma])
    write_json(grids_path, grids)
    write_json(ROOT / "Project_Guides/phase04_gamma_grid.json", grids)
    entries = [
        {
            "request_id": args.request,
            "method": m,
            "budget_multiple": args.budget_multiple,
            "gamma": args.gamma,
            "protocol": "shared_pilot",
        }
        for m in METHODS
    ]
    plan = {
        "classification": "validation-only equal-effort gamma fallback",
        "config": "Project_Core/configs/protected_main.json",
        "config_sha256": config_hash(config),
        "entries": entries,
        "wall_budget_seconds": 1200,
        "disk_reserve_gib": 3,
        "justification": "One or more methods have no feasible endpoint under frozen forgetting criteria; predeclared smaller-gamma fallback for ALL methods in this cell, no test access",
        "previous_grid": existing,
        "new_grid": grids["cells"][key],
    }
    path = (
        CORE
        / f"configs/protected_fallback_{args.request}_B{args.budget_multiple}_g{args.gamma}.json"
    )
    if path.exists():
        raise FileExistsError("Fallback plan immutable")
    write_json(path, plan)
    print("FALLBACK PLAN", path, flush=True)


if __name__ == "__main__":
    main()
