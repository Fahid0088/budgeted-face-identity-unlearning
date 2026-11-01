"""Audit protected access/teacher/pairing provenance and select validation-feasible gammas."""

import argparse
import json
from itertools import combinations

import numpy as np
import torch

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_protocol import csv_bytes, read_csv
from face_unlearning.group_metrics import group_deltas
from face_unlearning.paths import CORE, ROOT
from face_unlearning.protected_support import state_hash
from face_unlearning.training_state import config_hash
from face_unlearning.unlearn_base import read_json

METHODS = ["random", "uniform", "count_only", "lu_weighted"]


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.write_bytes(csv_bytes(rows, fields))


def feasible(current, reference):
    v, r = current["validation"], reference["validation"]
    checks = {
        "map": v["forgotten_map"] <= r["forgotten_map"] + 0.05 + 1e-12,
        "rank1": v["forgotten_rank1"] <= r["forgotten_rank1"] + 0.25 + 1e-12,
        "compactness": v["forgotten_compactness"] <= r["forgotten_compactness"] + 0.10 + 1e-12,
    }
    return all(checks.values()), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    config = read_json(CORE / "configs/protected_main.json")
    digest = config_hash(config)
    summaries = []
    for path in sorted((ROOT / "Runs/budget_baselines").glob("*/summary.json")):
        s = read_json(path)
        if (
            s["config_sha256"] == digest
            and s["training_complete"]
            and read_json(path.parent / "metadata.json")["status"] == "completed"
        ):
            summaries.append((path.parent, s))
    if not summaries:
        raise ValueError("No completed main baseline")
    original = torch.load(
        ROOT / config["original_checkpoint"], map_location="cpu", weights_only=False
    )
    original_model_hash = state_hash(original["model"])
    del original
    bundle = ROOT / config["manifest_bundle"]
    groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
    train = read_csv(bundle / "train_imbalanced.csv")
    requests = read_json(bundle / "requests.json")
    refs = {s["request_id"]: (p, s) for p, s in summaries if s["method"] == "no_repair"}
    cells = sorted(
        {
            (s["request_id"], s["budget_multiple"])
            for _, s in summaries
            if s["method"] in METHODS and s["protocol"] == "shared_pilot"
        }
    )
    if args.final and len(cells) != 5:
        raise ValueError("Incomplete planned request/budget cells")
    records = []
    selected = []
    pairs = []
    all_deltas = []
    allocation = []
    costs = []
    target_pairs = {}
    batches = {}
    init_embeddings = {}
    ledger_audit = []
    weight_exposures = []
    for path, s in summaries:
        if s["original_sha256"] != config["original_sha256"] or s["test_used"]:
            raise ValueError("Original mismatch or test feedback")
        if (
            s["charged_total_updates"] != 500
            or s["actual_post_pilot_updates"] + s["charged_shared_pilot_updates"] != 500
        ):
            raise ValueError("Unequal update accounting")
        if s["frozen_hash_initial"] != s["frozen_hash_final"] or not s["checkpoint_reload_exact"]:
            raise ValueError("State policy/reload failed")
        ledger = read_json(path / "access_ledger.json")
        selection = read_json(path / "selection.json")
        request = next(r for r in requests if r["request_id"] == s["request_id"])
        retained = {
            r["image_id"] for r in train if r["identity"] not in request["forgotten_identities"]
        }
        selected_ids = {i for values in selection["selected"].values() for i in values}
        if set(ledger["seen"]) != selected_ids or not selected_ids <= retained:
            raise ValueError("Retained union/leakage failure")
        if len(selected_ids) != s["budget"] or s["actual_unique_retained_access"] != s["budget"]:
            raise ValueError("Exact B mismatch")
        if any(
            event["union_count"] > s["budget"] or not set(event["images"]) <= selected_ids
            for event in ledger["events"]
        ):
            raise ValueError("Ledger event out of budget/selection")
        from face_unlearning.protected_support import select_baseline

        retained_rows = [r for r in train if r["image_id"] in retained]
        resolved = read_json(path / "resolved_config.json")
        if (
            select_baseline(
                retained_rows, s["budget_multiple"], s["method"], resolved["selection_seed_derived"]
            )
            != selection
        ):
            raise ValueError(
                "Metadata selector does not deterministically reproduce actual selected IDs"
            )
        if selected_ids:
            provenance = read_json(path / "target_provenance.json")
            if (
                provenance["source_checkpoint_sha256"] != config["original_sha256"]
                or provenance["source_model_state_sha256"] != original_model_hash
                or provenance["post_pilot_targets_used"]
                or provenance["large_gpu_model_instances"] != 1
            ):
                raise ValueError("Original target reference leakage")
            if set(provenance["image_ids"]) != selected_ids or provenance["target_shape"] != [
                len(selected_ids),
                2,
                512,
            ]:
                raise ValueError("Target rows/views inconsistent")
            if file_sha256(path / "targets.pt") != provenance["target_cache_sha256"]:
                raise ValueError("Target cache modified")
            if provenance["source_model_state_sha256"] == s["pilot_model_state_sha256"]:
                raise ValueError("Original and pilot unexpectedly identical")
        step = s["charged_shared_pilot_updates"]
        with np.load(path / f"validation_{step:06d}/embeddings.npz") as x:
            key = (s["request_id"], step)
            if key in init_embeddings and not np.array_equal(init_embeddings[key], x["embeddings"]):
                raise ValueError("Unpaired initial embeddings")
            init_embeddings[key] = x["embeddings"].copy()
        with (path / "batches.jsonl").open(encoding="utf-8") as stream:
            logs = [json.loads(line) for line in stream]
        if len(logs) != s["actual_post_pilot_updates"]:
            raise ValueError("Update batch count differs")
        for log in logs:
            key = (s["request_id"], log["step"])
            pair = (log["forget_image_ids"], log["forget_view_ids"])
            if key in batches and batches[key] != pair:
                raise ValueError("Forget samples/views not paired")
            batches[key] = pair
            if not set(log["retain_image_ids"]) <= selected_ids:
                raise ValueError("Update reads outside B")
        counts = {}
        sums = {}
        for log in logs:
            for identity, weight in zip(
                log["retain_identities"], log["retention_weights"] or [], strict=True
            ):
                counts[identity] = counts.get(identity, 0) + 1
                sums[identity] = sums.get(identity, 0.0) + weight
        total = sum(counts.values())
        total_weight = sum(sums.values())
        for identity, n in counts.items():
            weight_exposures.append(
                {
                    "run": str(path.relative_to(ROOT)),
                    "method": s["method"],
                    "request_id": s["request_id"],
                    "budget_multiple": s["budget_multiple"],
                    "gamma": s["gamma"],
                    "identity": identity,
                    "group": groups[identity],
                    "update_views": n,
                    "unweighted_exposure_fraction": n / total,
                    "mean_realized_loss_weight": sums[identity] / n,
                    "effective_weighted_exposure_fraction": sums[identity] / total_weight,
                }
            )
        if s["method"] in ["uniform", "lu_weighted"] and s["protocol"] == "shared_pilot":
            key = (s["request_id"], s["budget_multiple"])
            retained_log = [(log["retain_image_ids"], log["retain_view_ids"]) for log in logs]
            if key in target_pairs and target_pairs[key] != (selected_ids, retained_log):
                raise ValueError("Weighting isolation changed selected images or sampler")
            target_pairs[key] = (selected_ids, retained_log)
        ref = refs.get(s["request_id"])
        ok, checks = (False, {}) if ref is None else feasible(s, ref[1])
        record = {
            "run": str(path.relative_to(ROOT)),
            "method": s["method"],
            "request_id": s["request_id"],
            "protocol": s["protocol"],
            "budget_multiple": s["budget_multiple"],
            "budget": s["budget"],
            "gamma": s["gamma"],
            "feasible_vs_no_repair": ok,
            **{f"constraint_{k}": v for k, v in checks.items()},
            **s["validation"],
            "outside_allocation_league": s["method"] in ["full_retain", "no_repair"]
            or s["protocol"] == "no_pilot",
        }
        # Row's method/request/step are duplicated consistently by validation dict.
        records.append(record)
        current_identity = read_csv(path / "validation_000500/per_identity.csv")
        if ref:
            ref_identity = read_csv(ref[0] / "validation_000500/per_identity.csv")
            all_deltas.extend(
                {
                    "run": str(path.relative_to(ROOT)),
                    "method": s["method"],
                    "request_id": s["request_id"],
                    "budget_multiple": s["budget_multiple"],
                    "gamma": s["gamma"],
                    "reference": "paired no_repair500",
                    **d,
                }
                for d in group_deltas(
                    ref_identity, current_identity, groups, request["forgotten_identities"]
                )
            )
        if (path / "tables/allocations.csv").exists():
            allocation.extend(
                {
                    "run": str(path.relative_to(ROOT)),
                    "method": s["method"],
                    "request_id": s["request_id"],
                    "budget_multiple": s["budget_multiple"],
                    "gamma": s["gamma"],
                    **r,
                }
                for r in read_csv(path / "tables/allocations.csv")
            )
        pilot = (
            {"update_seconds": 0.0}
            if s["shared_pilot_summary"] is None
            else read_json(ROOT / s["shared_pilot_summary"])
        )
        pilot_meta = (
            {"wall_seconds": 0.0}
            if s["shared_pilot_summary"] is None
            else read_json((ROOT / s["shared_pilot_summary"]).parent / "metadata.json")
        )
        wall = read_json(path / "metadata.json")["wall_seconds"]
        costs.append(
            {
                "run": str(path.relative_to(ROOT)),
                "method": s["method"],
                "request_id": s["request_id"],
                "budget_multiple": s["budget_multiple"],
                "gamma": s["gamma"],
                "actual_unique_access": len(selected_ids),
                "update_seconds": s["update_seconds"],
                "cache_switch_seconds": s["cache_switch_seconds"],
                "evaluation_seconds": s["evaluation_seconds"],
                "actual_wall_seconds": wall,
                "standalone_wall_with_shared_pilot": wall
                + (pilot_meta["wall_seconds"] if s["protocol"] == "shared_pilot" else 0),
                "shared_pilot_update_seconds_charged": pilot["update_seconds"]
                if s["protocol"] == "shared_pilot"
                else 0,
                "total_charged_updates": 500,
                "actual_post_pilot_updates": s["actual_post_pilot_updates"],
                "peak_reserved_bytes": s["peak_reserved_bytes"],
            }
        )
        ledger_audit.append(
            {
                "run": str(path.relative_to(ROOT)),
                "budget": s["budget"],
                "actual_union": len(selected_ids),
                "original_teacher_verified": bool(selected_ids),
                "frozen_state_verified": True,
                "paired_batches_verified": True,
            }
        )
    grid_path = CORE / "configs/protected_gamma_grid.json"
    grids = read_json(grid_path) if grid_path.exists() else {"default": [0.1, 1.0], "cells": {}}
    for request, multiple in cells:
        for method in METHODS:
            candidates = [
                r
                for r in records
                if r["request_id"] == request
                and r["budget_multiple"] == multiple
                and r["method"] == method
                and r["protocol"] == "shared_pilot"
            ]
            expected_grid = set(grids["cells"].get(f"{request}:B{multiple}", grids["default"]))
            if args.final and {r["gamma"] for r in candidates} != expected_grid:
                raise ValueError("Unequal/incomplete tuning candidates")
            eligible = [r for r in candidates if r["feasible_vs_no_repair"]]
            chosen = (
                max(eligible, key=lambda r: (r["retained_map"], -r["gamma"])) if eligible else None
            )
            selected.append(
                {
                    "request_id": request,
                    "budget_multiple": multiple,
                    "method": method,
                    "feasible": chosen is not None,
                    "run": None if chosen is None else chosen["run"],
                    "gamma": None if chosen is None else chosen["gamma"],
                    "budget": 99 * multiple,
                    "forgotten_map": None if chosen is None else chosen["forgotten_map"],
                    "forgotten_rank1": None if chosen is None else chosen["forgotten_rank1"],
                    "forgotten_compactness": None
                    if chosen is None
                    else chosen["forgotten_compactness"],
                    "retained_map": None if chosen is None else chosen["retained_map"],
                }
            )
        current = [
            r
            for r in selected
            if r["request_id"] == request and r["budget_multiple"] == multiple and r["feasible"]
        ]
        for left, right in combinations(current, 2):
            matched = (
                abs(left["forgotten_map"] - right["forgotten_map"]) <= 0.05 + 1e-12
                and abs(left["forgotten_rank1"] - right["forgotten_rank1"]) <= 0.25 + 1e-12
                and abs(left["forgotten_compactness"] - right["forgotten_compactness"])
                <= 0.10 + 1e-12
            )
            pairs.append(
                {
                    "request_id": request,
                    "budget_multiple": multiple,
                    "left": left["method"],
                    "right": right["method"],
                    "matched_forgetting": matched,
                    "retention_delta_right_minus_left": right["retained_map"]
                    - left["retained_map"],
                    "claim_allowed_only_if_matched": matched,
                }
            )
    with Run(
        "phase04_final" if args.final else "phase04_calibration",
        {
            "classification": "protected_adaptation_validation_analysis",
            "config_sha256": digest,
            "final": args.final,
        },
        "budget_analysis",
    ) as run:
        fixed_gamma_weighting = []
        fixed_gamma_allocation = []
        for request, multiple in cells:
            for gamma in grids["cells"].get(f"{request}:B{multiple}", grids["default"]):
                candidates = [
                    r
                    for r in records
                    if r["request_id"] == request
                    and r["budget_multiple"] == multiple
                    and r["gamma"] == gamma
                    and r["protocol"] == "shared_pilot"
                    and r["method"] in METHODS
                ]
                for left, right in combinations(candidates, 2):
                    compared = {left["method"], right["method"]}
                    match = (
                        abs(left["forgotten_map"] - right["forgotten_map"]) <= 0.05 + 1e-12
                        and abs(left["forgotten_rank1"] - right["forgotten_rank1"]) <= 0.25 + 1e-12
                        and abs(left["forgotten_compactness"] - right["forgotten_compactness"])
                        <= 0.10 + 1e-12
                    )
                    row = {
                        "request_id": request,
                        "budget_multiple": multiple,
                        "gamma": gamma,
                        "left": left["method"],
                        "right": right["method"],
                        "matched_forgetting": match,
                        "retained_map_delta_right_minus_left": right["retained_map"]
                        - left["retained_map"],
                    }
                    if compared == {"uniform", "lu_weighted"}:
                        fixed_gamma_weighting.append(row)
                    if compared <= {"random", "uniform", "count_only"}:
                        fixed_gamma_allocation.append(row)
        save_csv(run.path / "tables/per_identity_effective_weights.csv", weight_exposures)
        save_csv(run.path / "tables/fixed_gamma_weighting_isolation.csv", fixed_gamma_weighting)
        save_csv(run.path / "tables/fixed_gamma_allocation_isolation.csv", fixed_gamma_allocation)
        for name, rows in [
            ("all_validation_endpoints", records),
            ("selected_validation_endpoints", selected),
            ("matched_pairs", pairs),
            ("per_group_delta_vs_no_repair", all_deltas),
            ("allocations", allocation),
            ("runtime_access", costs),
            ("ledger_audit", ledger_audit),
        ]:
            save_csv(run.path / f"tables/{name}.csv", rows)
        summary = {
            "final": args.final,
            "classification": "protected_adaptation",
            "completed_runs": len(summaries),
            "planned_cells": len(cells),
            "all_selected_cells_feasible": all(r["feasible"] for r in selected),
            "selected": selected,
            "matched_pairs": pairs,
            "test_used": False,
            "original_teacher_state_sha256": original_model_hash,
            "analysis_run": str(run.path.relative_to(ROOT)),
            "actual_post_pilot_updates": sum(s["actual_post_pilot_updates"] for _, s in summaries),
            "charged_updates_including_shared_pilots": sum(
                s["charged_total_updates"] for _, s in summaries
            ),
            "main_wall_seconds": sum(row["actual_wall_seconds"] for row in costs),
            "peak_reserved_bytes": max(s["peak_reserved_bytes"] for _, s in summaries),
            "any_budget_violations": False,
            "cache_and_pairing_audit_passed": True,
        }
        write_json(run.path / "summary.json", summary)
        if args.final:
            write_json(ROOT / "Project_Guides/phase04_results.json", summary)
        print("ANALYSIS", run.path, flush=True)
        for r in selected:
            print(r, flush=True)


if __name__ == "__main__":
    main()
