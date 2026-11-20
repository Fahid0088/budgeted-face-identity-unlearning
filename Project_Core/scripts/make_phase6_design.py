"""Freeze the Phase 6 confirmatory design before any Phase 6 run.

    python Project_Core/scripts/make_phase6_design.py

Writes, and refuses to overwrite:
  Project_Guides/phase06_registry_extension.json  new K1 requests from a fresh seed namespace
  Project_Guides/phase06_design.json              cells, roles, arms, grids, policies, cuts, attack subset
  Project_Core/configs/phase6_main.json           runnable plan (one entry per run)
  Project_Guides/phase06_planned_runs.csv         immutable plan IDs and roles
The original 18-request registry is read, never edited.
"""

import csv
import hashlib
import json
import random

import torch

from face_unlearning.data_protocol import derived_seed, read_csv
from face_unlearning.paths import ROOT

GUIDES = ROOT / "Project_Guides"
BASE = "Data/manifests/celeba100_5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac"
ROT1 = "Data/manifests/celeba100_839338933ecdca515e51cb2a9473d6a5390946c3f1898118d06cf6bbca39399a"
ROT2 = "Data/manifests/celeba100_640babf59625c0f0cd2212df68e88edfc3cc5594703208a797c157e77e6fb6ce"
NAMESPACE_ROOT = 62026  # fresh Phase 6 namespace; never used before (Phase 1 registry used K1:/K5: names)
STRATA = ("high", "medium", "low")
GAMMAS = (0.01, 0.1, 1.0)
MODELS = {  # original-split models; seed 42 is the development model, new requests on it are primary
    "s42": ("Runs/original_model/20261019T172523794887Z_cosface_seed42_c38f1a", "epoch_011_step_000770.pt"),
    "s123": ("Runs/original_model/20261019T172732173410Z_cosface_seed123_d15e9c", "epoch_010_step_000700.pt"),
    "s2026": ("Runs/original_model/20261019T173123288216Z_cosface_seed2026_de57a2", "epoch_011_step_000770.pt"),
}
ROTATED = {  # Phase 5 Stage E originals: (run, bundle, train file)
    "rot1": ("Runs/original_pilot/20261101T173708415323Z_cosface_seed42_b3d236", ROT1, "train_imbalanced.csv"),
    "rot2": ("Runs/original_pilot/20261101T174157861175Z_cosface_seed42_7e6657", ROT2, "train_imbalanced.csv"),
    "balanced": ("Runs/original_pilot/20261101T174650422826Z_cosface_seed42_ca4275", BASE, "train_balanced.csv"),
}
ROTATED_STRATA = {"rot1": ("high", "medium", "low", "high"), "rot2": ("medium", "low", "high", "medium"),
                  "balanced": ("low", "high", "medium", "low")}
BASE_ARMS = {
    "no_repair": {"protocol": "shared_pilot", "anchors": {"source": "none"}},
    "real_B25": {"protocol": "shared_pilot",
                 "anchors": {"source": "retained", "selector": "random_cover", "budget": 25, "loss": "mse"}},
    "proxy_P25": {"protocol": "shared_pilot", "anchors": {"source": "proxy", "budget": 25, "loss": "mse",
                                                          "proxy_draw": "per_request"}},
    "uniform_B3R": {"protocol": "shared_pilot",
                    "anchors": {"source": "retained", "selector": "uniform", "budget_multiple": 3, "loss": "mse"}},
    "lu_weighted_B3R": {"protocol": "shared_pilot", "anchors": {"source": "retained", "selector": "lu_weighted",
                                                                "budget_multiple": 3, "loss": "mse"}},
    "uniform_B3R_no_pilot": {"protocol": "no_pilot", "anchors": {"source": "retained", "selector": "uniform",
                                                                 "budget_multiple": 3, "loss": "mse"}},
}
COMPARATOR_ARMS = {
    f"{s}_B3R": {"protocol": "shared_pilot", "anchors": {"source": "retained", "selector": s, "budget_multiple": 3,
                                                         "loss": "mse"}}
    for s in ("damage_count", "count_only", "shuffled_damage")}


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def best_checkpoint(run, name=None):
    if name is None:
        summary = json.loads((ROOT / run / "summary.json").read_text(encoding="utf-8"))
        name = summary["best_checkpoint"].replace("\\", "/").rsplit("/", 1)[1]
    path = ROOT / run / "checkpoints" / name
    ck = torch.load(path, map_location="cpu", weights_only=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return str(path.relative_to(ROOT)).replace("\\", "/"), digest, ck["split_sha256"]


def make_request(bundle, identity, request_id, seed, namespace, train_file):
    train = {f: read_csv(ROOT / bundle / f) for f in ("train_imbalanced.csv", "train_balanced.csv")}
    groups = read_csv(ROOT / bundle / "groups.csv")
    count = {f: sum(1 for r in rows if r["identity"] == identity) for f, rows in train.items()}
    return {"request_id": request_id, "k": 1, "repetition": None, "phase": 6,
            "forgotten_identities": [identity],
            "retained_identities": sorted(g["identity"] for g in groups if g["identity"] != identity),
            "imbalanced_train_counts": {identity: count["train_imbalanced.csv"]},
            "balanced_train_counts": {identity: count["train_balanced.csv"]},
            "request_seed": seed, "request_seed_namespace": namespace, "bundle": bundle, "train_file": train_file}


def main():
    outputs = [GUIDES / "phase06_registry_extension.json", GUIDES / "phase06_design.json",
               ROOT / "Project_Core/configs/phase6_main.json", GUIDES / "phase06_planned_runs.csv"]
    for p in outputs:
        if p.exists():
            raise FileExistsError(f"{p} exists; the design is frozen")
    registry = json.loads((ROOT / BASE / "requests.json").read_text(encoding="utf-8"))
    used = {r["forgotten_identities"][0] for r in registry if r["k"] == 1}  # all 9 K1 registry targets
    groups = {r["identity"]: r["group"] for r in read_csv(ROOT / BASE / "groups.csv")}

    # ---- primary original-split targets: 12 per stratum, 4 per model
    requests, cells = [], []
    primary_targets = {}
    for stratum in STRATA:
        seed = derived_seed(NAMESPACE_ROOT, f"phase6:K1:{stratum}")
        pool = sorted(i for i, g in groups.items() if g == stratum and i not in used)
        chosen = random.Random(seed).sample(pool, 12)
        primary_targets[stratum] = chosen
        for m, model in enumerate(MODELS):
            for j, identity in enumerate(chosen[4 * m: 4 * m + 4]):
                rid = f"P6_{stratum}_{model}_{j:02d}"
                requests.append(make_request(BASE, identity, rid, seed, f"phase6:K1:{stratum}", "train_imbalanced.csv"))
                cells.append({"cell": rid, "request_id": rid, "model": model, "stratum": stratum, "role": "primary",
                              "split": "original"})
    # ---- registry repetition 02 on seed 42 (never touched by Phase 3 test or Phase 5)
    for stratum in STRATA:
        rid = f"K1_{stratum}_02"
        cells.append({"cell": f"{rid}_s42", "request_id": rid, "model": "s42", "stratum": stratum,
                      "role": "primary", "split": "original", "registry_request": True})
    # ---- rotated and balanced originals: 4 targets each, disjoint from all registry and primary targets
    taken = used | {i for v in primary_targets.values() for i in v}
    for name, (run, bundle, train_file) in ROTATED.items():
        g = {r["identity"]: r["group"] for r in read_csv(ROOT / bundle / "groups.csv")}
        for j, stratum in enumerate(ROTATED_STRATA[name]):
            seed = derived_seed(NAMESPACE_ROOT, f"phase6:{name}:{stratum}:{j}")
            pool = sorted(i for i, s in g.items() if s == stratum and i not in taken)
            identity = random.Random(seed).choice(pool)
            taken.add(identity)
            rid = f"P6_{name}_{stratum}_{j:02d}"
            requests.append(make_request(bundle, identity, rid, seed, f"phase6:{name}:{stratum}:{j}", train_file))
            cells.append({"cell": rid, "request_id": rid, "model": name, "stratum": stratum, "role": "primary",
                          "split": name})

    # ---- model overrides
    overrides = {}
    for model, (run, name) in MODELS.items():
        path, digest, split = best_checkpoint(run, name)
        overrides[model] = {"original_checkpoint": path, "original_sha256": digest, "split_sha256": split}
    for name, (run, bundle, train_file) in ROTATED.items():
        path, digest, split = best_checkpoint(run)
        overrides[name] = {"original_checkpoint": path, "original_sha256": digest, "split_sha256": split,
                           "manifest_bundle": bundle, "bundle_sha256": bundle.rsplit("_", 1)[1],
                           "rotation_name": name}

    # ---- fixed subsets, chosen before outcomes
    by = {(c["model"], c["stratum"]): [x for x in cells if x["model"] == c["model"] and x["stratum"] == c["stratum"]
                                       and not x.get("registry_request")] for c in cells}
    attack_subset = sorted({by[(m, s)][0]["cell"] for m in MODELS for s in STRATA})
    comparator_cells = sorted({x["cell"] for m in ("s123", "s2026") for s in STRATA for x in by[(m, s)][:2]})

    # ---- runnable entries
    entries = []
    req_by_id = {r["request_id"]: r for r in requests}
    reg_by_id = {r["request_id"]: r for r in registry}
    for c in cells:
        req = req_by_id.get(c["request_id"]) or {**reg_by_id[c["request_id"]], "bundle": BASE,
                                                 "train_file": "train_imbalanced.csv"}
        arms = dict(BASE_ARMS)
        if c["cell"] in comparator_cells:
            arms.update(COMPARATOR_ARMS)
        for arm, spec in arms.items():
            gammas = (0.0,) if spec["anchors"]["source"] == "none" else GAMMAS
            for gamma in gammas:
                entries.append({
                    "stage": "P6", "phase": 6, "cell": c["cell"], "role": "comparator" if arm in COMPARATOR_ARMS
                    else c["role"], "arm": arm, "request_id": c["request_id"], "model": c["model"],
                    "stratum": c["stratum"], "split": c["split"], "protocol": spec["protocol"],
                    "margin": {"kind": "base", "m0": 0.2}, "anchors": spec["anchors"], "gamma": gamma,
                    "request_def": req, "train_file": req["train_file"], "sealed_test": True,
                    "overrides": overrides[c["model"]]})
    plan = {"name": "phase6_main", "config": "Project_Core/configs/contribution_main.json",
            "run_cap": len(entries), "wall_budget_seconds": 80 * 3600, "disk_reserve_gib": 5, "entries": entries}

    design = {
        "phase": 6, "frozen_before": "any Phase 6 run, any Phase 6 outcome and any contribution test read",
        "spec": "Project_Guides/frozen_method_spec.json",
        "registry_extension": {"namespace_root": NAMESPACE_ROOT, "exclusions": sorted(used),
                               "rule": "12 per stratum from identities that are not K1 registry targets; seeded "
                                       "sample; first 4 to s42, next 4 to s123, last 4 to s2026"},
        "cells": cells, "n_cells": len(cells),
        "roles": {"primary": "new requests on s42/s123/s2026, registry repetition 02 on s42, rotated and balanced "
                             "originals", "development": "s42 repetitions 00 and 01 (Phase 5); reported separately, "
                             "never pooled; no new runs", "comparator": "damage_count, count_only, shuffled_damage "
                             "B3R on comparator_cells, for the H_D negative only"},
        "firewall": {"excluded_from_primary": ["K1_*_00 and K1_*_01 on s42", "Phase 3 test releases K1_*_00"],
                     "sealed_bundle": "phase5_ext_SEALED_TEST_fdf2cc83..., embeddings written sealed, metrics only "
                                      "after selections are sealed"},
        "arms": {**BASE_ARMS, **COMPARATOR_ARMS}, "gamma_grid": list(GAMMAS),
        "selection": "frozen_method_spec.search_rule: 4-query rule, highest retained macro mAP among feasible, tie to "
                     "smaller gamma, endpoint 500, raw view, validation only",
        "checkpoint_policy": "No checkpoints for grid runs. Each run writes test and sealed-extended embeddings into "
                             "<run>/sealed_test/ (never read before the selection seal). Attack-subset endpoints are "
                             "rerun deterministically after the seal with save_checkpoint; validation embedding "
                             "hashes must match the original run.",
        "comparator_cells": comparator_cells, "attack_subset": attack_subset,
        "attacks": ["gallery-centered retrieval", "cached Original gallery", "nearest-prototype retrieval (Ha et al.)",
                    "linear probe on embeddings (Gao et al.)", "short relearning on retained data"],
        "controls_outside_grid": {"Original": "step-0 evaluation of each pilot", "retraining": "from the same "
                                  "pretrained initialisation without the target, one per primary cell",
                                  "full_retain": "diagnostic on attack_subset only, outside the budget league"},
        "secondaries_cut_before_outcomes": {
            "cut": ["K10 bridge", "K5 middle budget", "budget ladder", "proxy draw repeats", "no-pilot small anchors"],
            "reason": "primary + required controls + comparators + attacks are estimated at about 58 GPU hours and "
                      "11 GiB on a 25 GiB disk; secondaries would exceed the time available. Cut in the spec's order.",
            "second_architecture": "not run: no identified, permitted second source"},
        "power": {"targets_per_stratum": 16, "note": "12 new on original split + 1 registry rep 02 + about 1.3 "
                  "rotated per stratum; detectable effect at the Phase 5 cautious SD (B25 0.0095, P25 0.0150) with "
                  "12 targets: 0.0073 and 0.0116 (one-sided 95%, paired)"},
        "n_entries": len(entries),
    }
    rows = []
    for e in entries:
        pid = sha({k: e[k] for k in ("arm", "anchors", "protocol", "gamma", "request_def", "overrides", "margin")})[:16]
        e["plan_id"] = pid
        rows.append({"plan_id": pid, "cell": e["cell"], "role": e["role"], "arm": e["arm"], "gamma": e["gamma"],
                     "request_id": e["request_id"], "model": e["model"], "stratum": e["stratum"], "split": e["split"],
                     "original_sha256": e["overrides"]["original_sha256"], "request_sha256": sha(e["request_def"])})
    if len({r["plan_id"] for r in rows}) != len(rows):
        raise AssertionError("Duplicate plan IDs")
    outputs[0].write_text(json.dumps({"namespace_root": NAMESPACE_ROOT, "requests": requests}, indent=1),
                          encoding="utf-8")
    outputs[1].write_text(json.dumps(design, indent=1), encoding="utf-8")
    outputs[2].write_text(json.dumps(plan, indent=1), encoding="utf-8")
    with outputs[3].open("x", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print({"cells": len(cells), "entries": len(entries), "requests_new": len(requests),
           "attack_subset": len(attack_subset), "comparator_cells": len(comparator_cells),
           "hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in outputs}})


if __name__ == "__main__":
    main()
