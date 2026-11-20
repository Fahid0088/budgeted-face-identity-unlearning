"""Phase 6 selection on validation only, then seal.

    python Project_Core/scripts/select_phase6.py            # report what is complete; no seal
    python Project_Core/scripts/select_phase6.py --seal     # write Project_Guides/phase06_selection_seal.json

Rule (frozen_method_spec.search_rule, identical code to Phase 5 via analyze_phase5.feasible): per cell and arm,
the highest retained mAP among gammas feasible against that cell's no-repair run, ties to the smaller gamma,
endpoint 500, raw view, 4-query metrics. No feasible gamma -> the cell is missing for that arm; never imputed.
Sealing refuses to run while any planned entry lacks a completed run unless --allow-missing is given, in which
case every missing entry is listed in the seal. Nothing here reads sealed test embeddings.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import defaultdict

from face_unlearning.paths import ROOT
from face_unlearning.train_contribution import entry_key, resolve_config
from face_unlearning.unlearn_base import read_json

SEAL = ROOT / "Project_Guides/phase06_selection_seal.json"
spec = importlib.util.spec_from_file_location("a5", ROOT / "Project_Core/scripts/analyze_phase5.py")
a5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a5)


def endpoint(summary):
    v, ext = summary["validation"], summary["extended"]
    row = {k: v[k] for k in ("forgotten_map", "forgotten_rank1", "forgotten_compactness", "retained_map",
                             "centered_forgotten_map", "centered_retained_map")}
    row.update({"ext_forgotten_map": ext["raw"]["forgotten"]["map"],
                "ext_forgotten_rank1": ext["raw"]["forgotten"]["rank1"],
                "ext_retained_map": ext["raw"]["retained"]["map"],
                "ext_centered_forgotten_map": ext["centered"]["forgotten"]["map"],
                "ext_centered_retained_map": ext["centered"]["retained"]["map"],
                "ext_unseen_map": ext["raw"]["unseen_utility"]["map"]})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    plan = read_json(ROOT / "Project_Core/configs/phase6_main.json")
    config = read_json(ROOT / plan["config"])
    runs = {}
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        s = read_json(path)
        if s.get("phase") == 6 and s.get("training_complete") and \
                read_json(path.parent / "metadata.json")["status"] == "completed":
            runs[s["entry_key"]] = (path.parent, s)
    rows, missing = [], []
    for e in plan["entries"]:
        key = entry_key(resolve_config(config, e), e)
        if key not in runs:
            missing.append({"plan_id": e["plan_id"], "cell": e["cell"], "arm": e["arm"], "gamma": e["gamma"]})
            continue
        path, s = runs[key]
        rows.append({"plan_id": e["plan_id"], "cell": e["cell"], "arm": e["arm"], "gamma": e["gamma"],
                     "role": e["role"], "stratum": e["stratum"], "model": e["model"],
                     "run": str(path.relative_to(ROOT)).replace("\\", "/"),
                     "sealed_test_sha256": s.get("sealed_test_sha256"), **endpoint(s)})
    by_cell = defaultdict(dict)
    for r in rows:
        by_cell[r["cell"]].setdefault(r["arm"], []).append(r)
    selections = []
    for cell, arms in sorted(by_cell.items()):
        reference = (arms.get("no_repair") or [None])[0]
        for arm, cands in sorted(arms.items()):
            if arm == "no_repair":
                selections.append({"cell": cell, "arm": arm, "status": "reference", "gamma": 0.0,
                                   "run": cands[0]["run"], "sealed_test_sha256": cands[0]["sealed_test_sha256"]})
                continue
            if reference is None:
                selections.append({"cell": cell, "arm": arm, "status": "no reference run", "gamma": None})
                continue
            feasible = [c for c in cands if a5.feasible(c, reference)]
            pick = max(feasible, key=lambda c: (c["retained_map"], -c["gamma"])) if feasible else None
            selections.append({"cell": cell, "arm": arm, "candidates": len(cands), "feasible": len(feasible),
                               "status": "selected" if pick else "no feasible candidate",
                               "gamma": None if pick is None else pick["gamma"],
                               "run": None if pick is None else pick["run"],
                               "sealed_test_sha256": None if pick is None else pick["sealed_test_sha256"]})
    out = ROOT / "Runs/contribution_analysis/phase06_validation_endpoints.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]) if rows else ["plan_id"])
        w.writeheader()
        w.writerows(rows)
    print({"planned": len(plan["entries"]), "completed": len(rows), "missing": len(missing),
           "selected": sum(s["status"] == "selected" for s in selections),
           "no_feasible": sum(s["status"] == "no feasible candidate" for s in selections)})
    if args.seal:
        if SEAL.exists():
            raise FileExistsError("Selections are already sealed")
        if missing and not args.allow_missing:
            raise SystemExit(f"{len(missing)} planned entries have no completed run; finish or pass --allow-missing")
        body = {"selections": selections, "missing_entries": missing, "plan_sha256": hashlib.sha256(
            (ROOT / "Project_Core/configs/phase6_main.json").read_bytes()).hexdigest(), "rule": a5.feasible.__doc__}
        body["seal_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        SEAL.write_text(json.dumps(body, indent=1), encoding="utf-8")
        print("SEALED", body["seal_sha256"])


if __name__ == "__main__":
    main()
