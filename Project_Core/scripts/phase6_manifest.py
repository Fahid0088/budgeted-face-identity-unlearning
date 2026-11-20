"""Phase 6 run manifest: lineage, hashes, accounting and missing cases (read-only over existing artifacts).

    python Project_Core/scripts/phase6_manifest.py --release Runs/phase6_test_release/<stamp>_release

Writes Project_Guides/phase06_run_manifest.json once (refuses to overwrite). GPU hours are wall-clock hours of
processes that held the GPU (grid runs from the ledger, retrains and checkpointed reruns from their summaries);
the grid run spanning the 2026-11-17 laptop sleep (deviation 17) is reported but excluded from the total.
"""

import argparse
import csv
import json
from pathlib import Path

from face_unlearning.artifacts import file_sha256
from face_unlearning.paths import ROOT

OUT = ROOT / "Project_Guides/phase06_run_manifest.json"
SLEEP = ("P6_rot2_medium_03", "real_B25", "1.0")
INPUTS = ["Project_Guides/phase06_design.json", "Project_Guides/phase06_registry_extension.json",
          "Project_Guides/phase06_planned_runs.csv", "Project_Guides/phase06_run_plan.json",
          "Project_Core/configs/phase6_main.json", "Project_Core/configs/phase6_main_reserve1p5.json",
          "Project_Core/configs/phase6_attack_reruns.json", "Project_Guides/phase06_selection_seal.json",
          "Project_Guides/phase06_verification.json", "Project_Guides/phase06_deviations.md",
          "Runs/contribution_analysis/phase06_validation_endpoints.csv",
          "Runs/phase6_selfcheck/selfcheck_all_runs.json", "Runs/phase6_selfcheck/fp16_breakdown.json",
          "Logs/phase06/attempts.csv"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rel(path):
    return str(Path(path).relative_to(ROOT)).replace("\\", "/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--attacks", nargs="*", default=[], help="attack output directories")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if OUT.exists() and not args.dry_run:
        raise SystemExit(f"{OUT} exists; the manifest is written once")
    plan = read(ROOT / "Project_Core/configs/phase6_main.json")
    ledger = [r for r in csv.DictReader((ROOT / "Logs/phase06/attempts.csv").open(encoding="utf-8"))]
    wall = {}
    for r in ledger:
        if r["status"] == "completed":
            wall[r["plan_id"]] = float(r["wall_seconds"])
    runs, reruns = {}, []
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        s = read(path)
        if s.get("phase") != 6 or not s.get("training_complete"):
            continue
        row = {"run": rel(path.parent), "entry_key": s["entry_key"], "plan_id": s.get("plan_id"),
               "cell": s["entry"]["cell"], "arm": s["entry"]["arm"], "gamma": s["entry"]["gamma"],
               "sealed_test_sha256": s.get("sealed_test_sha256"), "retained_access": s.get("retained_access"),
               "proxy_access": s.get("proxy_access"), "peak_reserved_bytes": s.get("peak_reserved_bytes"),
               "test_metrics_computed": s.get("test_metrics_computed"),
               "wall_seconds": wall.get(s.get("plan_id"))}
        if s["entry"].get("stage") == "P6A":
            row.update(checkpoint=s.get("checkpoint"), checkpoint_sha256=s.get("checkpoint_sha256"),
                       source_run=s["entry"].get("source_run"))
            reruns.append(row)
        else:
            runs[s["entry_key"]] = row
    by_plan = {r["plan_id"]: r for r in runs.values()}
    grid = [by_plan.get(e["plan_id"], {"plan_id": e["plan_id"], "cell": e["cell"], "arm": e["arm"],
                                         "gamma": e["gamma"], "status": "missing"}) for e in plan["entries"]]
    retrains = []
    for path in sorted((ROOT / "Runs/phase6_retrain").glob("*/retrain_summary.json")):
        s = read(path)
        retrains.append({"run": rel(path.parent), "cell": s["cell"], "complete": s.get("complete"),
                         "sealed_test_sha256": s.get("sealed_test_sha256"),
                         "retrain_seconds": s.get("retrain_seconds"), "best_state_sha256": s.get("best_state_sha256")})
    sleep_pid = [r["plan_id"] for r in ledger if (r["cell"], r["arm"], r["gamma"]) == SLEEP and
                 r["status"] == "completed"]
    grid_s = sum(v for k, v in wall.items() if not k.endswith("_ckpt") and k not in sleep_pid)
    rerun_s = sum(v for k, v in wall.items() if k.endswith("_ckpt"))
    retrain_s = sum(r["retrain_seconds"] or 0 for r in retrains if r["complete"])
    peak = max((r["peak_reserved_bytes"] or 0) for r in list(runs.values()) + reruns)
    seal = read(ROOT / "Project_Guides/phase06_selection_seal.json")
    release = ROOT / args.release
    files = INPUTS + [rel(release / "test_endpoints.csv"), rel(release / "release_manifest.json"),
                      rel(release / "claims.json")]
    for a in args.attacks:
        files += [rel(p) for p in sorted((ROOT / a).glob("*.csv")) + sorted((ROOT / a).glob("*.json"))]
    body = {
        "phase": 6,
        "inputs": {f: file_sha256(ROOT / f) for f in files if (ROOT / f).exists()},
        "counts": {"planned_grid": len(plan["entries"]),
                   "completed_grid": sum(1 for g in grid if "run" in g),
                   "missing_grid": [g["plan_id"] for g in grid if "run" not in g],
                   "failed_attempts": [r for r in ledger if r["status"] != "completed"],
                   "retrains_complete": sum(1 for r in retrains if r["complete"]),
                   "attack_reruns": len(reruns),
                   "selections": sum(1 for s in seal["selections"] if s["status"] == "selected"),
                   "no_feasible": [{"cell": s["cell"], "arm": s["arm"]} for s in seal["selections"]
                                   if s["status"] == "no feasible candidate"]},
        "accounting": {"grid_gpu_hours": grid_s / 3600, "grid_excluded_sleep_plan_ids": sleep_pid,
                       "retrain_gpu_hours": retrain_s / 3600, "attack_rerun_gpu_hours": rerun_s / 3600,
                       "total_gpu_hours": (grid_s + retrain_s + rerun_s) / 3600,
                       "peak_reserved_gib": peak / 1024**3,
                       "max_retained_access": max(r["retained_access"] or 0 for r in runs.values()),
                       "max_proxy_access": max(r["proxy_access"] or 0 for r in runs.values()),
                       "any_test_metric_inside_run": any(r["test_metrics_computed"] for r in runs.values())},
        "seal_sha256": seal["seal_sha256"],
        "release": read(release / "release_manifest.json"),
        "grid_runs": grid, "retrains": retrains, "attack_reruns": reruns,
        "attack_outputs": args.attacks,
    }
    if not args.dry_run:
        with OUT.open("x", encoding="utf-8") as s:
            json.dump(body, s, indent=1)
    print(json.dumps({"counts": {k: (v if not isinstance(v, list) else len(v)) for k, v in body["counts"].items()},
                      "accounting": body["accounting"]}, indent=1))


if __name__ == "__main__":
    main()
