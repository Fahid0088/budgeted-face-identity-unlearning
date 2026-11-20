"""Run the frozen Phase 6 plan sequentially on the single GPU.

    python Project_Core/scripts/run_phase6_plan.py --plan Project_Core/configs/phase6_main.json [--only-cells A,B] [--limit N]

Resume rule: an entry is skipped only if a completed run exists whose entry_key (hash of the full resolved config
and the entry) matches exactly. Every attempt is appended to Logs/phase06/attempts.csv; failed and OOM attempts
keep their run folders and logs, and the runner moves on to the next entry.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime

from face_unlearning.artifacts import write_json
from face_unlearning.paths import ROOT
from face_unlearning.train_contribution import entry_key, resolve_config
from face_unlearning.unlearn_base import read_json

LEDGER = ROOT / "Logs/phase06/attempts.csv"
FIELDS = ["time_utc", "plan_id", "cell", "arm", "gamma", "entry_key", "status", "exit_code", "wall_seconds",
          "log_dir", "stem"]


def completed_entries():
    found = {}
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        summary = read_json(path)
        key = summary.get("entry_key")
        meta = path.parent / "metadata.json"
        if key and summary.get("training_complete") and meta.exists() and read_json(meta)["status"] == "completed":
            found[key] = path
    return found


def append(row):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--only-cells", default="")
    parser.add_argument("--only-arms", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    plan = read_json(args.plan)
    config = read_json(ROOT / plan["config"])
    entries = plan["entries"]
    if args.only_cells:
        keep = set(args.only_cells.split(","))
        entries = [e for e in entries if e["cell"] in keep]
    if args.only_arms:
        keep = set(args.only_arms.split(","))
        entries = [e for e in entries if e["arm"] in keep]
    if len({e["plan_id"] for e in plan["entries"]}) != len(plan["entries"]):
        raise ValueError("Duplicate plan IDs")
    out = ROOT / "Logs/phase06" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + f"_{plan['name']}")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "invocation.json", {"argv": sys.argv, "n_selected": len(entries)})
    done = completed_entries()
    started, ran = time.perf_counter(), 0
    for index, entry in enumerate(entries):
        if time.perf_counter() - started > plan["wall_budget_seconds"]:
            print("STOP wall budget reached", flush=True)
            break
        if shutil.disk_usage(ROOT).free < plan["disk_reserve_gib"] * 1024**3:
            print("STOP disk reserve reached", flush=True)
            break
        key = entry_key(resolve_config(config, entry), entry)
        base = {"plan_id": entry["plan_id"], "cell": entry["cell"], "arm": entry["arm"], "gamma": entry["gamma"],
                "entry_key": key, "log_dir": str(out.relative_to(ROOT))}
        if key in done:
            print("REUSE", index + 1, entry["cell"], entry["arm"], entry["gamma"], flush=True)
            continue
        if args.limit and ran >= args.limit:
            break
        stem = f"{index:04d}_{entry['cell']}_{entry['arm']}_g{entry['gamma']}"
        entry_file = out / f"{stem}.entry.json"
        write_json(entry_file, entry)
        command = [sys.executable, "-X", "utf8", "-u", "-m", "face_unlearning.train_contribution",
                   "--config", plan["config"], "--entry", str(entry_file.relative_to(ROOT))]
        print(f"RUN {index + 1}/{len(entries)}", entry["cell"], entry["arm"], "gamma", entry["gamma"], flush=True)
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUTF8="1")
        began = time.perf_counter()
        with ((out / f"{stem}.stdout.log").open("x", encoding="utf-8") as so,
              (out / f"{stem}.stderr.log").open("x", encoding="utf-8") as se):
            code = subprocess.Popen(command, cwd=ROOT, stdout=so, stderr=se, env=env).wait()
        wall = time.perf_counter() - began
        err = (out / f"{stem}.stderr.log").read_text(encoding="utf-8", errors="replace")
        status = "completed" if code == 0 else ("oom" if "out of memory" in err.lower() else "failed")
        append({**base, "time_utc": datetime.now(UTC).isoformat(), "status": status, "exit_code": code,
                "wall_seconds": round(wall, 1), "stem": stem})
        write_json(out / f"{stem}.command.json", {"argv": command, "exit_code": code, "wall_seconds": wall})
        ran += 1
        if code:
            print(f"FAILED ({status}) {stem}; kept, continuing", flush=True)
    print(json.dumps({"ran": ran, "log_dir": str(out.relative_to(ROOT))}), flush=True)


if __name__ == "__main__":
    main()
