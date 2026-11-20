"""Run an explicit Phase5 plan one GPU process at a time; reuse only exact completed entries."""

import argparse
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


def completed_entries():
    found = {}
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        summary = read_json(path)
        key = summary.get("entry_key")
        if (
            key
            and summary.get("training_complete")
            and read_json(path.parent / "metadata.json")["status"] == "completed"
        ):
            found[key] = path
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    plan = read_json(args.plan)
    config = read_json(ROOT / plan["config"])
    output = ROOT / "Logs/phase05" / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + f"_{plan['name']}"
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    if len(plan["entries"]) > plan["run_cap"]:
        raise ValueError("Plan exceeds its declared run cap")
    done = completed_entries()
    records = []
    start = time.perf_counter()
    for index, entry in enumerate(plan["entries"]):
        if time.perf_counter() - start > plan["wall_budget_seconds"]:
            raise RuntimeError("Wall budget exceeded; completed artifacts preserved")
        if shutil.disk_usage(ROOT).free < plan["disk_reserve_gib"] * 1024**3:
            raise RuntimeError("Disk reserve reached; existing artifacts preserved")
        key = entry_key(resolve_config(config, entry), entry)
        if key in done:
            records.append({"entry": entry, "reused": str(done[key].relative_to(ROOT))})
            write_json(output / "commands.json", records)
            print("REUSE", index + 1, entry["request_id"], entry["arm"], flush=True)
            continue
        stem = f"{index:03d}_{entry['request_id']}_{entry['arm']}_g{entry['gamma']}"
        entry_file = output / f"{stem}.entry.json"
        write_json(entry_file, entry)
        command = [
            sys.executable, "-X", "utf8", "-u", "-m", "face_unlearning.train_contribution",
            "--config", plan["config"], "--entry", str(entry_file.relative_to(ROOT)),
        ]  # fmt: skip
        record = {"entry": entry, "argv": command, "entry_key": key}
        records.append(record)
        write_json(output / "commands.json", records)
        print(f"RUN {index + 1}/{len(plan['entries'])}", entry["request_id"], entry["arm"],
              "gamma", entry["gamma"], flush=True)  # fmt: skip
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUTF8="1")
        began = time.perf_counter()
        with (
            (output / f"{stem}.stdout.log").open("x", encoding="utf-8") as stdout,
            (output / f"{stem}.stderr.log").open("x", encoding="utf-8") as stderr,
        ):
            code = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, env=env).wait()
        record.update(exit_code=code, wall_seconds=time.perf_counter() - began)
        write_json(output / "commands.json", records)
        if code:
            raise RuntimeError(f"Child failed; preserved in {output}")
        print("DONE", index + 1, "seconds", round(record["wall_seconds"], 1), flush=True)
    write_json(
        output / "summary.json",
        {"passed": True, "wall_seconds": time.perf_counter() - start, "commands": records},
    )
    print("EVIDENCE", output, flush=True)


if __name__ == "__main__":
    main()
