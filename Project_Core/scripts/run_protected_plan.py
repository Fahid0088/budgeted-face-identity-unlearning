"""Execute an explicit bounded protected-baseline plan with saved subprocess streams."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import ROOT
from face_unlearning.training_state import config_hash
from face_unlearning.unlearn_base import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    plan = read_json(args.plan)
    config = read_json(ROOT / plan["config"])
    digest = config_hash(config)
    if plan["config_sha256"] != digest:
        raise ValueError("Plan/config changed")
    output = ROOT / "Logs/phase04" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "_queue")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    commands = []
    start = time.perf_counter()
    for index, entry in enumerate(plan["entries"]):
        if time.perf_counter() - start > plan["wall_budget_seconds"]:
            raise RuntimeError("Queue measured wall budget exceeded; completed artifacts preserved")
        if shutil.disk_usage(ROOT).free < plan["disk_reserve_gib"] * 1024**3:
            raise RuntimeError("Disk reserve reached; preserve existing artifacts")
        found = []
        for path in (ROOT / "Runs/budget_baselines").glob("*/summary.json"):
            s = read_json(path)
            if (
                s["config_sha256"] == digest
                and all(s[k] == v for k, v in entry.items())
                and s["training_complete"]
                and read_json(path.parent / "metadata.json")["status"] == "completed"
            ):
                found.append((path, s))
        if found:
            path, s = found[-1]
            if file_sha256(ROOT / s["checkpoint"]) != s["checkpoint_sha256"]:
                raise ValueError("Reused checkpoint changed")
            commands.append({"entry": entry, "reused_summary": str(path.relative_to(ROOT))})
            write_json(output / "commands.json", commands)
            print("REUSE", index + 1, entry, flush=True)
            continue
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "face_unlearning.train_protected",
            "--config",
            plan["config"],
            "--request",
            entry["request_id"],
            "--method",
            entry["method"],
            "--gamma",
            str(entry["gamma"]),
            "--budget-multiple",
            str(entry["budget_multiple"]),
            "--protocol",
            entry["protocol"],
        ]
        record = {"entry": entry, "argv": cmd}
        commands.append(record)
        write_json(output / "commands.json", commands)
        print(f"RUN {index + 1}/{len(plan['entries'])}", entry, flush=True)
        stem = f"{index:03d}_{entry['request_id']}_{entry['method']}_B{entry['budget_multiple']}_g{entry['gamma']}"
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUTF8="1")
        began = time.perf_counter()
        with (
            (output / f"{stem}.stdout.log").open("x", encoding="utf-8") as stdout,
            (output / f"{stem}.stderr.log").open("x", encoding="utf-8") as stderr,
        ):
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=stdout, stderr=stderr, env=env)
            code = process.wait()
        record.update(exit_code=code, wall_seconds=time.perf_counter() - began)
        write_json(output / "commands.json", commands)
        if code:
            raise RuntimeError(f"Child failed; preserved in {output}")
        print("DONE", index + 1, "seconds", round(record["wall_seconds"], 2), flush=True)
    write_json(
        output / "summary.json",
        {"passed": True, "wall_seconds": time.perf_counter() - start, "commands": commands},
    )
    print("EVIDENCE", output, flush=True)


if __name__ == "__main__":
    main()
