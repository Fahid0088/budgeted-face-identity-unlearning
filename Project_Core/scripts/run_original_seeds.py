"""Execute exactly the frozen three original-model seeds, one GPU process at a time."""

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import ROOT
from face_unlearning.training_state import config_hash


def main():
    lock_path = ROOT / "Project_Guides/phase02_training_lock.json"
    lock = json.loads(lock_path.read_text())
    if lock["training_seeds"] != [42, 123, 2026] or not lock["frozen_before_main_training"]:
        raise ValueError("Unexpected seed run plan")
    if shutil.disk_usage(ROOT).free < 8 * 1024**3:
        raise ValueError("Insufficient conservative checkpoint reserve: need8GiB free")
    output = (
        ROOT / "Logs/phase02" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "_main_queue")
    )
    output.mkdir(parents=True, exist_ok=False)
    records = []
    write_json(
        output / "plan.json",
        {
            "lock_sha256": file_sha256(lock_path),
            "script_sha256": file_sha256(__file__),
            "plan": lock,
        },
    )
    for seed in lock["training_seeds"]:
        config_path = ROOT / lock["main_configs"][str(seed)]
        config = json.loads(config_path.read_text())
        expected_config_hash = config_hash(config)
        completed = []
        for summary_path in (ROOT / "Runs/original_model").glob("*/summary.json"):
            summary = json.loads(summary_path.read_text())
            if (
                summary.get("seed") == seed
                and summary.get("training_complete")
                and summary.get("validation_gate", {}).get("passed")
                and summary.get("input_hashes", {}).get("config_sha256") == expected_config_hash
            ):
                completed.append(str(summary_path))
        if completed:
            record = {
                "seed": seed,
                "reused_completed_run": completed[-1],
                "config_sha256": expected_config_hash,
            }
            records.append(record)
            write_json(output / "commands.json", records)
            print("REUSE:", record, flush=True)
            continue
        command = [
            sys.executable,
            "-u",
            "-m",
            "face_unlearning.train_original",
            "--config",
            str(config_path),
        ]
        record = {"seed": seed, "argv": command, "config_sha256": expected_config_hash}
        records.append(record)
        write_json(output / "commands.json", records)
        print("COMMAND:", subprocess.list2cmdline(command), flush=True)
        with (
            (output / f"seed{seed}.stdout.log").open("x", encoding="utf-8") as stdout,
            (output / f"seed{seed}.stderr.log").open("x", encoding="utf-8") as stderr,
        ):
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=stderr,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            for line in process.stdout:
                stdout.write(line)
                stdout.flush()
                print(line, end="", flush=True)
            record["exit_code"] = process.wait()
        write_json(output / "commands.json", records)
        if record["exit_code"]:
            raise RuntimeError(
                f"Seed{seed} failed; preserve logs and do not launch subsequent seeds"
            )
    write_json(output / "summary.json", {"queue_completed": True, "commands": records})
    print("QUEUE_EVIDENCE:", output)


if __name__ == "__main__":
    main()
