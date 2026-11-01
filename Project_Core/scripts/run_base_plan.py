"""Run exactly the explicit pilot/main plan sequentially and preserve child streams."""

import argparse
import os
import subprocess
import sys
from datetime import UTC, datetime

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import ROOT
from face_unlearning.training_state import config_hash
from face_unlearning.unlearn_base import METHODS, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    output = ROOT / "Logs/phase03" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "plan.json",
        {
            "config": config,
            "config_sha256": config_hash(config),
            "script_sha256": file_sha256(__file__),
        },
    )
    commands = []
    for request in config["requests"]:
        for method in METHODS:
            completed = []
            for path in (ROOT / "Runs/base_adaptation").glob("*/summary.json"):
                record = read_json(path)
                if (
                    record.get("training_complete")
                    and record.get("config_sha256") == config_hash(config)
                    and record["request_id"] == request
                    and record["method"] == method
                ):
                    if file_sha256(ROOT / record["checkpoint"]) != record["checkpoint_sha256"]:
                        raise ValueError("Completed artifact modified")
                    completed.append(str(path))
            if completed:
                commands.append({"request": request, "method": method, "reuse": completed[-1]})
                write_json(output / "commands.json", commands)
                print("REUSE", completed[-1], flush=True)
                continue
            cmd = [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                "-m",
                "face_unlearning.unlearn_base",
                "--config",
                args.config,
                "--request",
                request,
                "--method",
                method,
            ]
            name = f"{request}_{method}"
            record = {"argv": cmd, "request": request, "method": method}
            commands.append(record)
            write_json(output / "commands.json", commands)
            print("COMMAND:", subprocess.list2cmdline(cmd), flush=True)
            env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUTF8="1")
            with (
                (output / f"{name}.stdout.log").open("x", encoding="utf-8") as stdout,
                (output / f"{name}.stderr.log").open("x", encoding="utf-8") as stderr,
            ):
                process = subprocess.Popen(cmd, cwd=ROOT, stdout=stdout, stderr=stderr, env=env)
                code = process.wait()
            record["exit_code"] = code
            write_json(output / "commands.json", commands)
            if code:
                raise RuntimeError(f"{name} failed; preserved under {output}")
            print("FINISHED:", name, flush=True)
    write_json(output / "summary.json", {"completed": True, "commands": commands})
    print("EVIDENCE:", output, flush=True)


if __name__ == "__main__":
    main()
