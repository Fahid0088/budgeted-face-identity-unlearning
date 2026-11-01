"""Save Phase0-specific checks; reuse existing unchanged scientific-test evidence."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    folder = ROOT / "Logs/phase00" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    commands = [
        [sys.executable, "-m", "ruff", "check", "Project_Core"],
        [
            sys.executable,
            "-m",
            "pytest",
            "Project_Core/tests/test_profile_config.py",
            "-q",
            "--junitxml=" + str(folder / "profile_config_tests.xml"),
        ],
        [
            sys.executable,
            "-m",
            "face_unlearning.profile_gpu",
            "--config",
            "Project_Core/configs/phase0_profile.yaml",
        ],
    ]
    results = []
    with (folder / "verification.log").open("w", encoding="utf-8") as log:
        for cmd in commands:
            label = subprocess.list2cmdline(cmd)
            print("COMMAND", label, flush=True)
            log.write("COMMAND " + label + "\n")
            process = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUTF8": "1"},
            )
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
            log.write(f"EXIT_CODE {code}\n")
            results.append({"command": label, "exit_code": code})
            (folder / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            if code:
                raise SystemExit(code)
    print("PHASE0_CHECKS_PASSED", folder, flush=True)


if __name__ == "__main__":
    main()
