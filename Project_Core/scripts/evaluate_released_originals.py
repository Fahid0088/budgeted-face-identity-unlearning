"""Release fixed validation-selected checkpoints, then record test once per model."""

import json
import subprocess
import sys
from datetime import UTC, datetime

from face_unlearning.artifacts import write_json
from face_unlearning.paths import ROOT


def main():
    output = (
        ROOT / "Logs/phase02" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "_test_release")
    )
    output.mkdir(parents=True, exist_ok=False)
    records = []

    def execute(name, arguments):
        command = [sys.executable, *arguments]
        print("COMMAND:", subprocess.list2cmdline(command), flush=True)
        result = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
        )
        (output / (name + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
        (output / (name + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
        records.append({"name": name, "argv": command, "exit_code": result.returncode})
        write_json(output / "commands.json", records)
        print(result.stdout[-7000:])
        print(result.stderr[-3000:], file=sys.stderr)
        if result.returncode:
            raise RuntimeError("Release/evaluation failed; see persisted logs")

    execute("freeze_before_test", ["Project_Core/scripts/release_original_test.py"])
    release_path = ROOT / "Project_Guides/phase02_test_release.json"
    release = json.loads(release_path.read_text())
    for model in release["models"]:
        existing = []
        for path in (ROOT / "Runs/original_evaluation").glob("*/summary.json"):
            old = json.loads(path.read_text())
            if (
                old.get("checkpoint_sha256") == model["checkpoint_sha256"]
                and old.get("split") == "test"
            ):
                metadata = json.loads((path.parent / "metadata.json").read_text())
                if metadata["status"] != "completed":
                    raise ValueError(
                        "Test metrics exist but postprocessing failed; do not recompute automatically"
                    )
                existing.append(str(path))
        if existing:
            records.append({"seed": model["seed"], "reused_test_result": existing})
            write_json(output / "commands.json", records)
            continue
        execute(
            "test_seed_" + str(model["seed"]),
            [
                "-m",
                "face_unlearning.evaluate_original",
                "--checkpoint",
                model["checkpoint"],
                "--split",
                "test",
                "--test-lock",
                str(release_path),
            ],
        )
    write_json(output / "summary.json", {"completed": True, "commands": records})
    print("TEST_EVIDENCE:", output)


if __name__ == "__main__":
    main()
