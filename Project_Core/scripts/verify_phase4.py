"""Persist Phase4 lint/tests/help and optionally real GPU software checks."""

import argparse
import subprocess
import sys
from datetime import UTC, datetime

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import CORE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-check", action="store_true")
    args = parser.parse_args()
    output = ROOT / "Logs/phase04" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    commands = [
        ("ruff", ["-m", "ruff", "check", str(CORE)]),
        (
            "pytest",
            ["-m", "pytest", str(CORE / "tests"), "-q", "--junitxml=" + str(output / "pytest.xml")],
        ),
        ("train_help", ["-m", "face_unlearning.train_protected", "--help"]),
    ]
    if args.runtime_check:
        commands.append(("runtime_check", [str(CORE / "scripts/verify_training_runtime.py")]))
    records = []
    for name, arguments in commands:
        cmd = [sys.executable, *arguments]
        print("COMMAND:", subprocess.list2cmdline(cmd), flush=True)
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
        )
        (output / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (output / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
        record = {"name": name, "argv": cmd, "exit_code": result.returncode}
        records.append(record)
        write_json(output / "commands.json", records)
        print(result.stdout[-6000:])
        print(result.stderr[-3000:], file=sys.stderr)
        if result.returncode:
            write_json(output / "summary.json", {"passed": False, "commands": records})
            raise RuntimeError("Verification failed; see persisted logs")
    hashes = {
        str(p.relative_to(ROOT)): file_sha256(p)
        for pattern in ("src/**/*.py", "tests/*.py", "scripts/*.py", "configs/*")
        for p in CORE.glob(pattern)
        if p.is_file()
    }
    write_json(output / "tested_source_hashes.json", hashes)
    write_json(
        output / "summary.json",
        {"passed": True, "commands": records, "runtime_check_requested": args.runtime_check},
    )
    print("EVIDENCE:", output)


if __name__ == "__main__":
    main()
