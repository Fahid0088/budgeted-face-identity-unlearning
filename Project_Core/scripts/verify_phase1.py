"""Persist the actual commands, all outputs and independent Phase1 verification evidence."""

import subprocess
import sys
from datetime import UTC, datetime

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import CORE, ROOT


def main():
    output = ROOT / "Logs/phase01" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    commands = [
        ("ruff", ["-m", "ruff", "check", str(CORE)], [0]),
        (
            "pytest",
            ["-m", "pytest", str(CORE / "tests"), "-q", "--junitxml=" + str(output / "pytest.xml")],
            [0],
        ),
        ("prepare_help", ["-m", "face_unlearning.prepare_data", "--help"], [0]),
        ("acquisition_help", [str(CORE / "scripts/acquire_celeba.py"), "--help"], [0]),
        ("input_inspection", ["-m", "face_unlearning.prepare_data", "inspect"], [0, 2]),
    ]
    for name, arguments, accepted in commands:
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
        (output / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (output / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
        print(result.stdout[-5000:])
        if result.stderr:
            print(result.stderr[-3000:], file=sys.stderr)
        record = {
            "name": name,
            "argv": command,
            "powershell_command": subprocess.list2cmdline(command),
            "exit_code": result.returncode,
            "accepted_exit_codes": accepted,
            "passed": result.returncode in accepted,
        }
        records.append(record)
        write_json(output / "commands.json", records)
    hashes = {
        str(p.relative_to(ROOT)): file_sha256(p)
        for pattern in ("src/**/*.py", "tests/*.py", "scripts/*.py", "configs/*")
        for p in CORE.glob(pattern)
        if p.is_file()
    }
    write_json(output / "tested_source_hashes.json", hashes)
    write_json(
        output / "summary.json",
        {
            "checks_passed": all(r["passed"] for r in records),
            "classification": "independent software checks, not real research findings",
            "real_data_gate": "not established by tests; inspect data_audit.json",
            "commands": records,
        },
    )
    print("EVIDENCE:", output)
    return 0 if all(r["passed"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
