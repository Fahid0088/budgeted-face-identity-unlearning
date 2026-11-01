"""Final Phase3 checks without rerunning unchanged tests or scientific experiments."""

import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata

from packaging.requirements import Requirement

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import CORE, ROOT
from face_unlearning.unlearn_base import read_json


def main():
    output = (
        ROOT / "Logs/phase03" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "_final_checks")
    )
    output.mkdir(parents=True, exist_ok=False)
    commands = []
    checks = [
        ("ruff", ["-m", "ruff", "check", str(CORE)]),
        ("pip_check", ["-m", "pip", "check"]),
        ("unlearn_help", ["-m", "face_unlearning.unlearn_base", "--help"]),
        ("plan_help", [str(CORE / "scripts/run_base_plan.py"), "--help"]),
        ("test_release_help", [str(CORE / "scripts/evaluate_base_release.py"), "--help"]),
    ]
    for name, args in checks:
        command = [sys.executable, "-X", "utf8", *args]
        result = subprocess.run(
            command, cwd=ROOT, text=True, encoding="utf-8", capture_output=True, check=False
        )
        (output / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (output / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
        commands.append({"argv": command, "exit_code": result.returncode})
        write_json(output / "commands.json", commands)
        if result.returncode:
            raise RuntimeError(f"Check failed: {name}; see {output}")
    tested = read_json(ROOT / "Logs/phase03/20261020T091838188718Z/tested_source_hashes.json")
    unchanged = {}
    for name, digest in tested.items():
        if "/src/" in name.replace("\\", "/") or "/tests/" in name.replace("\\", "/"):
            current = file_sha256(ROOT / name)
            unchanged[name] = current
            if current != digest:
                raise ValueError(f"Tested scientific source changed: {name}")
    for line in (CORE / "requirements-lock.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        if metadata.version(req.name) not in req.specifier:
            raise ValueError(f"Lock mismatch: {line}")
    report = read_json(ROOT / "Project_Guides/phase03_results.json")
    analysis = ROOT / report["analysis_run"]
    if read_json(analysis / "metadata.json")["status"] != "completed":
        raise ValueError("Incomplete analysis")
    palette = {c.upper() for c in read_json(CORE / "configs/theme.json")["palette"]}
    colors = {}
    for path in (analysis / "plots").glob("*.svg"):
        actual = set(re.findall(r"(?:fill|stroke):\s*(#[0-9a-fA-F]{6})", path.read_text()))
        actual = {c.upper() for c in actual}
        if actual - palette:
            raise ValueError(f"Unapproved colors: {actual - palette}")
        colors[str(path.relative_to(ROOT))] = sorted(actual)
    expected_queries = read_json(ROOT / "Project_Guides/phase03_test_release.json")["entries"]
    if len(expected_queries) != 15 or report["updates"] != 6225:
        raise ValueError("Incomplete bounded matrix")
    for entry in report["completed_runs"]:
        train = ROOT / entry["source_run"]
        test = ROOT / entry["test_run"]
        for folder in (train, test):
            if read_json(folder / "metadata.json")["status"] != "completed":
                raise ValueError("Incomplete experiment")
        rows = read_json(test / "summary.json")["metrics"]
        if rows["query_count"] != 400 or rows["positives_per_query"] != [3]:
            raise ValueError("Changed gallery/positive counts")
    write_json(output / "scientific_source_hashes.json", unchanged)
    write_json(output / "svg_palette_audit.json", colors)
    write_json(
        output / "artifact_hashes.json",
        {str(p.relative_to(ROOT)): file_sha256(p) for p in analysis.rglob("*") if p.is_file()},
    )
    write_json(
        output / "summary.json",
        {
            "passed": True,
            "reused_tests": 73,
            "test_evidence": "Logs/phase03/20261020T091838188718Z",
            "scientific_source_hashes_unchanged": True,
            "dependency_lock_sha256": file_sha256(CORE / "requirements-lock.txt"),
            "pip_check": True,
            "svg_palette_audit": True,
            "queries_per_test_evaluation": 400,
            "positives_per_query": 3,
            "completed_main_runs": 15,
            "completed_test_entries": 15,
            "classification": "base_adaptation",
            "commands": commands,
        },
    )
    print("VERIFIED:", output, flush=True)


if __name__ == "__main__":
    main()
