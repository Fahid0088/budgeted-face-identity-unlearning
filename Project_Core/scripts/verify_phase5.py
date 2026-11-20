"""Check the Phase5 gate conditions from saved artifacts and write phase05_verification.json."""

import json
from collections import Counter
from pathlib import Path

from face_unlearning.artifacts import write_json
from face_unlearning.paths import ROOT
from face_unlearning.unlearn_base import read_json

SCIENCE_FILES = (
    "train_protected.py",
    "protected_support.py",
    "losses.py",
    "budget.py",
    "unlearn_base.py",
    "metrics.py",
    "unlearning_data.py",
    "unlearning_eval.py",
)
PHASE4_RUN_GLOB = "*K1_low_00*"
SEALED_MARK = "SEALED"
FROZEN_EXTENDED = "fde75ad16323389b8505dbebeec01e8252a2a527a71360b36c6620cecb587149"
STAGE_CAPS = {"0": 2, "A": 20, "B": 45, "C": 40, "D": 40, "E": 9, "F": 25}


def source_map(run):
    hashes = read_json(run / "source_hashes.json")
    return {Path(key.replace("\\", "/")).name: value for key, value in hashes.items()}


def phase4_reference():
    runs = sorted((ROOT / "Runs/budget_baselines").glob(PHASE4_RUN_GLOB))
    for run in reversed(runs):
        if (run / "source_hashes.json").exists():
            return run
    raise FileNotFoundError("No Phase4 run with source hashes")


def development_request(request_id):
    parts = request_id.split("_")
    return parts[0] == "K1" and parts[2] in {"00", "01"}


def check_runs():
    problems, stages, proxy_runs, real_runs = [], Counter(), 0, 0
    runs = sorted((ROOT / "Runs/contribution_pilot").glob("*/summary.json"))
    counted = 0
    for path in runs:
        run = path.parent
        summary = read_json(path)
        if not summary.get("entry_key"):
            continue
        config = read_json(run / "resolved_config.json")
        entry = summary["entry"]
        counted += 1
        name = run.name
        stages[entry["stage"]] += 1
        if config.get("test_allowed") or not config.get("validation_only"):
            problems.append(f"{name}: test not disabled")
        if not development_request(entry["request_id"]):
            problems.append(f"{name}: request outside the firewall")
        rotated = bool(entry.get("rotated_seed42_control"))
        if rotated != (entry["stage"] == "E"):
            problems.append(f"{name}: rotated flag does not match stage")
        if config["original_model_config"]["seed"] != 42:
            problems.append(f"{name}: original seed is not 42")
        if config["extended_bundle_sha256"] != FROZEN_EXTENDED:
            problems.append(f"{name}: unexpected extended bundle")
        text = (run / "resolved_config.json").read_text(encoding="utf-8")
        text += (run / "input_hashes.json").read_text(encoding="utf-8")
        if SEALED_MARK in text:
            problems.append(f"{name}: sealed bundle named in config or inputs")
        if any(run.glob("test_*")):
            problems.append(f"{name}: test output directory present")
        anchors = entry.get("anchors") or {}
        budget = anchors.get("budget", anchors.get("budget_multiple", 0) * 99)
        retained, proxy = summary["retained_access"], summary["proxy_access"]
        if anchors.get("source") == "proxy":
            proxy_runs += 1
            if retained != 0 or proxy != budget:
                problems.append(f"{name}: proxy access {retained}/{proxy} for P{budget}")
        elif anchors.get("source") not in (None, "none"):
            real_runs += 1
            if proxy != 0 or retained != budget:
                problems.append(f"{name}: retained access {retained}/{proxy} for B{budget}")
    over = {s: n for s, n in stages.items() if n > STAGE_CAPS[s]}
    if over:
        problems.append(f"Stage cap exceeded: {over}")
    return {
        "runs_checked": counted,
        "runs_by_stage": dict(sorted(stages.items())),
        "proxy_runs": proxy_runs,
        "real_anchor_runs": real_runs,
        "problems": problems,
    }


def sealed_reads():
    """Only the builder may name the sealed bundle in source."""
    hits = []
    for path in (ROOT / "Project_Core").rglob("*.py"):
        if SEALED_MARK in path.read_text(encoding="utf-8"):
            hits.append(str(path.relative_to(ROOT)))
    return sorted(hits)


def main():
    reference = phase4_reference()
    before, after = source_map(reference), source_map(max(
        (p.parent for p in (ROOT / "Runs/contribution_pilot").glob("*_F_K1_*/summary.json")),
        key=lambda p: p.name,
    ))  # fmt: skip
    science = {
        name: {"phase4": before.get(name), "stage_f": after.get(name), "same": before.get(name) == after.get(name)}
        for name in SCIENCE_FILES
    }
    runs = check_runs()
    result = {
        "phase4_reference_run": str(reference.relative_to(ROOT)),
        "science_files": science,
        "science_files_unchanged": all(v["same"] for v in science.values()),
        **runs,
        "source_files_naming_sealed_bundle": sealed_reads(),
    }
    write_json(ROOT / "Project_Guides/phase05_verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
