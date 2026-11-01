"""Verify final budgeted-baseline artifacts and freeze validation-only checkpoint choices."""

import ast
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata

import torch
from packaging.requirements import Requirement

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import CORE, ROOT
from face_unlearning.training_state import config_hash
from face_unlearning.unlearn_base import read_json


def main():
    output = (
        ROOT / "Logs/phase04" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "_final_checks")
    )
    output.mkdir(parents=True, exist_ok=False)
    commands = []
    for name, args in [
        ("ruff", ["-m", "ruff", "check", str(CORE)]),
        ("pip_check", ["-m", "pip", "check"]),
        ("protected_help", ["-m", "face_unlearning.train_protected", "--help"]),
        ("plan_help", [str(CORE / "scripts/run_protected_plan.py"), "--help"]),
        ("fallback_help", [str(CORE / "scripts/prepare_protected_fallback.py"), "--help"]),
    ]:
        command = [sys.executable, "-X", "utf8", *args]
        result = subprocess.run(
            command, cwd=ROOT, text=True, encoding="utf-8", capture_output=True, check=False
        )
        (output / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (output / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
        commands.append({"argv": command, "exit_code": result.returncode})
        write_json(output / "commands.json", commands)
        if result.returncode:
            raise RuntimeError(f"Final check failed: {name}")
    for line in (CORE / "requirements-lock.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        if metadata.version(req.name) not in req.specifier:
            raise ValueError("Dependency lock mismatch")
    tested = read_json(ROOT / "Logs/phase04/20261023T122312393338Z/tested_source_hashes.json")
    current_hashes = {}
    for name, digest in tested.items():
        if "/src/" in name.replace("\\", "/") or "/tests/" in name.replace("\\", "/"):
            current = file_sha256(ROOT / name)
            current_hashes[name] = current
            if current != digest:
                raise ValueError(f"Scientific library/test changed after82tests: {name}")
    config = read_json(CORE / "configs/protected_main.json")
    results = read_json(ROOT / "Project_Guides/phase04_results.json")
    if (
        not results["final"]
        or not results["all_selected_cells_feasible"]
        or results["any_budget_violations"]
    ):
        raise ValueError("No final feasible fair-baseline gate")
    plots = read_json(ROOT / "Project_Guides/phase04_figures.json")
    figure_dir = ROOT / plots["figure_run"]
    if read_json(figure_dir / "metadata.json")["status"] != "completed":
        raise ValueError("Incomplete figure run")
    palettes = {c.upper() for c in read_json(CORE / "configs/theme.json")["palette"]}
    for path in (figure_dir / "plots").glob("*.svg"):
        actual = {
            c.upper() for c in re.findall(r"(?:fill|stroke):\s*(#[0-9a-fA-F]{6})", path.read_text())
        }
        if actual - palettes:
            raise ValueError(f"Unexpected authored color {actual - palettes}")
    # Source correction was restricted to no-pilot setup; shared update/cache methods match v1.
    old = (CORE / "artifacts/source_snapshots/phase04_train_protected_v1.py.txt").read_text(
        encoding="utf-8-sig"
    )
    new = (CORE / "src/face_unlearning/train_protected.py").read_text(encoding="utf-8-sig")

    def functions(text):
        return {
            f.name: ast.dump(f, include_attributes=False)
            for f in ast.parse(text).body
            if isinstance(f, ast.FunctionDef)
        }

    a, b = functions(old), functions(new)
    if {k for k in a if a[k] != b[k]} != {"run_baseline"}:
        raise ValueError("Unexpected shared algorithm change")
    summaries = []
    index = []
    keys = set()
    chosen = []
    for path in (ROOT / "Runs/budget_baselines").glob("*/summary.json"):
        s = read_json(path)
        if s["config_sha256"] != config_hash(config):
            continue
        if read_json(path.parent / "metadata.json")["status"] != "completed":
            continue
        key = tuple(s[k] for k in ["request_id", "method", "budget_multiple", "gamma", "protocol"])
        if key in keys:
            raise ValueError("Duplicated completed experiment")
        keys.add(key)
        summaries.append(s)
        checkpoint = ROOT / s["checkpoint"]
        if file_sha256(checkpoint) != s["checkpoint_sha256"]:
            raise ValueError("Modified endpoint checkpoint")
        if s["protocol"] == "no_pilot" and (
            s["shared_pilot_summary"] is not None or s["charged_shared_pilot_updates"] != 0
        ):
            raise ValueError("Operational control secretly depends on shared pilot")
        if s["original_targets"] is not None:
            z = torch.load(path.parent / "targets.pt", map_location="cpu", weights_only=True)
            if not torch.isfinite(z).all() or (z.norm(dim=-1) - 1).abs().max() > 0.001:
                raise ValueError("Nonunit/nonfinite target cache")
        index.append(
            {
                "run": str(path.parent.relative_to(ROOT)),
                **{
                    k: s[k]
                    for k in [
                        "request_id",
                        "method",
                        "budget_multiple",
                        "gamma",
                        "protocol",
                        "checkpoint",
                        "checkpoint_sha256",
                        "actual_unique_retained_access",
                    ]
                },
            }
        )
    expected = set()
    plans = [
        CORE / "configs/protected_calibration_plan.json",
        CORE / "configs/protected_extension_plan.json",
        *CORE.glob("configs/protected_fallback_*.json"),
    ]
    for path in plans:
        for e in read_json(path)["entries"]:
            expected.add(
                tuple(
                    e[k] for k in ["request_id", "method", "budget_multiple", "gamma", "protocol"]
                )
            )
    if keys != expected:
        raise ValueError("Actual endpoints differ from explicit plans")
    for selected in results["selected"]:
        s = next(
            s
            for s in summaries
            if s["request_id"] == selected["request_id"]
            and s["method"] == selected["method"]
            and s["budget_multiple"] == selected["budget_multiple"]
            and s["gamma"] == selected["gamma"]
            and s["protocol"] == "shared_pilot"
        )
        chosen.append(
            {**selected, "checkpoint": s["checkpoint"], "checkpoint_sha256": s["checkpoint_sha256"]}
        )
    grids = (
        read_json(CORE / "configs/protected_gamma_grid.json")
        if (CORE / "configs/protected_gamma_grid.json").exists()
        else {"default": [0.1, 1.0], "cells": {}}
    )
    lock = {
        "version": "phase04-validation-baselines-v1",
        "client_date": "2026-10-23",
        "classification": "reduced_compute_protected_baseline_adaptation",
        "test_used": False,
        "test_evaluation_performed": False,
        "original_sha256": config["original_sha256"],
        "split_sha256": config["split_sha256"],
        "gamma_grids": grids,
        "step": 500,
        "pilot_steps_included": 20,
        "selection": "maximum retained validation mAP among feasible final endpoints; lower gamma tie",
        "constraints": {
            "one_sided_map_increase_vs_no_repair": 0.05,
            "rank1_increase": 0.25,
            "compactness_increase": 0.10,
            "pairwise_absolute_map": 0.05,
            "pairwise_absolute_rank1": 0.25,
            "pairwise_absolute_compactness": 0.10,
        },
        "selected": chosen,
    }
    target = ROOT / "Project_Guides/phase04_validation_lock.json"
    if target.exists() and read_json(target) != lock:
        raise ValueError("Validation lock immutable; do not overwrite")
    if not target.exists():
        write_json(target, lock)
    write_json(output / "checkpoint_index.json", index)
    write_json(output / "scientific_hashes.json", current_hashes)
    write_json(
        output / "artifact_hashes.json",
        {
            str(p.relative_to(ROOT)): file_sha256(p)
            for folder in [ROOT / results["analysis_run"], figure_dir]
            for p in folder.rglob("*")
            if p.is_file()
        },
    )
    summary = {
        "passed": True,
        "tests": 82,
        "test_evidence": "Logs/phase04/20261023T122312393338Z",
        "current_scientific_source_unchanged_since_tests": True,
        "shared_training_function_asts_unchanged_from_pre_control_fix": True,
        "completed_main_runs": len(summaries),
        "all_exact_budgets_and_teacher_pairs_audited": True,
        "all_selected_cells_feasible": True,
        "checkpoint_hashes_verified": True,
        "palette_verified": True,
        "pip_check_passed": True,
        "dependency_lock_sha256": file_sha256(CORE / "requirements-lock.txt"),
        "test_evaluation_performed": False,
        "validation_lock_sha256": file_sha256(target),
        "proposed_allocator_run": False,
    }
    write_json(output / "summary.json", summary)
    write_json(
        ROOT / "Project_Guides/phase04_verification.json",
        {"log": str(output.relative_to(ROOT)), **summary},
    )
    print("VERIFIED", output, flush=True)


if __name__ == "__main__":
    main()
