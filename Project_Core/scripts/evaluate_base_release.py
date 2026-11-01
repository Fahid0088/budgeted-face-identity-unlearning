"""Freeze all fixed endpoints before test, then evaluate only exact released hashes."""

import argparse
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_protocol import read_csv
from face_unlearning.paths import ROOT
from face_unlearning.training_backend import build_model
from face_unlearning.training_data import identity_mapping
from face_unlearning.training_state import config_hash
from face_unlearning.unlearn_base import METHODS, read_json, verify_inputs
from face_unlearning.unlearning_data import CachedDataset
from face_unlearning.unlearning_eval import evaluate, summarize_evaluation


def freeze(config_path):
    config = read_json(config_path)
    if config["stage"] != "main_source_endpoints":
        raise ValueError("Test release requires explicit main plan, never pilot")
    verify_inputs(config)
    records = []
    for request in config["requests"]:
        for method in METHODS:
            found = []
            for path in (ROOT / "Runs/base_adaptation").glob("*/summary.json"):
                row = read_json(path)
                if (
                    row["config_sha256"] == config_hash(config)
                    and row["request_id"] == request
                    and row["method"] == method
                    and row["training_complete"]
                ):
                    found.append((path, row))
            if len(found) != 1:
                raise ValueError(f"Need exactly one completed paired run: {request}/{method}")
            path, row = found[0]
            if file_sha256(ROOT / row["checkpoint"]) != row["checkpoint_sha256"]:
                raise ValueError("Checkpoint hash differs")
            records.append(
                {
                    "request_id": request,
                    "method": method,
                    "source_run": str(path.parent.relative_to(ROOT)),
                    "checkpoint": row["checkpoint"],
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "steps": row["steps"],
                    "original_sha256": row["original_sha256"],
                }
            )
    release = {
        "version": "phase03-fixed-source-endpoints-v1",
        "classification": "base_adaptation",
        "frozen_before_test": True,
        "config_path": str(Path(config_path).relative_to(ROOT))
        if Path(config_path).is_absolute()
        else str(config_path),
        "config_sha256": config_hash(config),
        "checkpoint_policy": "all fixed source endpoints; no validation selection",
        "test_feedback_used": False,
        "entries": records,
    }
    path = ROOT / "Project_Guides/phase03_test_release.json"
    if path.exists():
        if read_json(path) != release:
            raise ValueError("Release immutable; cannot overwrite")
    else:
        write_json(path, release)
    print("FROZEN:", path, file_sha256(path), flush=True)
    return path


def evaluate_entry(release_path, request_id, method):
    release = read_json(release_path)
    if not release["frozen_before_test"] or release["test_feedback_used"]:
        raise ValueError("Unsealed test release")
    config = read_json(ROOT / release["config_path"])
    if config_hash(config) != release["config_sha256"]:
        raise ValueError("Changed config after release")
    entry = next(
        e for e in release["entries"] if e["method"] == method and e["request_id"] == request_id
    )
    bundle, _ = verify_inputs(config)
    if file_sha256(ROOT / entry["checkpoint"]) != entry["checkpoint_sha256"]:
        raise ValueError("Unreleased checkpoint bytes")
    requests = read_json(bundle / "requests.json")
    request = next(r for r in requests if r["request_id"] == request_id)
    forgotten = set(request["forgotten_identities"])
    groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
    release_hash = file_sha256(release_path)
    for path in (ROOT / "Runs/base_evaluation").glob("*/summary.json"):
        row = read_json(path)
        if (
            row["release_sha256"] == release_hash
            and row["method"] == method
            and row["request_id"] == request_id
        ):
            print("REUSE:", path, flush=True)
            return
    torch.set_num_threads(config["threads"])
    resolved = {
        "classification": "base_adaptation",
        "split": "test",
        "release_sha256": release_hash,
        **entry,
    }
    original_eval = (
        ROOT
        / "Runs/original_evaluation/20261019T173350633329Z_original_seed42_test_c0e780/evaluation"
    )
    if (
        read_json(original_eval.parent / "input_hashes.json")["checkpoint_sha256"]
        != config["original_sha256"]
    ):
        raise ValueError("Original cached test checkpoint mismatch")
    with Run(f"{request_id}_{method}_test", resolved, "base_evaluation") as run:
        write_json(run.path / "resolved_config.json", resolved)
        write_json(
            run.path / "input_hashes.json",
            {
                "release_sha256": release_hash,
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "manifests": read_json(bundle / "hashes.json"),
                "original_cached_evaluation": str(original_eval.relative_to(ROOT)),
                "original_per_identity_sha256": file_sha256(original_eval / "per_identity.csv"),
            },
        )
        output = run.path / "evaluation"
        if method == "Original":
            shutil.copytree(original_eval, output)
            subsets = summarize_evaluation(output, forgotten, groups, original_eval)
            metrics = read_json(output / "metrics.json")
            metrics["evaluation_seconds"] = 0.0
            profile = {
                "source": "reused sealed Phase2 original evaluation; no new model/image access"
            }
        else:
            saved = torch.load(ROOT / entry["checkpoint"], map_location="cpu", weights_only=False)
            original_config = saved["config"]["original_model_config"]
            model = build_model(original_config, initialize=False).to(original_config["device"])
            model.load_state_dict(saved["model"], strict=True)
            del saved
            dataset = CachedDataset(
                read_csv(bundle / "test.csv"),
                ROOT / config["image_root"],
                identity_mapping(bundle),
                original_config["preprocessing"],
                training=False,
            )
            torch.cuda.reset_peak_memory_stats()
            metrics, subsets = evaluate(
                model, dataset, groups, original_config, output, forgotten, original_eval
            )
            profile = dataset.profile()
            profile["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            profile["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        summary = {
            **resolved,
            "release_sha256": release_hash,
            "metrics": metrics,
            "subsets": subsets,
            "profile": profile,
            "test_evaluation_complete": True,
        }
        write_json(run.path / "summary.json", summary)
        run.metric(entry["steps"], event="fixed_endpoint_test", subsets=subsets)
        print("TEST:", request_id, method, subsets["forgotten"], subsets["retained"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--release")
    parser.add_argument("--request")
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    if args.request:
        evaluate_entry(Path(args.release), args.request, args.method)
        return
    if not args.config:
        parser.error("--config required to freeze and evaluate a complete plan")
    release_path = freeze(args.config)
    release = read_json(release_path)
    logs = ROOT / "Logs/phase03" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "_test")
    logs.mkdir(parents=True, exist_ok=False)
    commands = []
    for entry in release["entries"]:
        request, method = entry["request_id"], entry["method"]
        command = [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            __file__,
            "--release",
            str(release_path),
            "--request",
            request,
            "--method",
            method,
        ]
        print("COMMAND:", subprocess.list2cmdline(command), flush=True)
        record = {"argv": command}
        commands.append(record)
        write_json(logs / "commands.json", commands)
        with (
            (logs / f"{request}_{method}.stdout.log").open("x", encoding="utf-8") as stdout,
            (logs / f"{request}_{method}.stderr.log").open("x", encoding="utf-8") as stderr,
        ):
            code = subprocess.call(command, cwd=ROOT, stdout=stdout, stderr=stderr)
        record["exit_code"] = code
        write_json(logs / "commands.json", commands)
        if code:
            raise RuntimeError(f"Test evaluation failed; see {logs}")
    print("EVIDENCE:", logs, flush=True)


if __name__ == "__main__":
    main()
