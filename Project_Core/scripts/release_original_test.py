"""Freeze validation-selected original checkpoints before opening test; never uses test scores."""

import json
import sys

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.paths import ROOT
from face_unlearning.training_state import config_hash


def collect_models():
    lock = json.loads((ROOT / "Project_Guides/phase02_training_lock.json").read_text())
    models = []
    for seed in lock["training_seeds"]:
        expected = json.loads((ROOT / lock["main_configs"][str(seed)]).read_text())
        matches = []
        for path in (ROOT / "Runs/original_model").glob("*/summary.json"):
            summary = json.loads(path.read_text())
            if (
                summary.get("seed") == seed
                and summary.get("training_complete")
                and summary.get("input_hashes", {}).get("config_sha256") == config_hash(expected)
            ):
                matches.append((path, summary))
        if len(matches) != 1:
            raise ValueError(
                f"Need exactly one completed frozen-config original for seed{seed}; found{len(matches)}"
            )
        path, summary = matches[0]
        if not summary["validation_gate"]["passed"]:
            raise ValueError(f"Seed{seed} failed validation; test remains sealed")
        checkpoint = summary["best_checkpoint"]
        checkpoint_hash = file_sha256(checkpoint)
        if checkpoint_hash != summary["best_checkpoint_sha256"]:
            raise ValueError("Selected checkpoint file changed")
        models.append(
            {
                "seed": seed,
                "run": str(path.parent.relative_to(ROOT)),
                "checkpoint": checkpoint,
                "checkpoint_sha256": checkpoint_hash,
                "selected_epoch": summary["best_epoch"],
                "validation": summary["validation"],
            }
        )
    return lock, models


def main():
    lock, models = collect_models()
    target = ROOT / "Project_Guides/phase02_test_release.json"
    registry = {
        "version": "original-test-release-v1",
        "frozen_before_test": True,
        "training_template_sha256": lock["training_template_sha256"],
        "selection_rule": "minimum group validation mAP; overall-mAP then earliest-epoch ties",
        "test_feedback_used": False,
        "models": models,
        "allowed_checkpoint_sha256": [m["checkpoint_sha256"] for m in models],
    }
    if target.exists():
        if json.loads(target.read_text()) != registry:
            raise ValueError("Existing immutable test release differs; never overwrite")
    else:
        write_json(target, registry)
    print(json.dumps(registry, indent=2))
    print("Release registry:", target, "SHA256:", file_sha256(target))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
