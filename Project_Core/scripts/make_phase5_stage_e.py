"""Write Stage E configs: three seed 42 originals first, then the five no-repair plan entries."""

import argparse
import json

from face_unlearning.paths import ROOT
from face_unlearning.unlearn_base import read_json

BASE = "Data/manifests/celeba100_5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac"
CONDITIONS = {
    "rot1": {
        "bundle": "Data/manifests/celeba100_839338933ecdca515e51cb2a9473d6a5390946c3f1898118d06cf6bbca39399a",
        "condition": "imbalanced",
    },
    "rot2": {
        "bundle": "Data/manifests/celeba100_640babf59625c0f0cd2212df68e88edfc3cc5594703208a797c157e77e6fb6ce",
        "condition": "imbalanced",
    },
    "balanced": {"bundle": BASE, "condition": "balanced"},
}
# Request ids inside the rotated bundles, from the bundle preparation summary.
RUNS = (
    ("rot1", "K1_high_01", "base_low_target_n16"),
    ("rot1", "K1_high_00", "base_medium_target_n16"),
    ("rot1", "K1_low_00", "base_high_target_n4"),
    ("rot2", "K1_medium_00", "base_low_target_n8"),
    ("rot2", "K1_low_00", "base_medium_target_n4"),
)
BASE_MARGIN = {"kind": "base", "m0": 0.2}
A_STEPS = [20, 25, 30, 35, 40, 50, 100, 250, 500]


def write(name, value):
    path = ROOT / "Project_Core/configs" / name
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(name)


def originals():
    template = read_json(ROOT / "Project_Core/configs/original_seed_42.json")
    for name, spec in CONDITIONS.items():
        write(
            f"phase5_original_{name}.json",
            {
                **template,
                "classification": f"phase5_count_control_{name}",
                "stage": "pilot",
                "manifest_bundle": spec["bundle"],
                "condition": spec["condition"],
            },
        )


def trained():
    """The completed Stage E originals, keyed by condition. Fails when one is missing."""
    found = {}
    for path in sorted((ROOT / "Runs/original_pilot").glob("*/summary.json")):
        summary = read_json(path)
        for name in CONDITIONS:
            if summary.get("classification") == f"phase5_count_control_{name}":
                if not summary["training_complete"]:
                    continue
                found[name] = {"run": path.parent, "summary": summary}
    missing = set(CONDITIONS) - set(found)
    if missing:
        raise FileNotFoundError(f"Stage E originals missing: {sorted(missing)}")
    return found


def plan():
    found = trained()
    entries = []
    for name, request_id, arm in RUNS:
        summary = found[name]["summary"]
        checkpoint = found[name]["run"] / "checkpoints" / summary["best_checkpoint"].replace("\\", "/").rsplit("/", 1)[1]
        entries.append(
            {
                "stage": "E",
                "arm": f"{name}_{arm}",
                "request_id": request_id,
                "protocol": "no_pilot",
                "margin": BASE_MARGIN,
                "forget_aug": False,
                "anchors": {"source": "none"},
                "gamma": 0.0,
                "evaluate_steps": A_STEPS,
                "rotated_seed42_control": True,
                "overrides": {
                    "manifest_bundle": CONDITIONS[name]["bundle"],
                    "bundle_sha256": summary["input_hashes"]["bundle_sha256"],
                    "split_sha256": summary["input_hashes"]["split_sha256"],
                    "original_checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
                    "original_sha256": summary["best_checkpoint_sha256"],
                    "rotation_name": name,
                },
            }
        )
    write(
        "phase5_stage_e.json",
        {
            "name": "stage_e",
            "config": "Project_Core/configs/contribution_main.json",
            "run_cap": 5,
            "wall_budget_seconds": 1800,
            "disk_reserve_gib": 5,
            "entries": entries,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("originals", "plan"), required=True)
    args = parser.parse_args()
    originals() if args.step == "originals" else plan()


if __name__ == "__main__":
    main()
