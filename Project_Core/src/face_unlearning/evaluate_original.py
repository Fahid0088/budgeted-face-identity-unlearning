"""Evaluate one validation-selected checkpoint; test requires a frozen release registry."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from matplotlib import pyplot as plt

from .artifacts import Run, file_sha256, write_json
from .data_protocol import read_csv, validate_bundle
from .paths import ROOT
from .reproducibility import seed_everything
from .theme import apply_theme, save_figure
from .training_backend import build_model
from .training_data import ManifestDataset, identity_mapping
from .training_eval import evaluate_model
from .training_state import config_hash


def check_test_release(config, checkpoint_hash, release):
    if config["stage"] != "original" or not release.get("frozen_before_test"):
        raise ValueError("Only original models under a pre-test frozen protocol may access test")
    template = {k: v for k, v in config.items() if k not in {"seed", "stage", "protocol_lock"}}
    if config_hash(template) != release["training_template_sha256"]:
        raise ValueError("Test release protocol differs from checkpoint")
    if checkpoint_hash not in release["allowed_checkpoint_sha256"]:
        raise ValueError("Checkpoint not in frozen validation-selected test release")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--test-lock", type=Path)
    args = parser.parse_args()
    checkpoint_hash = file_sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config_hash(config) != checkpoint["config_sha256"]:
        raise ValueError("Checkpoint config integrity failed")
    if args.split == "test":
        if args.test_lock is None:
            raise ValueError("Test split is sealed until --test-lock is supplied")
        check_test_release(config, checkpoint_hash, json.loads(args.test_lock.read_text()))
    torch.set_num_threads(config["threads"])
    seed_everything(config["seed"])
    eval_config = {
        "training_config": config,
        "checkpoint_sha256": checkpoint_hash,
        "split": args.split,
        "test_lock_sha256": file_sha256(args.test_lock) if args.test_lock else None,
    }
    with Run(
        f"original_seed{config['seed']}_{args.split}", eval_config, "original_evaluation"
    ) as run:
        write_json(run.path / "resolved_config.json", eval_config)
        if args.split == "test":
            for previous in (ROOT / "Runs/original_evaluation").glob("*/summary.json"):
                old = json.loads(previous.read_text())
                if old.get("checkpoint_sha256") == checkpoint_hash and old.get("split") == "test":
                    raise ValueError(f"This checkpoint already has a test evaluation: {previous}")
        bundle = ROOT / config["manifest_bundle"]
        validated = validate_bundle(bundle)
        protocol = json.loads((bundle / "protocol.json").read_text())
        if checkpoint["split_sha256"] != protocol["split_sha256"]:
            raise ValueError("Checkpoint data split changed")
        rows = read_csv(bundle / f"{args.split}.csv")
        groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
        dataset = ManifestDataset(
            rows, ROOT / config["image_root"], identity_mapping(bundle), config["preprocessing"]
        )
        model = build_model(config, initialize=False).to(config["device"])
        model.load_state_dict(checkpoint["model"], strict=True)
        if config["device"] == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = evaluate_model(model, dataset, groups, config, run.path / "evaluation")
        for name in ["per_query.csv", "per_identity.csv", "per_group.csv"]:
            shutil.copyfile(run.path / "evaluation" / name, run.path / "tables" / name)
        summary = {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "seed": config["seed"],
            "split": args.split,
            "metrics": result,
            "bundle_sha256": validated["bundle_sha256"],
            "split_sha256": checkpoint["split_sha256"],
            "selection": "checkpoint chosen using validation only before test release",
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if config["device"] == "cuda"
            else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()
            if config["device"] == "cuda"
            else 0,
        }
        write_json(
            run.path / "input_hashes.json",
            {
                "checkpoint_sha256": checkpoint_hash,
                "query_manifest_sha256": file_sha256(bundle / f"{args.split}_queries.csv"),
                "gallery_manifest_sha256": file_sha256(bundle / f"{args.split}_gallery.csv"),
                "bundle_sha256": validated["bundle_sha256"],
                "test_lock_sha256": eval_config["test_lock_sha256"],
            },
        )
        write_json(run.path / "summary.json", summary)
        run.metric(0, **result)
        apply_theme()
        import numpy as np

        confusion = np.load(run.path / "evaluation/confusion.npy")
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(confusion, interpolation="nearest", vmin=0, vmax=4)
        ax.set(
            xlabel="Predicted identity class index",
            ylabel="True identity class index",
            title=f"Original seed {config['seed']}: {args.split} classification counts",
        )
        fig.colorbar(image, ax=ax, label="Images")
        save_figure(fig, run.path / "plots/classification_confusion")
        shutil.copyfile(
            run.path / "evaluation/confusion.npy", run.path / "tables/confusion_figure_data.npy"
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
