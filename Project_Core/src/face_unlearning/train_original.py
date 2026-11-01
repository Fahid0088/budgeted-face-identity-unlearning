"""Manifest-backed original training. Every new/resumed process writes a fresh run."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import yaml

from .artifacts import Run, file_sha256, write_json
from .data_protocol import read_csv, validate_bundle
from .paths import ROOT
from .reproducibility import seed_everything
from .training_backend import build_model, configure_optimizer, train_step
from .training_data import ManifestDataset, batch_indices, identity_mapping
from .training_eval import evaluate_model, selection_key, validation_gate
from .training_state import config_hash, load_checkpoint, save_checkpoint
from .training_visuals import training_figures


def append_csv(path, row):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def validate_training_config(config):
    if config["training"]["workers"] != 0 or config["training"]["batch_size"] < 2:
        raise ValueError("This deterministic Windows runner requires workers0 and batch>=2")
    if config["training"]["epochs"] < 1 or config["allow_test"]:
        raise ValueError("Training uses validation only; no test feedback")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required by this config; never silently switch device")
    if config["stage"] == "original":
        lock = json.loads((ROOT / config["protocol_lock"]).read_text())
        template = {k: v for k, v in config.items() if k not in {"seed", "stage", "protocol_lock"}}
        if config_hash(template) != lock["training_template_sha256"]:
            raise ValueError("Main training config differs from frozen pilot-selected settings")


def run_training(config, resume=None, stop_after_steps=None):
    validate_training_config(config)
    torch.set_num_threads(config["threads"])
    seed_everything(config["seed"])
    kind = "original_pilot" if config["stage"] == "pilot" else "original_model"
    with Run(f"{config['model']['objective']}_seed{config['seed']}", config, kind) as run:
        (run.path / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        write_json(run.path / "resolved_config.json", config)
        bundle = ROOT / config["manifest_bundle"]
        validation = validate_bundle(bundle)
        protocol = json.loads((bundle / "protocol.json").read_text())
        split_hash = protocol["split_sha256"]
        gate_path = ROOT / config["gate_file"]
        gate = json.loads(gate_path.read_text())
        write_json(run.path / "validation_gate.json", gate)
        input_hashes = {
            "bundle_sha256": validation["bundle_sha256"],
            "split_sha256": split_hash,
            "train_manifest_sha256": file_sha256(bundle / f"train_{config['condition']}.csv"),
            "validation_manifest_sha256": file_sha256(bundle / "validation.csv"),
            "requests_sha256": file_sha256(bundle / "requests.json"),
            "validation_gate_sha256": file_sha256(gate_path),
            "config_sha256": config_hash(config),
        }
        write_json(run.path / "input_hashes.json", input_hashes)
        initialization_path = ROOT / config["initialization"]["artifact"]
        initialization = json.loads(initialization_path.with_suffix(".provenance.json").read_text())
        if (
            file_sha256(initialization_path) != initialization["sha256"]
            or initialization["sha256"] != config["initialization"]["sha256"]
        ):
            raise ValueError("Initialization full SHA256 mismatch")
        write_json(run.path / "initialization.json", initialization)
        mapping = identity_mapping(bundle)
        write_json(run.path / "identity_to_label.json", mapping)
        group_map = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
        train_rows = read_csv(bundle / f"train_{config['condition']}.csv")
        validation_rows = read_csv(bundle / "validation.csv")
        train = ManifestDataset(
            train_rows,
            ROOT / config["image_root"],
            mapping,
            config["preprocessing"],
            training=True,
            seed=config["seed"],
        )
        heldout = ManifestDataset(
            validation_rows, ROOT / config["image_root"], mapping, config["preprocessing"]
        )
        model = build_model(config, initialize=resume is None).to(config["device"])
        optimizer, scheduler, scaler = configure_optimizer(model, config, len(train))
        progress = {
            "epoch": 0,
            "cursor": 0,
            "global_step": 0,
            "exposures": 0,
            "image_exposures": {},
            "epoch_loss_sum": 0.0,
            "epoch_correct": 0,
            "epoch_images": 0,
            "history": [],
            "best_key": [-1.0, -1.0],
            "best_checkpoint": None,
            "best_checkpoint_sha256": None,
            "best_validation": None,
            "best_epoch": None,
        }
        if resume is not None:
            progress, initialization = load_checkpoint(
                resume, model, optimizer, scheduler, scaler, config, split_hash, config["device"]
            )
            if progress["best_checkpoint"] == str(Path(resume).resolve()):
                progress["best_checkpoint_sha256"] = file_sha256(resume)
            write_json(
                run.path / "resume_parent.json",
                {
                    "checkpoint": str(Path(resume).resolve()),
                    "sha256": file_sha256(resume),
                    "global_step": progress["global_step"],
                },
            )
        else:
            initial = evaluate_model(
                model, heldout, group_map, config, run.path / "validation_epoch_000"
            )
            run.metric(0, event="initial_validation", **initial)
            print(
                f"INITIAL validation Rank1={initial['macro_rank1']:.4f} mAP={initial['macro_map']:.4f}",
                flush=True,
            )
        if config["device"] == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        last_checkpoint = None
        while progress["epoch"] < config["training"]["epochs"]:
            train.set_epoch(progress["epoch"])
            indices, batches = batch_indices(
                len(train),
                config["training"]["batch_size"],
                config["seed"],
                progress["epoch"],
                progress["cursor"],
            )
            stats = train_step(model, optimizer, scheduler, scaler, train, indices, config)
            image_ids = stats.pop("image_ids")
            progress["global_step"] += 1
            progress["cursor"] += 1
            progress["exposures"] += stats["images"]
            progress["epoch_loss_sum"] += stats["loss"] * stats["images"]
            progress["epoch_correct"] += stats["correct"]
            progress["epoch_images"] += stats["images"]
            for image_id in image_ids:
                progress["image_exposures"][image_id] = (
                    progress["image_exposures"].get(image_id, 0) + 1
                )
            event = {"epoch": progress["epoch"] + 1, "cursor": progress["cursor"], **stats}
            run.metric(progress["global_step"], event="optimizer_update", **event)
            append_csv(run.path / "tables/steps.csv", {"step": progress["global_step"], **event})
            append_jsonl(
                run.path / "batch_access.jsonl",
                {
                    "step": progress["global_step"],
                    "epoch": progress["epoch"],
                    "image_ids": image_ids,
                },
            )
            if progress["cursor"] == batches:
                completed_epoch = progress["epoch"] + 1
                evaluation = evaluate_model(
                    model,
                    heldout,
                    group_map,
                    config,
                    run.path / f"validation_epoch_{completed_epoch:03d}",
                )
                row = {
                    "epoch": completed_epoch,
                    "step": progress["global_step"],
                    "training_loss": progress["epoch_loss_sum"] / progress["epoch_images"],
                    "training_accuracy": progress["epoch_correct"] / progress["epoch_images"],
                    "validation": evaluation,
                }
                progress["history"].append(row)
                progress.update(
                    epoch=completed_epoch,
                    cursor=0,
                    epoch_loss_sum=0.0,
                    epoch_correct=0,
                    epoch_images=0,
                )
                improved = selection_key(evaluation) > progress["best_key"]
                if improved:
                    progress.update(
                        best_key=selection_key(evaluation),
                        best_validation=evaluation,
                        best_epoch=completed_epoch,
                    )
                save = (
                    improved
                    or completed_epoch % config["training"]["checkpoint_every_epochs"] == 0
                    or completed_epoch == config["training"]["epochs"]
                )
                if save:
                    path = (
                        run.path
                        / f"checkpoints/epoch_{completed_epoch:03d}_step_{progress['global_step']:06d}.pt"
                    )
                    if improved:
                        progress["best_checkpoint"] = str(path.resolve())
                    checkpoint_hash = save_checkpoint(
                        path,
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        progress,
                        config,
                        split_hash,
                        initialization,
                    )
                    last_checkpoint = str(path.resolve())
                    if improved:
                        progress["best_checkpoint_sha256"] = checkpoint_hash
                    append_jsonl(
                        run.path / "checkpoint_registry.jsonl",
                        {
                            "epoch": completed_epoch,
                            "step": progress["global_step"],
                            "checkpoint": str(path),
                            "sha256": checkpoint_hash,
                            "selected_best": improved,
                        },
                    )
                run.metric(
                    progress["global_step"],
                    event="epoch_validation",
                    epoch=completed_epoch,
                    **evaluation,
                )
                append_csv(
                    run.path / "tables/epochs.csv",
                    {
                        "epoch": completed_epoch,
                        "training_loss": row["training_loss"],
                        "training_accuracy": row["training_accuracy"],
                        "validation_loss": evaluation["classification_loss"],
                        "validation_accuracy": evaluation["classification_accuracy"],
                        "validation_macro_rank1": evaluation["macro_rank1"],
                        "validation_macro_map": evaluation["macro_map"],
                        **{g["group"] + "_map": g["map"] for g in evaluation["per_group"]},
                    },
                )
                print(
                    f"EPOCH {completed_epoch}/{config['training']['epochs']} train_loss={row['training_loss']:.4f} train_acc={row['training_accuracy']:.4f} val_R1={evaluation['macro_rank1']:.4f} val_mAP={evaluation['macro_map']:.4f} groups="
                    + str(
                        {
                            g["group"]: round(g["map"], 4)
                            for g in evaluation["per_group"]
                            if g["group"] != "all"
                        }
                    ),
                    flush=True,
                )
            if (
                stop_after_steps is not None
                and progress["global_step"] >= stop_after_steps
                and progress["epoch"] < config["training"]["epochs"]
            ):
                path = run.path / f"checkpoints/paused_step_{progress['global_step']:06d}.pt"
                checkpoint_hash = save_checkpoint(
                    path,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    progress,
                    config,
                    split_hash,
                    initialization,
                )
                summary = {
                    "training_complete": False,
                    "checkpoint": str(path),
                    "checkpoint_sha256": checkpoint_hash,
                    "progress": {
                        "epoch": progress["epoch"],
                        "cursor": progress["cursor"],
                        "global_step": progress["global_step"],
                    },
                }
                write_json(run.path / "summary.json", summary)
                print(json.dumps(summary, indent=2))
                return run.path
        # Verify the selected CPU-stored model reloads and reproduces validation metrics.
        selected = torch.load(progress["best_checkpoint"], map_location="cpu", weights_only=False)
        model.load_state_dict(selected["model"], strict=True)
        reloaded = evaluate_model(
            model, heldout, group_map, config, run.path / "best_validation_reloaded"
        )
        if abs(reloaded["macro_map"] - progress["best_validation"]["macro_map"]) > 1e-7:
            raise ValueError("Reloaded checkpoint did not reproduce validation mAP")
        passed = validation_gate(reloaded, progress["history"], gate, progress["global_step"])
        write_json(run.path / "validation_gate_result.json", passed)
        exposure_rows = [
            {
                "image_id": row["image_id"],
                "identity": row["identity"],
                "group": row["group"],
                "exposures": progress["image_exposures"].get(row["image_id"], 0),
            }
            for row in train_rows
        ]
        from .data_protocol import csv_bytes

        (run.path / "tables/training_image_exposures.csv").write_bytes(
            csv_bytes(exposure_rows, ["image_id", "identity", "group", "exposures"])
        )
        summary = {
            "training_complete": True,
            "classification": config["classification"],
            "seed": config["seed"],
            "epochs": config["training"]["epochs"],
            "optimizer_updates": progress["global_step"],
            "best_epoch": progress["best_epoch"],
            "best_checkpoint": progress["best_checkpoint"],
            "best_checkpoint_sha256": file_sha256(progress["best_checkpoint"]),
            "last_checkpoint": last_checkpoint,
            "validation": reloaded,
            "validation_gate": passed,
            "history": progress["history"],
            "unique_training_images": len(progress["image_exposures"]),
            "training_image_exposures": progress["exposures"],
            "training_and_validation_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if config["device"] == "cuda"
            else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()
            if config["device"] == "cuda"
            else 0,
            "input_hashes": input_hashes,
            "no_test_metrics_used": True,
        }
        write_json(run.path / "summary.json", summary)
        training_figures(run.path, progress["history"], reloaded)
        print(
            "FINAL:",
            json.dumps(
                {
                    k: summary[k]
                    for k in [
                        "seed",
                        "best_epoch",
                        "best_checkpoint",
                        "validation_gate",
                        "training_and_validation_seconds",
                        "peak_reserved_bytes",
                    ]
                },
                indent=2,
            ),
        )
        return run.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-steps", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_training(config, args.resume, args.stop_after_steps)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
