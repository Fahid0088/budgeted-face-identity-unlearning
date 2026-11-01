"""Actual GPU resume/overfit checks on real TRAINING images; no held-out tuning."""

import argparse
import copy
import gc
import json
from pathlib import Path

import torch

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_protocol import csv_bytes, read_csv, validate_bundle
from face_unlearning.paths import CORE, ROOT
from face_unlearning.reproducibility import seed_everything
from face_unlearning.training_backend import build_model, configure_optimizer, train_step
from face_unlearning.training_data import (
    ManifestDataset,
    batch_indices,
    identity_mapping,
    load_batch,
)
from face_unlearning.training_state import cpu_tree, load_checkpoint, save_checkpoint


def discard_gpu(*objects):
    del objects
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CORE / "configs/original_pilot_ce.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config["stage"] = "real_training_software_check"
    config["training"].update(epochs=2, warmup_epochs=0)
    torch.set_num_threads(config["threads"])
    bundle = ROOT / config["manifest_bundle"]
    split_hash = json.loads((bundle / "protocol.json").read_text())["split_sha256"]
    mapping = identity_mapping(bundle)
    rows = read_csv(bundle / "train_imbalanced.csv")
    dataset = ManifestDataset(
        rows,
        ROOT / config["image_root"],
        mapping,
        config["preprocessing"],
        training=True,
        seed=config["seed"],
    )
    initialization = json.loads(
        (ROOT / config["initialization"]["artifact"]).with_suffix(".provenance.json").read_text()
    )
    with Run("phase02_real_gpu_software_checks", config, "training_checks") as run:
        write_json(run.path / "resolved_config.json", config)
        write_json(
            run.path / "input_hashes.json",
            {
                "split_sha256": split_hash,
                "train_manifest_sha256": file_sha256(bundle / "train_imbalanced.csv"),
                "initialization_sha256": initialization["sha256"],
            },
        )
        validate_bundle(bundle)
        seed_everything(config["seed"])
        model = build_model(config).cuda()
        optimizer, scheduler, scaler = configure_optimizer(model, config, len(dataset))
        initial_parameter = model.classifier.weight.detach().cpu().clone()
        baseline_steps = []
        for cursor in range(6):
            indices, _ = batch_indices(len(dataset), 16, config["seed"], 0, cursor)
            stats = train_step(model, optimizer, scheduler, scaler, dataset, indices, config)
            baseline_steps.append(stats)
        baseline = cpu_tree(model.state_dict())
        baseline_optimizer = cpu_tree(optimizer.state_dict())
        changed = not torch.equal(initial_parameter, baseline["classifier.weight"])
        del model, optimizer, scheduler, scaler
        discard_gpu()
        seed_everything(config["seed"])
        model = build_model(config).cuda()
        optimizer, scheduler, scaler = configure_optimizer(model, config, len(dataset))
        for cursor in range(2):
            indices, _ = batch_indices(len(dataset), 16, config["seed"], 0, cursor)
            train_step(model, optimizer, scheduler, scaler, dataset, indices, config)
        checkpoint = run.path / "checkpoints/mid_epoch_step_000002.pt"
        checkpoint_hash = save_checkpoint(
            checkpoint,
            model,
            optimizer,
            scheduler,
            scaler,
            {"epoch": 0, "cursor": 2, "global_step": 2},
            config,
            split_hash,
            initialization,
        )
        del model, optimizer, scheduler, scaler
        discard_gpu()
        model = build_model(config, initialize=False).cuda()
        optimizer, scheduler, scaler = configure_optimizer(model, config, len(dataset))
        progress, _ = load_checkpoint(
            checkpoint, model, optimizer, scheduler, scaler, config, split_hash, "cuda"
        )
        resumed_steps = []
        for cursor in range(progress["cursor"], 6):
            indices, _ = batch_indices(len(dataset), 16, config["seed"], 0, cursor)
            resumed_steps.append(
                train_step(model, optimizer, scheduler, scaler, dataset, indices, config)
            )
        actual = cpu_tree(model.state_dict())
        parameter_diff = max(
            float((baseline[k].float() - actual[k].float()).abs().max()) for k in baseline
        )
        actual_optimizer = cpu_tree(optimizer.state_dict())
        optimizer_diff = max(
            float(
                (state["momentum_buffer"] - actual_optimizer["state"][key]["momentum_buffer"])
                .abs()
                .max()
            )
            for key, state in baseline_optimizer["state"].items()
        )
        ids_equal = all(
            a["image_ids"] == b["image_ids"]
            for a, b in zip(baseline_steps[2:], resumed_steps, strict=True)
        )
        result = {
            "kind": "real_training_software_check_not_generalization",
            "baseline_updates": 6,
            "resumed_after_step": 2,
            "max_parameter_and_buffer_abs_diff": parameter_diff,
            "max_optimizer_momentum_abs_diff": optimizer_diff,
            "identical_next_batches": ids_equal,
            "actual_parameter_changes": changed,
            "checkpoint_sha256": checkpoint_hash,
            "tolerance": 1e-6,
            "passed": parameter_diff <= 1e-6 and optimizer_diff <= 1e-6 and ids_equal and changed,
        }
        write_json(run.path / "resume_check.json", result)
        run.metric(6, event="gpu_resume_check", **result)
        if not result["passed"]:
            raise AssertionError("GPU interrupted/resumed updates differ; preserve evidence")
        del model, optimizer, scheduler, scaler
        discard_gpu()
        # Tiny actual TRAINING-only memorization check. It does not estimate recognition quality.
        tiny_config = copy.deepcopy(config)
        tiny_config["training"].update(
            epochs=120,
            warmup_epochs=0,
            backbone_lr=min(0.003, config["training"]["backbone_lr"]),
            head_lr=0.05,
        )
        tiny_config["preprocessing"]["train_horizontal_flip"] = 0.0
        chosen_ids = sorted(mapping)[:4]
        tiny_rows = [
            r for identity in chosen_ids for r in [x for x in rows if x["identity"] == identity][:4]
        ]
        tiny = ManifestDataset(
            tiny_rows,
            ROOT / config["image_root"],
            mapping,
            tiny_config["preprocessing"],
            training=True,
            seed=config["seed"],
        )
        seed_everything(config["seed"])
        model = build_model(tiny_config).cuda()
        optimizer, scheduler, scaler = configure_optimizer(model, tiny_config, len(tiny))
        overfit_rows = []
        for epoch in range(120):
            tiny.set_epoch(epoch)
            indices, _ = batch_indices(len(tiny), 16, config["seed"], epoch, 0)
            stats = train_step(model, optimizer, scheduler, scaler, tiny, indices, tiny_config)
            row = {"update": epoch + 1, **{k: v for k, v in stats.items() if k != "image_ids"}}
            overfit_rows.append(row)
            run.metric(epoch + 1, event="tiny_training_only_overfit", **row)
        model.eval()
        with torch.inference_mode():
            x, y, _ = load_batch(tiny, list(range(len(tiny))), "cuda")
            logits = model.classifier(model(x), None)
            accuracy = float((logits.argmax(1) == y).float().mean())
            loss = float(torch.nn.functional.cross_entropy(logits, y))
        (run.path / "tables/overfit_updates.csv").write_bytes(
            csv_bytes(overfit_rows, list(overfit_rows[0]))
        )
        overfit = {
            "kind": "actual_training_only_memorization_software_check",
            "images": len(tiny),
            "identities": 4,
            "training_accuracy": accuracy,
            "training_loss": loss,
            "updates": 120,
            "held_out_images_used": 0,
            "passed": accuracy >= 0.95 and loss < 0.3,
            "image_ids": [r["image_id"] for r in tiny_rows],
        }
        write_json(run.path / "overfit_check.json", overfit)
        write_json(
            run.path / "summary.json",
            {
                "resume": result,
                "overfit": overfit,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            },
        )
        if not overfit["passed"]:
            raise AssertionError("Tiny overfit criterion failed; diagnose labels/optimization")
        print(json.dumps({"resume": result, "overfit": overfit}, indent=2))


if __name__ == "__main__":
    main()
