"""Run one immutable, real-data base adaptation; never evaluates test during training."""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .artifacts import Run, file_sha256, write_json
from .data_protocol import csv_bytes, derived_seed, read_csv
from .losses import dispersion_loss
from .paths import ROOT
from .training_backend import build_model, synchronize
from .training_data import identity_mapping
from .training_state import capture_rng, config_hash, cpu_tree
from .unlearning_data import (
    CachedDataset,
    augmented_batch,
    composition,
    positive_indices,
    random_indices,
)
from .unlearning_eval import evaluate

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

METHODS = ("Original", "GA", "RL", "Disp", "HardDisp")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_inputs(config):
    paper = (
        ROOT
        / "Research_Papers/Zakharov_Face_Identity_Unlearning_for_Retrieval_via_Embedding_Dispersion_WACVW_2026_paper.pdf"
    )
    if file_sha256(paper) != config["source_paper_sha256"]:
        raise ValueError("Source paper differs from audit")
    bundle = ROOT / config["manifest_bundle"]
    hashes = read_json(bundle / "hashes.json")
    if hashes["bundle_sha256"] != config["bundle_sha256"]:
        raise ValueError("Manifest bundle differs from frozen original")
    for name, expected in hashes["files"].items():
        if file_sha256(bundle / name) != expected:
            raise ValueError(f"Changed manifest: {name}")
    if file_sha256(ROOT / config["original_checkpoint"]) != config["original_sha256"]:
        raise ValueError("Original checkpoint bytes changed")
    gate = read_json(ROOT / "Project_Guides/phase02_gate.json")
    if not gate["quality_gate_passed_all_seeds"]:
        raise ValueError("Phase 2 prerequisite failed")
    return bundle, hashes


def method_loss(
    model,
    method,
    images,
    labels,
    image_ids,
    margin,
    random_labels=None,
    retained=None,
    retain_weight=1.0,
):
    embeddings = model(images)
    if method in {"Disp", "HardDisp"}:
        return dispersion_loss(embeddings, labels, margin, method == "HardDisp", image_ids), {}
    if method == "GA":
        ce = F.cross_entropy(model.classifier(embeddings, labels), labels)
        return -ce, {"forget_cosface_ce": float(ce.detach())}
    if method != "RL" or random_labels is None or retained is None:
        raise ValueError("Unknown method or missing RL labels/retained batch")
    ce_forget = F.cross_entropy(model.classifier(embeddings, random_labels), random_labels)
    retain_images, retain_labels = retained
    ce_retain = F.cross_entropy(
        model.classifier(model(retain_images), retain_labels), retain_labels
    )
    return ce_forget + retain_weight * ce_retain, {
        "random_label_cosface_ce": float(ce_forget.detach()),
        "retain_cosface_ce": float(ce_retain.detach()),
    }


def setup_model(original, device, method):
    model = build_model(original["config"], initialize=False)
    model.load_state_dict(original["model"], strict=True)
    model.to(
        device
    ).eval()  # Explicit adaptation: fixed BN buffers and disabled dropout, gradients ON.
    for p in model.classifier.parameters():
        p.requires_grad_(method in {"GA", "RL"})
    return model


def run_one(config, request_id, method):
    if method not in METHODS or request_id not in config["requests"]:
        raise ValueError("Method/request outside bounded run plan")
    bundle, hashes = verify_inputs(config)
    requests = read_json(bundle / "requests.json")
    request = next(r for r in requests if r["request_id"] == request_id)
    forgotten = set(request["forgotten_identities"])
    seed = derived_seed(config["unlearning_seed"], request_id)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    original = torch.load(
        ROOT / config["original_checkpoint"], map_location="cpu", weights_only=False
    )
    if original["split_sha256"] != config["split_sha256"]:
        raise ValueError("Original checkpoint split mismatch")
    original_config = original["config"]
    device = original_config["device"]
    mapping = identity_mapping(bundle)
    groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
    train = read_csv(bundle / "train_imbalanced.csv")
    frows = [r for r in train if r["identity"] in forgotten]
    rrows = [r for r in train if r["identity"] not in forgotten]
    if {i: sum(r["identity"] == i for r in frows) for i in forgotten} != request[
        "imbalanced_train_counts"
    ]:
        raise ValueError("Forget training counts differ from request registry")
    shared = {
        "image_root": ROOT / config["image_root"],
        "identity_to_label": mapping,
        "preprocessing": original_config["preprocessing"],
        "training": False,
    }
    resolved = {
        **config,
        "method": method,
        "request": request,
        "derived_request_seed": seed,
        "original_model_config": original_config,
    }
    steps = 0 if method == "Original" else config["methods"][method]["steps"]
    with Run(f"{config['stage']}_{request_id}_{method}", resolved, "base_adaptation") as run:
        write_json(run.path / "resolved_config.json", resolved)
        write_json(
            run.path / "input_hashes.json",
            {
                "original_checkpoint": config["original_sha256"],
                "bundle": config["bundle_sha256"],
                "split": original["split_sha256"],
                "manifest_files": hashes["files"],
                "config_sha256": config_hash(config),
                "source_paper_sha256": config["source_paper_sha256"],
                "random_seeds": {
                    "original_training": original_config["seed"],
                    "unlearning_master": config["unlearning_seed"],
                    "request_registry": request["request_seed"],
                    "derived_request": seed,
                },
                "original_state_format": original["format_version"],
            },
        )
        model = setup_model(original, device, method)
        initial_buffers = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
        initial_head = cpu_tree(model.classifier.state_dict())
        write_json(
            run.path / "parameter_policy.json",
            {
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "head_updated": method in {"GA", "RL"},
                "backbone": "all parameters including BN affine",
                "bn_running_buffers": "fixed eval",
                "dropout": "disabled",
                "scheduler": "constant",
                "gradient_clipping": "none; finite norm required",
                "retained_embedding_mse": False,
                "fidelity": "base_adaptation; source does not fully specify BN/head/dropout policies",
            },
        )
        torch.cuda.reset_peak_memory_stats()
        validation = CachedDataset(read_csv(bundle / "validation.csv"), **shared)
        # Optimization only ever decodes images from the declared training subsets.
        forget = CachedDataset(frows, **shared) if steps else None
        retain = CachedDataset(rrows, **shared) if method == "RL" else None
        baseline = run.path / "validation_000000"
        trajectory = []
        evaluation_seconds = 0.0

        def evaluate_step(step):
            nonlocal evaluation_seconds
            output = run.path / f"validation_{step:06d}"
            metrics, subsets = evaluate(
                model,
                validation,
                groups,
                original_config,
                output,
                forgotten,
                baseline if step else None,
            )
            evaluation_seconds += metrics["evaluation_seconds"]
            row = {
                "step": step,
                "method": method,
                "request_id": request_id,
                **{
                    f"{scope}_{key}": value
                    for scope in ("forgotten", "retained", "all")
                    for key, value in subsets[scope].items()
                },
            }
            trajectory.append(row)
            run.metric(
                step,
                event="validation",
                classification="base_adaptation",
                **{k: v for k, v in row.items() if k != "step"},
            )
            print(
                f"VALIDATION {method} {request_id} step={step} "
                f"forget_mAP={row['forgotten_map']:.6f} head_acc={row['forgotten_head_accuracy']:.4f} "
                f"retained_mAP={row['retained_map']:.6f}",
                flush=True,
            )

        evaluate_step(0)
        update_seconds = data_seconds = 0.0
        updates = []
        if steps:
            settings = config["methods"][method]
            optimizer = torch.optim.SGD(
                [p for p in model.parameters() if p.requires_grad],
                lr=settings["lr"],
                momentum=config["momentum"],
                weight_decay=config["weight_decay"],
            )
            scaler = torch.amp.GradScaler(device, enabled=config["amp"], init_scale=1024.0)
            with (run.path / "batches.jsonl").open("x", encoding="utf-8") as batch_log:
                for step in range(1, steps + 1):
                    synchronize(device)
                    start = time.perf_counter()
                    indices = positive_indices(frows, config["batch_size"], seed, step)
                    images, labels, ids, views = augmented_batch(
                        forget, indices, seed, step, device
                    )
                    rids, rviews, random_labels, retained = [], [], None, None
                    if method == "RL":
                        ridx = random_indices(rrows, config["batch_size"], seed, step)
                        ri, rl, rids, rviews = augmented_batch(retain, ridx, seed, step, device)
                        retained = ri, rl
                        rng = random.Random(derived_seed(seed, f"random_labels:{step}"))
                        random_labels = labels.new_tensor(
                            [rng.randrange(len(mapping)) for _ in ids]
                        )
                    synchronize(device)
                    data_time = time.perf_counter() - start
                    model.eval()
                    optimizer.zero_grad(set_to_none=True)
                    start = time.perf_counter()
                    with torch.autocast(
                        device_type=device, dtype=torch.float16, enabled=config["amp"]
                    ):
                        loss, components = method_loss(
                            model,
                            method,
                            images,
                            labels,
                            ids,
                            config["dispersion_margin"],
                            random_labels,
                            retained,
                            config["rl_retain_weight"],
                        )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite base loss")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float("inf"), error_if_nonfinite=True
                    )
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < old_scale:
                        raise FloatingPointError("AMP skipped an update; run preserved as failure")
                    synchronize(device)
                    update_time = time.perf_counter() - start
                    update_seconds += update_time
                    data_seconds += data_time
                    record = {
                        "step": step,
                        "loss": float(loss.detach()),
                        "gradient_norm": float(norm),
                        "scaler": scaler.get_scale(),
                        "data_seconds": data_time,
                        "update_seconds": update_time,
                        "lr": settings["lr"],
                        "allocated_bytes": torch.cuda.max_memory_allocated(),
                        "reserved_bytes": torch.cuda.max_memory_reserved(),
                        **components,
                    }
                    updates.append(record)
                    run.metric(
                        step, event="update", **{k: v for k, v in record.items() if k != "step"}
                    )
                    batch_log.write(
                        json.dumps(
                            {
                                "step": step,
                                "forget_image_ids": ids,
                                "forget_view_ids": views,
                                "retain_image_ids": rids,
                                "retain_view_ids": rviews,
                                "true_labels": labels.cpu().tolist(),
                                "random_labels": None
                                if random_labels is None
                                else random_labels.cpu().tolist(),
                                **composition(frows, indices),
                            }
                        )
                        + "\n"
                    )
                    if step in settings["evaluate_steps"] or step == steps:
                        evaluate_step(step)
            checkpoint = run.path / "checkpoints/final.pt"
            payload = {
                "format_version": "base-adaptation-v1",
                "model": cpu_tree(model.state_dict()),
                "optimizer": cpu_tree(optimizer.state_dict()),
                "scaler": cpu_tree(scaler.state_dict()),
                "scheduler": "constant",
                "rng": capture_rng(),
                "step": steps,
                "sampler": {"step": steps, "seed": seed, "stateless": True},
                "config": resolved,
                "split_sha256": original["split_sha256"],
                "original_sha256": config["original_sha256"],
                "classification": "base_adaptation",
            }
            with checkpoint.open("xb") as stream:
                torch.save(payload, stream)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = model.state_dict()
            reload_diff = max(
                float((v.detach().cpu() - saved["model"][k]).abs().max()) for k, v in state.items()
            )
            model.load_state_dict(saved["model"], strict=True)
            checkpoint_hash = file_sha256(checkpoint)
            del saved, payload
        else:
            checkpoint = ROOT / config["original_checkpoint"]
            checkpoint_hash = config["original_sha256"]
            reload_diff = 0.0
            if any(
                not torch.equal(v.cpu(), original["model"][k])
                for k, v in model.state_dict().items()
            ):
                raise AssertionError("Original/no-op modified weights")
        if any(not torch.equal(v.cpu(), initial_buffers[k]) for k, v in model.named_buffers()):
            raise AssertionError("BN buffers changed despite fixed policy")
        head_unchanged = all(
            torch.equal(v.cpu(), initial_head[k]) for k, v in model.classifier.state_dict().items()
        )
        if method in {"Original", "Disp", "HardDisp"} and not head_unchanged:
            raise AssertionError("Frozen classifier changed")
        (run.path / "tables/trajectory.csv").write_bytes(csv_bytes(trajectory, list(trajectory[0])))
        if updates:
            fields = list(dict.fromkeys(k for row in updates for k in row))
            (run.path / "tables/updates.csv").write_bytes(csv_bytes(updates, fields))
        summary = {
            "classification": "base_adaptation",
            "stage": config["stage"],
            "method": method,
            "request_id": request_id,
            "forgotten": sorted(forgotten),
            "original_seed": original_config["seed"],
            "original_sha256": config["original_sha256"],
            "config_sha256": config_hash(config),
            "steps": steps,
            "training_complete": True,
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_reload_max_abs_diff": reload_diff,
            "bn_buffers_unchanged": True,
            "head_unchanged": head_unchanged,
            "validation": trajectory[-1],
            "update_seconds": update_seconds,
            "data_seconds": data_seconds,
            "evaluation_seconds": evaluation_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "forget_access": None if forget is None else forget.profile(),
            "retain_access": None if retain is None else retain.profile(),
            "validation_access": validation.profile(),
            "selection_policy": "fixed source endpoint; all validation trajectories retained; no selection",
            "test_used": False,
        }
        write_json(run.path / "summary.json", summary)
        print("COMPLETED:", run.path, flush=True)
        return run.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--request", required=True)
    parser.add_argument("--method", required=True, choices=METHODS)
    args = parser.parse_args()
    run_one(read_json(args.config), args.request, args.method)


if __name__ == "__main__":
    main()
