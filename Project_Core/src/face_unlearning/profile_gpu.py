"""Config-driven synthetic forward/backward profiling; never a research result."""

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from .artifacts import Run, file_sha256, write_json
from .losses import dispersion_loss
from .model import CosFaceHead, FaceEncoder
from .paths import CORE
from .reproducibility import seed_everything
from .theme import THEME, apply_theme, save_figure


def validate_config(config):
    if config.get("research_result") is not False:
        raise ValueError("Hardware profiles must declare research_result=false")
    model, runtime = config["model"], config["runtime"]
    if model["architecture"] != "resnet18" or model["initialization"] != "random_for_profile_only":
        raise ValueError("This profiler supports only explicitly random-weight ResNet18")
    if config["device"] != "cuda" or not runtime["mixed_precision"]:
        raise ValueError("This profile is scoped to CUDA AMP")
    if any(not isinstance(b, int) or b < 2 or b % 2 for b in runtime["batch_sizes"]):
        raise ValueError("Use even batches >=2 for distinct synthetic positive pairs")
    if runtime["warmup_steps"] < 1 or runtime["measured_steps"] < 2:
        raise ValueError("Need warmup and at least two measured steps")
    if set(runtime["modes"]) != {"cosface_train", "hard_dispersion"}:
        raise ValueError("Profile both supervised training and pure HardDisp")
    if model["image_size"] < 32 or model["classes"] < max(runtime["batch_sizes"]) // 2:
        raise ValueError("Invalid image size/class count")
    return config


def profile_case(config, batch_size, mode, run):
    seed_everything(config["seed"], config["runtime"]["deterministic"])
    gc.collect()
    torch.cuda.empty_cache()
    model = FaceEncoder(config["model"]["embedding_dim"], config["model"]["classes"]).cuda()
    model.freeze_classifier()
    head = CosFaceHead(
        config["model"]["embedding_dim"], config["model"]["classes"], **config["cosface"]
    ).cuda()
    model.train(mode == "cosface_train")
    head.train(mode == "cosface_train")
    # Distinct random tensors, two tensors per label. No real image IDs/metrics exist here.
    images = torch.randn(
        batch_size, 3, config["model"]["image_size"], config["model"]["image_size"], device="cuda"
    )
    labels = torch.arange(batch_size, device="cuda") // 2
    parameters = [p for p in model.parameters() if p.requires_grad]
    if mode == "cosface_train":
        parameters += list(head.parameters())
    lr_key = "learning_rate_train" if mode == "cosface_train" else "learning_rate_unlearn"
    optimizer = torch.optim.SGD(
        parameters,
        lr=config["optimizer"][lr_key],
        momentum=config["optimizer"]["momentum"],
        weight_decay=config["optimizer"]["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=config["runtime"]["amp_initial_scale"])
    before = model.projection.weight.detach().clone()

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            z = model(images)
            loss = (
                F.cross_entropy(head(z, labels), labels)
                if mode == "cosface_train"
                else (dispersion_loss(z, labels, margin=config["dispersion"]["margin"], hard=True))
            )
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite synthetic profile loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise RuntimeError("Nonfinite profile gradient")
        scaler.step(optimizer)
        scaler.update()
        return float(loss.detach())

    for _ in range(config["runtime"]["warmup_steps"]):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for index in range(config["runtime"]["measured_steps"]):
        torch.cuda.synchronize()
        started = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        row = {
            "mode": mode,
            "batch_size": batch_size,
            "step": index,
            "seconds": elapsed,
            "synthetic_loss": loss,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
        rows.append(row)
        run.metric(index, **{k: v for k, v in row.items() if k != "step"})
    changed = not torch.equal(before, model.projection.weight.detach())
    if not changed:
        raise RuntimeError("Synthetic backward produced no projection parameter change")
    times = np.array([r["seconds"] for r in rows])
    summary = {
        "mode": mode,
        "batch_size": batch_size,
        "measured_steps": len(rows),
        "median_step_seconds": float(np.median(times)),
        "p95_step_seconds": float(np.quantile(times, 0.95)),
        "peak_allocated_gib": rows[-1]["peak_allocated_gib"],
        "peak_reserved_gib": rows[-1]["peak_reserved_gib"],
        "weights_changed": changed,
        "model_mode": "train" if mode == "cosface_train" else "eval_bn_frozen",
        "synthetic": True,
        "research_result": False,
    }
    checkpoint = {
        "model": model.cpu().state_dict(),
        "head": head.cpu().state_dict(),
        "mode": mode,
        "batch_size": batch_size,
        "synthetic": True,
        "research_result": False,
    }
    gc.collect()
    torch.cuda.empty_cache()
    return rows, summary, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CORE / "configs/phase0_profile.yaml")
    args = parser.parse_args()
    config = validate_config(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to substitute CPU profile")
    with Run("phase00_gpu_profile", config, "setup") as run:
        (run.path / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        write_json(run.path / "input_hashes.json", {str(args.config): file_sha256(args.config)})
        all_rows, summaries = [], []
        for batch in config["runtime"]["batch_sizes"]:
            for mode in config["runtime"]["modes"]:
                print("PROFILE_CASE", batch, mode, flush=True)
                rows, result, checkpoint = profile_case(config, batch, mode, run)
                all_rows.extend(rows)
                summaries.append(result)
                pd.DataFrame(all_rows).to_csv(run.path / "tables/profile_steps.csv", index=False)
                pd.DataFrame(summaries).to_csv(run.path / "tables/profile_summary.csv", index=False)
                print(result, flush=True)
        torch.save(checkpoint, run.path / "checkpoints/synthetic_profile_last.pt")
        apply_theme()
        from matplotlib import pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for mode, color, marker in zip(config["runtime"]["modes"], THEME["series"], ("o", "s")):
            subset = [r for r in summaries if r["mode"] == mode]
            axes[0].plot(
                [r["batch_size"] for r in subset],
                [1000 * r["median_step_seconds"] for r in subset],
                marker=marker,
                color=color,
                label=mode,
            )
            axes[1].plot(
                [r["batch_size"] for r in subset],
                [r["peak_reserved_gib"] for r in subset],
                marker=marker,
                color=color,
                label=mode,
            )
        axes[0].set(xlabel="Synthetic batch size", ylabel="Median synchronized step (ms)")
        axes[1].set(xlabel="Synthetic batch size", ylabel="Peak reserved GPU memory (GiB)")
        for ax in axes:
            ax.legend(fontsize=8)
        fig.suptitle("Synthetic RTX4050 profile - no face research results")
        fig.tight_layout()
        save_figure(fig, run.path / "plots/gpu_profile")
        write_json(
            run.path / "summary.json",
            {
                "synthetic": True,
                "research_result": False,
                "cases": summaries,
                "limitations": "No image IO, augmentation, pretrained weights, data quality, reference caching or large galleries measured.",
                "recommended_starter_batch": 16
                if all(
                    r["peak_reserved_gib"] < config["runtime"]["target_peak_reserved_gib"]
                    for r in summaries
                    if r["batch_size"] == 16
                )
                else None,
            },
        )
        print("PROFILE_COMPLETE", run.path, flush=True)


if __name__ == "__main__":
    main()
