"""Small synthetic integration check. Outputs are NEVER face research results."""

import argparse
import time

import pandas as pd
import torch

from .artifacts import Run, write_json
from .budget import AccessLedger, select_retained
from .losses import dispersion_loss, embedding_preservation_loss
from .metrics import cluster_compactness, retrieval
from .model import FaceEncoder
from .reproducibility import seed_everything
from .theme import THEME, apply_theme, save_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    seed_everything(42)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA, but PyTorch CUDA is unavailable")
    config = {
        "synthetic": True,
        "research_result": False,
        "seed": 42,
        "batch_size": 8,
        "image_size": 112,
        "device": args.device,
        "steps": 3,
    }
    with Run("synthetic_integration", config, "smoke") as run:
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = FaceEncoder(128, 4).to(device)
        model.freeze_classifier()
        # Avoid accidental BN-buffer drift in preservation reference targets.
        model.eval()
        images = torch.randn(8, 3, 112, 112, device=device)
        labels = torch.arange(4, device=device).repeat_interleave(2)
        with torch.no_grad():
            reference = model(images).detach().clone()
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        rows = []
        started = time.perf_counter()
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                z = model(images)
                forget = dispersion_loss(z[:4], labels[:4], hard=True)
                retain = embedding_preservation_loss(z[4:], reference[4:])
                loss = forget + retain
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite synthetic loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            record = {
                "step": step,
                "total_loss": float(loss.detach()),
                "forget_loss": float(forget.detach()),
                "retain_loss": float(retain.detach()),
            }
            rows.append(record)
            run.metric(step, **{k: v for k, v in record.items() if k != "step"})
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        model.eval()
        with torch.no_grad():
            final = model(images).cpu()
        ids = [f"synthetic_{i}" for i in range(8)]
        evaluation = retrieval(final, labels.cpu().numpy(), final, labels.cpu().numpy(), ids, ids)
        write_json(run.path / "synthetic_retrieval.json", evaluation)
        pools = {
            "a": [f"a{i}" for i in range(4)],
            "b": [f"b{i}" for i in range(8)],
            "c": [f"c{i}" for i in range(16)],
        }
        selected = select_retained(pools, 9, {"a": 0.4, "b": 0.2, "c": 0.1})
        ledger = AccessLedger({image for images in pools.values() for image in images}, 9)
        ledger.record(selected["probes"].values(), "probe")
        ledger.record(
            [image for images in selected["selected"].values() for image in images],
            "selection_and_updates",
        )
        write_json(run.path / "synthetic_selection.json", selected)
        write_json(run.path / "access_ledger.json", ledger.events)
        pd.DataFrame(rows).to_csv(run.path / "tables/synthetic_losses.csv", index=False)
        apply_theme()
        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.5))
        for key, color, marker in zip(
            ("total_loss", "forget_loss", "retain_loss"), THEME["series"], ("o", "s", "^")
        ):
            ax.plot(
                [r["step"] for r in rows],
                [r[key] for r in rows],
                label=key,
                color=color,
                marker=marker,
            )
        ax.set(
            xlabel="Synthetic optimizer step",
            ylabel="Loss",
            title="SYNTHETIC SMOKE CHECK - not research results",
        )
        ax.legend()
        save_figure(fig, run.path / "plots/synthetic_losses")
        summary = {
            "synthetic": True,
            "research_result": False,
            "training_seconds": elapsed,
            "steps": 3,
            "unique_retained_access": len(ledger.seen),
            "cluster_compactness": cluster_compactness(final, labels.cpu().numpy()),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30
            if device.type == "cuda"
            else 0,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30
            if device.type == "cuda"
            else 0,
        }
        write_json(run.path / "summary.json", summary)
        torch.save(
            {"model": model.cpu().state_dict(), "config": config},
            run.path / "checkpoints/synthetic_model.pt",
        )
        print("SYNTHETIC CHECK PASSED:", summary)


if __name__ == "__main__":
    main()
