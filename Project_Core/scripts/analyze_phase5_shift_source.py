"""Phase5 preflight: which parameters cause the global embedding shift after no-repair HardDisp?

Offline counterfactuals on seed42 VALIDATION images only, no training and no retained training
access. Each variant restores a parameter subset of a saved no-repair endpoint to Original values.
These are diagnostics of a saved endpoint, not candidate methods or contribution results.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from face_unlearning.artifacts import Run, write_json
from face_unlearning.paths import ROOT
from face_unlearning.training_backend import build_model
from face_unlearning.training_data import preprocess_image

CHECKPOINT = ROOT / "Runs/original_model/20261019T172523794887Z_cosface_seed42_c38f1a/checkpoints/epoch_011_step_000770.pt"
ANALYSIS = ROOT / "Runs/budget_analysis/20261023T150939381041Z_phase04_final_f2873e/tables"
BUNDLE = ROOT / "Data/manifests/celeba100_5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac"
IMAGE_ROOT = ROOT / "Data/raw/img_align_celeba"
REQUESTS = ("K1_high_00", "K1_medium_00", "K1_low_00")
VARIANTS = {
    "no_repair_unpatched": (),
    "restore_last_bn_bias": ("backbone.last_bn.bias",),
    "restore_last_bn_affine": ("backbone.last_bn.bias", "backbone.last_bn.weight"),
    "restore_last_linear_and_bn": (
        "backbone.last_bn.bias",
        "backbone.last_bn.weight",
        "backbone.last_linear.weight",
    ),
}


def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(path, records):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def macro_ap(z, identities, keep):
    similarity = z @ z.T
    np.fill_diagonal(similarity, -np.inf)
    scores = {}
    for i, identity in enumerate(identities):
        if identity in keep:
            order = np.argsort(-similarity[i], kind="stable")[:-1]
            ranks = np.flatnonzero(identities[order] == identity) + 1
            scores.setdefault(identity, []).append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
    return float(np.mean([np.mean(v) for v in scores.values()]))


def embed(model, tensors, device):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(tensors), 64):
            outputs.append(model(tensors[start : start + 64].to(device)).float().cpu())
    return torch.cat(outputs).numpy().astype(np.float64)


def summarize(z, identities, target):
    retained = set(identities) - {target}
    centered = z - z.mean(0, keepdims=True)
    centered /= np.linalg.norm(centered, axis=1, keepdims=True)
    mask = identities != target
    return {
        "retained_map": macro_ap(z, identities, retained),
        "forgotten_map": macro_ap(z, identities, {target}),
        "retained_map_centered": macro_ap(centered, identities, retained),
        "forgotten_map_centered": macro_ap(centered, identities, {target}),
        "retained_mean_embedding_norm": float(np.linalg.norm(z[mask].mean(0))),
    }


def main():
    config = {"classification": "phase5_shift_source_validation_diagnostic", "test_allowed": False}
    with Run("phase5_shift_source", config, "contribution_pilot") as run:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        original = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        spec = original["config"]
        model = build_model(spec, initialize=False).to(device).eval()
        validation = rows(BUNDLE / "validation.csv")
        identities = np.array([r["identity"] for r in validation])
        tensors = []
        for record in validation:
            with Image.open(IMAGE_ROOT / record["relative_path"]) as image:
                tensors.append(preprocess_image(image, spec["preprocessing"], flip=False))
        tensors = torch.stack(tensors)
        endpoints = rows(ANALYSIS / "all_validation_endpoints.csv")

        model.load_state_dict(original["model"], strict=True)
        z_original = embed(model, tensors, device)
        counterfactual, changes, alignment = [], [], []
        for request in REQUESTS:
            source = ROOT / next(
                r["run"] for r in endpoints if r["request_id"] == request and r["method"] == "no_repair"
            )
            final = torch.load(source / "checkpoints/final.pt", map_location="cpu", weights_only=False)
            target = json.loads((source / "resolved_config.json").read_text(encoding="utf-8"))[
                "request"
            ]["forgotten_identities"][0]
            for name, restore in VARIANTS.items():
                state = dict(final["model"])
                for key in restore:
                    state[key] = original["model"][key]
                model.load_state_dict(state, strict=True)
                z = embed(model, tensors, device)
                counterfactual.append({"request": request, "variant": name, **summarize(z, identities, target)})
                if not restore:
                    z_end = z
            counterfactual.append(
                {"request": request, "variant": "original", **summarize(z_original, identities, target)}
            )

            shift = z_end.mean(0) - z_original.mean(0)
            bias_delta = (final["model"]["backbone.last_bn.bias"] - original["model"]["backbone.last_bn.bias"]).numpy()
            alignment.append(
                {
                    "request": request,
                    "mean_embedding_shift_norm": float(np.linalg.norm(shift)),
                    "bn_bias_delta_norm": float(np.linalg.norm(bias_delta)),
                    "cosine_bn_bias_delta_vs_shift": float(
                        bias_delta @ shift / (np.linalg.norm(bias_delta) * np.linalg.norm(shift))
                    ),
                }
            )
            blocks = {}
            for key, value in original["model"].items():
                if not value.is_floating_point() or key.startswith("classifier"):
                    continue
                parts = key.split(".")
                block = ".".join(parts[1:2]) if parts[0] == "backbone" else parts[0]
                delta = (final["model"][key].float() - value.float()).pow(2).sum().item()
                base = value.float().pow(2).sum().item()
                entry = blocks.setdefault(block, [0.0, 0.0])
                entry[0] += delta
                entry[1] += base
            for block, (delta, base) in blocks.items():
                changes.append(
                    {
                        "request": request,
                        "block": block,
                        "delta_l2": float(np.sqrt(delta)),
                        "relative_change": float(np.sqrt(delta / max(base, 1e-30))),
                    }
                )
        tables = run.path / "tables"
        save(tables / "parameter_restore_counterfactuals.csv", counterfactual)
        save(tables / "block_parameter_change.csv", changes)
        save(tables / "shift_alignment.csv", alignment)
        write_json(
            run.path / "summary.json",
            {
                "device": device,
                "precision": "float32 forward, no AMP; small differences from saved AMP metrics are expected",
                "test_artifacts_read": False,
                "retained_training_images_read": 0,
                "not_a_contribution_result": True,
            },
        )
        for record in counterfactual:
            print(
                record["request"],
                record["variant"],
                *(f"{k}={record[k]:.4f}" for k in record if k not in {"request", "variant"}),
            )
        for record in alignment:
            print(record)
        for record in sorted(changes, key=lambda r: -r["relative_change"])[:14]:
            print(record)


if __name__ == "__main__":
    main()
