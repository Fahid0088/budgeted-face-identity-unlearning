"""Same-checkpoint held-out retrieval, classifier inference, group tables and gate."""

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .artifacts import write_json
from .data_protocol import csv_bytes
from .metrics import cluster_compactness, retrieval
from .training_backend import synchronize
from .training_data import load_batch


def evaluate_model(model, dataset, groups, config, output=None):
    model.eval()
    embeddings, labels, ids, predictions = [], [], [], []
    loss_sum, correct = 0.0, 0
    device = config["device"]
    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(dataset), config["training"]["batch_size"]):
            images, target, image_ids = load_batch(
                dataset,
                list(range(offset, min(len(dataset), offset + config["training"]["batch_size"]))),
                device,
            )
            with torch.autocast(
                device_type=device,
                dtype=torch.float16,
                enabled=config["training"]["amp"] and device == "cuda",
            ):
                z = model(images)
                # No label-dependent margin during evaluation, for either loss or accuracy.
                logits = model.classifier(z, None)
                loss_sum += float(F.cross_entropy(logits, target, reduction="sum"))
            pred = logits.argmax(1)
            correct += int((pred == target).sum())
            predictions.extend(pred.cpu().tolist())
            embeddings.append(z.float().cpu())
            labels.extend(target.cpu().tolist())
            ids.extend(image_ids)
    synchronize(device)
    z = torch.cat(embeddings)
    identities = [row["identity"] for row in dataset.rows]
    metrics = retrieval(z, identities, z, identities, ids, ids, chunk_size=128)
    identity_rows = metrics["per_identity"]
    for row in identity_rows:
        row["group"] = groups[row["identity"]]
        subset = [i for i, identity in enumerate(identities) if identity == row["identity"]]
        row["compactness"] = cluster_compactness(z[subset], [row["identity"]] * len(subset))
    for row in metrics["per_query"]:
        row["group"] = groups[row["identity"]]
    group_rows = []
    for group in ["all", "high", "medium", "low"]:
        selected = [r for r in identity_rows if group == "all" or r["group"] == group]
        if not selected:
            continue
        group_rows.append(
            {
                "group": group,
                "identities": len(selected),
                "queries": sum(r["queries"] for r in selected),
                "rank1": float(np.mean([r["rank1"] for r in selected])),
                "map": float(np.mean([r["map"] for r in selected])),
                "compactness": float(np.mean([r["compactness"] for r in selected])),
            }
        )
    result = {
        "classification_loss": loss_sum / len(dataset),
        "classification_accuracy": correct / len(dataset),
        "macro_rank1": metrics["macro_rank1"],
        "macro_map": metrics["macro_map"],
        "rank1": metrics["rank1"],
        "map": metrics["map"],
        "compactness": cluster_compactness(z, identities),
        "per_group": group_rows,
        "evaluation_seconds": time.perf_counter() - start,
        "query_count": len(dataset),
        "positives_per_query": sorted({r["positives"] for r in metrics["per_query"]}),
    }
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        (output / "per_query.csv").write_bytes(
            csv_bytes(
                metrics["per_query"], ["query_id", "identity", "group", "positives", "rank1", "ap"]
            )
        )
        (output / "per_identity.csv").write_bytes(
            csv_bytes(
                identity_rows, ["identity", "group", "queries", "rank1", "map", "compactness"]
            )
        )
        (output / "per_group.csv").write_bytes(
            csv_bytes(group_rows, ["group", "identities", "queries", "rank1", "map", "compactness"])
        )
        confusion = np.zeros((len(dataset.mapping), len(dataset.mapping)), dtype=np.int64)
        np.add.at(confusion, (labels, predictions), 1)
        np.savez_compressed(
            output / "embeddings.npz",
            embeddings=z.numpy(),
            identities=np.asarray(identities),
            image_ids=np.asarray(ids),
            labels=np.asarray(labels),
            predictions=np.asarray(predictions),
        )
        np.save(output / "confusion.npy", confusion)
        write_json(output / "metrics.json", result)
    return result


def selection_key(result):
    groups = [r for r in result["per_group"] if r["group"] != "all"]
    return [min(r["map"] for r in groups), result["macro_map"]]


def validation_gate(best, history, gate, updates):
    reasons = []
    if best["macro_rank1"] < gate["overall_min_macro_rank1"]:
        reasons.append("overall Rank1 below frozen threshold")
    if best["macro_map"] < gate["overall_min_macro_map"]:
        reasons.append("overall mAP below frozen threshold")
    for row in best["per_group"]:
        if row["group"] == "all":
            continue
        if (
            row["rank1"] < gate["per_group_min_macro_rank1"]
            or row["map"] < gate["per_group_min_macro_map"]
        ):
            reasons.append(f"{row['group']} below frozen group threshold")
    late = history[-gate["late_epochs"] :]
    if len(late) < gate["late_epochs"]:
        reasons.append("not enough late validation epochs to assess stability")
    if (
        late
        and min(r["validation"]["macro_map"] for r in late)
        < max(r["validation"]["macro_map"] for r in history)
        - gate["max_late_map_drop_from_run_best"]
    ):
        reasons.append("late validation mAP collapse exceeds frozen allowance")
    if updates < 1:
        reasons.append("no optimizer updates")
    return {"passed": not reasons, "reasons": reasons, "thresholds": gate}
