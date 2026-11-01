"""Paired subset summaries; every checkpoint uses its own unchanged 400-image gallery."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .artifacts import write_json
from .data_protocol import csv_bytes, read_csv
from .group_metrics import group_deltas
from .training_eval import evaluate_model


def summarize_evaluation(output, forgotten, groups, baseline=None):
    output = Path(output)
    identities = read_csv(output / "per_identity.csv")
    queries = read_csv(output / "per_query.csv")
    with np.load(output / "embeddings.npz") as values:
        correctness = dict(
            zip(
                values["image_ids"].tolist(),
                (values["labels"] == values["predictions"]).tolist(),
                strict=True,
            )
        )
    for query in queries:
        query["head_correct"] = int(correctness[query["query_id"]])
    summary = {}
    for scope in ["forgotten", "retained", "all"]:
        selected = [
            r
            for r in identities
            if scope == "all" or ((r["identity"] in forgotten) == (scope == "forgotten"))
        ]
        q = [r for r in queries if r["identity"] in {s["identity"] for s in selected}]
        if not selected:
            raise ValueError("Empty forgotten/retained evaluation scope")
        summary[scope] = {
            metric: float(np.mean([float(r[metric]) for r in selected]))
            for metric in ("rank1", "map", "compactness")
        }
        summary[scope].update(
            identities=len(selected),
            queries=len(q),
            head_accuracy=float(np.mean([r["head_correct"] for r in q])),
        )
    (output / "classification_per_query.csv").write_bytes(
        csv_bytes(queries, ["query_id", "identity", "group", "head_correct"])
    )
    if baseline is not None:
        deltas = group_deltas(
            read_csv(Path(baseline) / "per_identity.csv"), identities, groups, forgotten
        )
        (output / "group_deltas.csv").write_bytes(csv_bytes(deltas, list(deltas[0])))
        summary["group_deltas"] = deltas
    write_json(output / "subset_metrics.json", summary)
    return summary


def evaluate(model, dataset, groups, original_config, output, forgotten, baseline=None):
    result = evaluate_model(model, dataset, groups, original_config, output)
    # Evaluation logits never take a ground-truth-dependent margin.
    with np.load(Path(output) / "embeddings.npz") as values, torch.inference_mode():
        z = torch.tensor(values["embeddings"], device=original_config["device"])
        target = torch.tensor(values["labels"], device=original_config["device"])
        logits = model.classifier(z, None).float()
        ce = F.cross_entropy(logits, target, reduction="none").cpu().tolist()
        per_query = [
            {"query_id": str(i), "identity": str(identity), "head_ce": loss}
            for i, identity, loss in zip(values["image_ids"], values["identities"], ce, strict=True)
        ]
    (Path(output) / "classification_loss_per_query.csv").write_bytes(
        csv_bytes(per_query, ["query_id", "identity", "head_ce"])
    )
    summary = summarize_evaluation(output, forgotten, groups, baseline)
    for scope in ("all", "forgotten", "retained"):
        selected = [
            r["head_ce"]
            for r in per_query
            if scope == "all" or ((r["identity"] in forgotten) == (scope == "forgotten"))
        ]
        summary[scope]["head_ce_fp32_from_exported_embeddings"] = float(np.mean(selected))
    write_json(Path(output) / "subset_metrics.json", summary)
    return result, summary
