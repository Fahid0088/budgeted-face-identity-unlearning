"""Robust validation views: gallery-centered, cached-Original gallery and extended evaluation."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .artifacts import file_sha256, write_json
from .data_protocol import csv_bytes, digest, json_bytes, read_csv
from .metrics import cluster_compactness, retrieval
from .paths import ROOT
from .training_data import preprocess_image
from .training_state import config_hash

VALIDATION_FILES = (
    "val_distractors.csv",
    "val_unseen.csv",
    "val_extra.csv",
    "proxy_pool.csv",
    "protocol.json",
)


def center_with(gallery, *others):
    """Subtract the gallery mean and renormalize; uses no training images."""
    gallery = torch.as_tensor(gallery, dtype=torch.float32)
    gallery = gallery / gallery.norm(dim=1, keepdim=True)
    mean = gallery.mean(dim=0, keepdim=True)
    results = [gallery - mean]
    for other in others:
        other = torch.as_tensor(other, dtype=torch.float32)
        results.append(other / other.norm(dim=1, keepdim=True) - mean)
    return [r / r.norm(dim=1, keepdim=True) for r in results]


def scoped(per_identity, forgotten, groups=None):
    summary = {}
    for scope in ("forgotten", "retained"):
        rows = [r for r in per_identity if (r["identity"] in forgotten) == (scope == "forgotten")]
        if rows:
            summary[scope] = {
                "rank1": float(np.mean([r["rank1"] for r in rows])),
                "map": float(np.mean([r["map"] for r in rows])),
                "identities": len(rows),
            }
    if groups is not None:
        retained = [r for r in per_identity if r["identity"] not in forgotten]
        for group in ("high", "medium", "low"):
            rows = [r for r in retained if groups[r["identity"]] == group]
            if rows:
                summary[f"retained_{group}"] = {
                    "rank1": float(np.mean([r["rank1"] for r in rows])),
                    "map": float(np.mean([r["map"] for r in rows])),
                    "identities": len(rows),
                }
    return summary


def compactness_by_scope(z, identities, forgotten):
    identities = np.asarray(identities).astype(str)
    summary = {}
    for scope in ("forgotten", "retained"):
        keep = np.array([(i in forgotten) == (scope == "forgotten") for i in identities])
        if keep.any():
            summary[scope] = cluster_compactness(z[keep], identities[keep])
    return summary


def robust_views(output, baseline, forgotten, groups, write=True):
    """Raw, centered and cached-Original-gallery metrics for one saved evaluation."""
    output, baseline = Path(output), Path(baseline)
    with np.load(output / "embeddings.npz") as values:
        z, identities, ids = values["embeddings"], values["identities"], values["image_ids"]
    with np.load(baseline / "embeddings.npz") as values:
        original = values["embeddings"]
        if values["image_ids"].tolist() != ids.tolist():
            raise ValueError("Baseline gallery order differs")
    views = {}
    raw = retrieval(z, identities, z, identities, ids, ids)
    views["raw"] = {
        **scoped(raw["per_identity"], forgotten, groups),
        "compactness": compactness_by_scope(torch.as_tensor(z), identities, forgotten),
    }
    centered = center_with(z)[0]
    result = retrieval(centered, identities, centered, identities, ids, ids)
    views["centered"] = {
        **scoped(result["per_identity"], forgotten, groups),
        "compactness": compactness_by_scope(centered, identities, forgotten),
    }
    cached = retrieval(z, identities, original, identities, ids, ids)
    views["cached_original_gallery"] = scoped(cached["per_identity"], forgotten, groups)
    if write:
        write_json(output / "robust_metrics.json", views)
    return views


def load_extended(config):
    """Load validation parts only. The sealed test bundle is hashed at build time, never read."""
    path = ROOT / config["extended_bundle"]
    registry = json.loads((path / "hashes.json").read_text(encoding="utf-8"))
    if registry["bundle_sha256"] != config["extended_bundle_sha256"]:
        raise ValueError("Extended bundle differs from the frozen one")
    if digest(json_bytes(registry["files"])) != registry["bundle_sha256"]:
        raise ValueError("Extended bundle registry hash mismatch")
    for name in VALIDATION_FILES:
        if file_sha256(path / name) != registry["files"][name]:
            raise ValueError(f"Changed extended manifest: {name}")
    return {name.removesuffix(".csv"): read_csv(path / name) for name in VALIDATION_FILES[:4]}


def extra_queries(extra_rows, identity, n_train):
    """Held-out queries for one identity; unused candidates are valid only under the active n."""
    rows = []
    for row in extra_rows:
        if row["identity"] != identity:
            continue
        if row["extra_source"] == "unused_candidate" and int(row["candidate_index"]) < n_train:
            continue
        rows.append(row)
    return rows


def extended_tensors(rows, cache_path, image_root, preprocessing):
    """Preprocess once and cache as tensors, since every run needs the same fixed images."""
    cache_path = Path(cache_path)
    key = config_hash({"ids": [r["image_id"] for r in rows], "preprocessing": preprocessing})
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached["key"] != key:
            raise ValueError("Extended tensor cache does not match its manifest")
        return cached["tensors"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = []
    for row in rows:
        path = Path(image_root) / row["relative_path"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Changed image bytes: {row['image_id']}")
        with Image.open(path) as image:
            tensors.append(preprocess_image(image, preprocessing, False))
    tensors = torch.stack(tensors)
    with cache_path.open("xb") as stream:
        torch.save({"key": key, "tensors": tensors}, stream)
    return tensors


def embed_tensors(model, tensors, amp, batch_size=64):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(tensors), batch_size):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                outputs.append(model(tensors[start : start + batch_size].to("cuda")).float().cpu())
    return torch.cat(outputs)


def extended_metrics(z_base, base_rows, z_distractor, distractor_rows, z_unseen, unseen_rows,
                     z_extra, extra_rows, forgotten, groups, output=None):
    """Forgotten and retained retrieval against the larger gallery, plus unseen-identity utility."""
    base_ids = [r["image_id"] for r in base_rows]
    base_labels = [r["identity"] for r in base_rows]
    gallery_parts = [torch.as_tensor(z_base)]
    gallery_ids, gallery_labels = list(base_ids), list(base_labels)
    if len(extra_rows):
        gallery_parts.append(z_extra)
        gallery_ids += [r["image_id"] for r in extra_rows]
        gallery_labels += [r["identity"] for r in extra_rows]
    gallery_parts.append(z_distractor)
    gallery_ids += [r["image_id"] for r in distractor_rows]
    gallery_labels += [r["identity"] for r in distractor_rows]
    gallery = torch.cat(gallery_parts)
    query_z = gallery[: len(base_ids) + len(extra_rows)]
    query_ids = gallery_ids[: len(query_z)]
    query_labels = gallery_labels[: len(query_z)]
    results = {
        "gallery_size": len(gallery),
        "forgotten_queries": sum(i in forgotten for i in query_labels),
        "retained_queries": sum(i not in forgotten for i in query_labels),
    }
    per_query = []
    for name, (g, q) in {
        "raw": (gallery, query_z),
        "centered": tuple(center_with(gallery, query_z)),
    }.items():
        result = retrieval(q, query_labels, g, gallery_labels, query_ids, gallery_ids)
        results[name] = scoped(result["per_identity"], forgotten, groups)
        per_query += [{"view": name, **row} for row in result["per_query"]]
        unseen_labels = [r["identity"] for r in unseen_rows]
        unseen_ids = [r["image_id"] for r in unseen_rows]
        unseen = z_unseen if name == "raw" else center_with(z_unseen)[0]
        utility = retrieval(unseen, unseen_labels, unseen, unseen_labels, unseen_ids, unseen_ids)
        results[name]["unseen_utility"] = {
            "rank1": utility["macro_rank1"],
            "map": utility["macro_map"],
            "identities": utility["identity_count"],
        }
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "extended_metrics.json", results)
        (output / "extended_per_query.csv").write_bytes(
            csv_bytes(per_query, ["view", "query_id", "identity", "positives", "rank1", "ap"])
        )
    return results
