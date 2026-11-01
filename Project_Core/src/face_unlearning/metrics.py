"""Exact, chunked cosine retrieval with explicit self-exclusion and macro metrics."""

import numpy as np
import torch
import torch.nn.functional as F


def _matrix(value):
    value = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if value.ndim != 2 or not len(value) or not torch.isfinite(value).all():
        raise ValueError("Embeddings must be finite non-empty [N,D] arrays")
    if (value.norm(dim=1) <= 1e-12).any():
        raise ValueError("Zero embeddings are invalid for cosine retrieval")
    return F.normalize(value, dim=1)


def retrieval(
    query_embeddings,
    query_labels,
    gallery_embeddings,
    gallery_labels,
    query_ids,
    gallery_ids,
    chunk_size=128,
):
    q, g = _matrix(query_embeddings), _matrix(gallery_embeddings)
    q_labels, g_labels = np.asarray(query_labels), np.asarray(gallery_labels)
    q_ids, g_ids = np.asarray(query_ids), np.asarray(gallery_ids)
    if q.shape[1] != g.shape[1] or chunk_size < 1:
        raise ValueError("Embedding dimensions/chunk_size are invalid")
    if any(a.ndim != 1 for a in (q_labels, g_labels, q_ids, g_ids)):
        raise ValueError("Labels and image IDs must be one-dimensional")
    # Canonical strings make overlapping numeric/string IDs obey the same self-exclusion.
    q_labels, g_labels = q_labels.astype(str), g_labels.astype(str)
    q_ids, g_ids = q_ids.astype(str), g_ids.astype(str)
    if any(not value.strip() for array in (q_labels, g_labels, q_ids, g_ids) for value in array):
        raise ValueError("Labels and image IDs must not be empty")
    if len(q) != len(q_labels) or len(q) != len(q_ids):
        raise ValueError("Query metadata lengths do not match")
    if len(g) != len(g_labels) or len(g) != len(g_ids):
        raise ValueError("Gallery metadata lengths do not match")
    if len(set(g_ids.tolist())) != len(g_ids) or len(set(q_ids.tolist())) != len(q_ids):
        raise ValueError("Image IDs must be unique within each query/gallery set")
    gallery_identity = dict(zip(g_ids.tolist(), g_labels.tolist(), strict=True))
    if any(
        image_id in gallery_identity and gallery_identity[image_id] != label
        for image_id, label in zip(q_ids.tolist(), q_labels.tolist(), strict=True)
    ):
        raise ValueError("Overlapping image IDs have inconsistent identity labels")
    rows = []
    for start in range(0, len(q), chunk_size):
        scores = (q[start : start + chunk_size] @ g.T).numpy()
        for offset, score in enumerate(scores):
            index = start + offset
            eligible = np.flatnonzero(g_ids != q_ids[index])
            # Stable tie-breaking follows the immutable gallery manifest order.
            ranked = eligible[np.argsort(-score[eligible], kind="stable")]
            matches = g_labels[ranked] == q_labels[index]
            positives = int(matches.sum())
            if not positives:
                raise ValueError(
                    f"Query {q_ids[index]} has no gallery positive after self-exclusion"
                )
            precision = np.cumsum(matches) / np.arange(1, len(matches) + 1)
            rows.append(
                {
                    "query_id": str(q_ids[index]),
                    "identity": str(q_labels[index]),
                    "positives": positives,
                    "rank1": float(matches[0]),
                    "ap": float(precision[matches].sum() / positives),
                }
            )
    identities = sorted({r["identity"] for r in rows})
    per_identity = []
    for identity in identities:
        selected = [r for r in rows if r["identity"] == identity]
        per_identity.append(
            {
                "identity": identity,
                "queries": len(selected),
                "rank1": float(np.mean([r["rank1"] for r in selected])),
                "map": float(np.mean([r["ap"] for r in selected])),
            }
        )
    return {
        "query_count": len(rows),
        "identity_count": len(identities),
        "rank1": float(np.mean([r["rank1"] for r in rows])),
        "map": float(np.mean([r["ap"] for r in rows])),
        "macro_rank1": float(np.mean([r["rank1"] for r in per_identity])),
        "macro_map": float(np.mean([r["map"] for r in per_identity])),
        "per_query": rows,
        "per_identity": per_identity,
    }


def cluster_compactness(embeddings, labels):
    z = _matrix(embeddings)
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(z):
        raise ValueError("Label length mismatch")
    values = []
    for identity in np.unique(labels):
        subset = z[np.flatnonzero(labels == identity)]
        n = len(subset)
        if n > 1:
            # sum over off-diagonal dot products without allocating an N x N matrix.
            value = (subset.sum(dim=0).square().sum() - n) / (n * (n - 1))
            values.append(float(value))
    if not values:
        raise ValueError("Compactness requires at least one identity with two images")
    return float(np.mean(values))
