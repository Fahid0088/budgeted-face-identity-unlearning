"""Live retrieval over the saved sealed-test embeddings. Inference-free and training-free.

Ranking follows face_unlearning.metrics.retrieval exactly: cosine on L2-normalised float32 embeddings, the query's
own image excluded, stable ties in gallery order, AP over all eligible positives. The three gallery views match
face_unlearning.robust_eval.robust_views:
- raw: the arm's own embeddings for query and gallery;
- centered: both sides centred on the gallery mean;
- cached: the query from the arm, the gallery from the Original model of the same cell.
"""

from collections import OrderedDict

import numpy as np

from . import data

VIEWS = ("raw", "centered", "cached_original_gallery")
_CACHE = OrderedDict()


def _normalise(z):
    z = np.asarray(z, dtype=np.float32)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def load(cell, arm):
    key = (cell, arm)
    if key not in _CACHE:
        with np.load(data.arm_dir(cell, arm) / "embeddings.npz", allow_pickle=False) as values:
            _CACHE[key] = (_normalise(values["embeddings"]), values["identities"].astype(str),
                           values["image_ids"].astype(str))
        while len(_CACHE) > 64:
            _CACHE.popitem(last=False)
    return _CACHE[key]


def view_embeddings(cell, arm, view):
    """(query matrix, gallery matrix, identities, image ids) for one arm and gallery view."""
    z, identities, ids = load(cell, arm)
    if view == "raw":
        return z, z, identities, ids
    if view == "centered":
        mean = z.mean(axis=0, keepdims=True)
        c = _normalise(z - mean)
        return c, c, identities, ids
    if view == "cached_original_gallery":
        original, o_identities, o_ids = load(cell, "Original")
        if o_ids.tolist() != ids.tolist():
            raise ValueError("Original gallery order differs")
        return z, original, identities, ids
    raise ValueError(f"Unknown view {view}")


def rank_query(q, g, identities, ids, index):
    """Ranked gallery indices (self excluded), AP and Rank-1 for query `index`."""
    scores = g @ q[index]
    eligible = np.flatnonzero(ids != ids[index])
    ranked = eligible[np.argsort(-scores[eligible], kind="stable")]
    matches = identities[ranked] == identities[index]
    positives = int(matches.sum())
    precision = np.cumsum(matches) / np.arange(1, len(matches) + 1)
    ap = float(precision[matches].sum() / positives) if positives else None
    return ranked, scores, matches, {"ap": ap, "rank1": float(matches[0]), "positives": positives}


def query_options(cell_name):
    """The target's test images, and one image per other identity, from the Original gallery."""
    cell = data.cells()[cell_name]
    _, identities, ids = load(cell_name, "Original")
    target = [i for i, who in zip(ids.tolist(), identities.tolist(), strict=True) if who == cell["target"]]
    others = {}
    for image_id, who in zip(ids.tolist(), identities.tolist(), strict=True):
        if who != cell["target"]:
            others.setdefault(who, image_id)
    return {"target": target, "others": [{"identity": k, "image_id": v} for k, v in sorted(others.items())]}


def compare(cell_name, query_id, view="raw", k=10):
    cell = data.cells()[cell_name]
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view}")
    columns = []
    for arm in data.DEMO_ARMS:
        info = cell["arms"].get(arm)
        if not info or not info.get("saved"):
            columns.append({"arm": arm, **data.ARMS[arm], "available": False,
                            "reason": info["status"] if info else "not run"})
            continue
        q, g, identities, ids = view_embeddings(cell_name, arm, "raw" if arm == "Original" and view ==
                                                "cached_original_gallery" else view)
        where = np.flatnonzero(ids == query_id)
        if not len(where):
            raise ValueError(f"Query {query_id} is not in the test gallery")
        index = int(where[0])
        ranked, scores, matches, metrics = rank_query(q, g, identities, ids, index)
        target_ranks = [int(r) + 1 for r in np.flatnonzero(identities[ranked] == cell["target"])]
        columns.append({
            "arm": arm, **data.ARMS[arm], "available": True, "gamma": info.get("gamma"),
            "metrics": metrics, "target_ranks": target_ranks[:5],
            "results": [{"rank": r + 1, "image_id": str(ids[j]), "identity": str(identities[j]),
                         "score": float(scores[j]), "match": bool(matches[r]),
                         "target": str(identities[j]) == cell["target"]} for r, j in enumerate(ranked[:k])],
        })
    _, identities, _ = load(cell_name, "Original")
    query_identity = str(identities[np.flatnonzero(load(cell_name, "Original")[2] == query_id)[0]])
    return {"cell": cell_name, "target": cell["target"], "query": query_id, "query_identity": query_identity,
            "query_is_target": query_identity == cell["target"], "view": view, "columns": columns,
            "source": data.rel(data.RELEASE / cell_name) + "/<arm>/test_base/embeddings.npz"}


def cell_check(cell_name):
    """Recompute every demo arm's forgotten and retained metrics with the project's own evaluation code."""
    from face_unlearning.robust_eval import robust_views

    cell = data.cells()[cell_name]
    baseline = data.arm_dir(cell_name, "Original")
    rows = []
    for arm in data.DEMO_ARMS:
        info = cell["arms"].get(arm)
        if not info or not info.get("saved"):
            continue
        live = robust_views(data.arm_dir(cell_name, arm), baseline, {cell["target"]}, None, write=False)
        saved = data.saved_metrics(cell_name, arm)
        for view in VIEWS:
            for scope in ("forgotten", "retained"):
                a, b = live[view][scope]["map"], saved[view][scope]["map"]
                rows.append({"arm": arm, "view": view, "scope": scope, "live": a, "saved": b, "diff": abs(a - b)})
    return {"cell": cell_name, "rows": rows, "max_diff": max(r["diff"] for r in rows),
            "source": "face_unlearning.robust_eval.robust_views vs saved robust_metrics.json"}
