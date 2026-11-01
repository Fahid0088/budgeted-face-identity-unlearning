"""Independent numerical metric checks; fixtures are not face research results."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from face_unlearning.group_metrics import group_deltas
from face_unlearning.metrics import cluster_compactness, retrieval


def test_hand_computed_multirelevant_ap_and_stable_ties():
    gallery = np.array([[1, 0], [0.8, 0.6], [0.6, 0.8], [0, 1]])
    result = retrieval(
        [[1, 0]], ["A"], gallery, ["A", "B", "A", "A"], ["q"], ["g1", "g2", "g3", "g4"]
    )
    assert result["rank1"] == 1
    assert result["map"] == pytest.approx(29 / 36)
    tied = retrieval([[1, 0]], ["A"], [[1, 0]] * 3, ["B", "A", "A"], ["q"], ["b", "a1", "a2"])
    assert tied["rank1"] == 0 and tied["map"] == pytest.approx(7 / 12)


@pytest.mark.parametrize("chunk", [1, 7, 128])
def test_against_independent_numpy_ranking_and_sklearn_ap(chunk):
    rng = np.random.default_rng(37)
    g = rng.normal(size=(30, 11))
    q = g[:13] + rng.normal(scale=0.02, size=(13, 11))
    labels = np.repeat(np.arange(5), 6)
    result = retrieval(q, labels[:13], g, labels, np.arange(13), np.arange(30), chunk_size=chunk)
    # Independent float64 normalization and full matrix only in this tiny CPU test.
    similarities = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ (
        g / np.linalg.norm(g, axis=1, keepdims=True)
    ).T
    aps, ranks = [], []
    for index, scores in enumerate(similarities):
        allowed = np.arange(30) != index
        relevance = labels[allowed] == labels[index]
        ap = average_precision_score(relevance, scores[allowed])
        order = sorted(np.flatnonzero(allowed), key=lambda i: (-scores[i], i))
        ranks.append(float(labels[order[0]] == labels[index]))
        aps.append(ap)
        assert result["per_query"][index]["ap"] == pytest.approx(ap)
    assert result["map"] == pytest.approx(np.mean(aps))
    assert result["rank1"] == pytest.approx(np.mean(ranks))
    identity_aps = [np.mean(np.array(aps)[labels[:13] == i]) for i in np.unique(labels[:13])]
    assert result["macro_map"] == pytest.approx(np.mean(identity_aps))
    assert result["map"] != pytest.approx(result["macro_map"])


def test_same_pixels_different_ids_are_not_implicitly_excluded_and_self_is_excluded():
    # Content-duplicate removal is the manifest gate's responsibility; retrieval excludes image ID.
    result = retrieval(
        [[1, 0]], ["A"], [[1, 0], [1, 0], [0, 1]], ["A", "A", "B"], ["self"], ["self", "copy", "b"]
    )
    assert result["per_query"][0]["positives"] == 1 and result["map"] == 1
    with pytest.raises(ValueError, match="no gallery positive"):
        retrieval([[1, 0]], ["A"], [[1, 0], [0, 1]], ["A", "B"], ["self"], ["self", "b"])
    with pytest.raises(ValueError, match="inconsistent identity"):
        retrieval([[1, 0]], ["A"], [[1, 0], [0, 1]], ["B", "A"], ["same"], ["same", "a"])


def test_macro_compactness_matches_pair_loop_and_skips_singletons():
    z = np.array([[1.0, 0], [0, 1], [-1, 0], [1, 0], [1, 1], [0, 1]])
    labels = np.array(["a", "a", "a", "b", "b", "singleton"])
    unit = z / np.linalg.norm(z, axis=1, keepdims=True)
    expected = np.mean(
        [
            np.mean(
                [
                    np.dot(unit[i], unit[j])
                    for i in range(len(z))
                    for j in range(i + 1, len(z))
                    if labels[i] == labels[j] == identity
                ]
            )
            for identity in ("a", "b")
        ]
    )
    assert cluster_compactness(z, labels) == pytest.approx(expected, abs=1e-7)
    with pytest.raises(ValueError):
        cluster_compactness(z, labels[:, None])


def paired_rows():
    original = [
        {"identity": "a", "queries": 4, "rank1": 1.0, "map": 0.8},
        {"identity": "b", "queries": 1, "rank1": 0.5, "map": 0.4},
        {"identity": "c", "queries": 2, "rank1": 0.25, "map": 0.2},
    ]
    current = [
        {"identity": "c", "queries": 2, "rank1": 0.0, "map": 0.1},
        {"identity": "a", "queries": 4, "rank1": 0.5, "map": 0.6},
        {"identity": "b", "queries": 1, "rank1": 1.0, "map": 0.8},
    ]
    return original, current


def test_group_delta_pairs_by_identity_uses_macro_and_retained_complement():
    original, current = paired_rows()
    rows = group_deltas(original, current, {"a": "high", "b": "low", "c": "low"}, forgotten=["a"])
    retained = next(r for r in rows if r["scope"] == "retained" and r["group"] == "all")
    assert retained["identities"] == 2 and retained["queries"] == 3
    assert retained["rank1"] == 0.5 and retained["delta_rank1"] == 0.125
    assert retained["map"] == pytest.approx(0.45) and retained["delta_map"] == pytest.approx(0.15)
    forgotten = next(r for r in rows if r["scope"] == "forgotten" and r["group"] == "high")
    assert forgotten["delta_rank1"] == -0.5
    assert not any(r["scope"] == "retained" and r["group"] == "high" for r in rows)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "queries", "nan", "unknown_forget"])
def test_group_delta_rejects_unpaired_or_invalid_inputs(problem):
    before, after = paired_rows()
    forgotten = []
    if problem == "missing":
        after.pop()
    elif problem == "duplicate":
        after.append(after[0])
    elif problem == "queries":
        after[0]["queries"] = 99
    elif problem == "nan":
        after[0]["map"] = float("nan")
    elif problem == "unknown_forget":
        forgotten = ["unknown"]
    with pytest.raises(ValueError):
        group_deltas(before, after, {"a": "high", "b": "low", "c": "low"}, forgotten)


def test_numeric_and_string_image_ids_share_canonical_self_exclusion():
    with pytest.raises(ValueError, match="no gallery positive"):
        retrieval([[1, 0]], [1], [[1, 0]], ["1"], [7], ["7"])
    with pytest.raises(ValueError, match="unique"):
        retrieval([[1, 0]], [1], [[1, 0], [0, 1]], [1, 1], [0], [1, "1"])
    with pytest.raises(ValueError, match="empty"):
        retrieval([[1, 0]], [1], [[1, 0]], [1], [""], [1])
