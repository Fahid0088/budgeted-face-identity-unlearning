import random

import numpy as np
import pytest
import torch

from face_unlearning.budget import AccessLedger, allocate_slots, select_retained
from face_unlearning.losses import dispersion_loss, embedding_preservation_loss
from face_unlearning.metrics import cluster_compactness, retrieval
from face_unlearning.model import CosFaceHead


def test_retrieval_ap_matches_hand_calculation():
    # Ranked labels B,A,B,A => AP=(1/2+2/4)/2=0.5; Rank1=0.
    result = retrieval(
        [[1.0, 0.0]],
        ["a"],
        [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]],
        ["b", "a", "b", "a"],
        ["query"],
        ["g0", "g1", "g2", "g3"],
    )
    assert result["map"] == pytest.approx(0.5)
    assert result["rank1"] == 0


def test_self_exclusion_does_not_hide_incorrect_nearest_neighbor():
    result = retrieval(
        [[1.0, 0.0]],
        ["a"],
        [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]],
        ["a", "b", "a"],
        ["same"],
        ["same", "negative", "positive"],
    )
    assert result["rank1"] == 0
    assert result["map"] == pytest.approx(0.5)
    assert result["per_query"][0]["positives"] == 1


def test_retrieval_chunk_size_invariance_and_macro_averaging():
    q = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    g = [[1.0, 0.0], [0.0, 1.0]]
    args = (q, ["a", "a", "b"], g, ["a", "b"], ["q0", "q1", "q2"], ["a0", "b0"])
    one = retrieval(*args, chunk_size=1)
    many = retrieval(*args, chunk_size=128)
    assert one == many
    assert one["rank1"] == pytest.approx(2 / 3)
    assert one["macro_rank1"] == pytest.approx(0.5)
    assert one["macro_map"] == pytest.approx(0.75)


def test_retrieval_rejects_no_positive_duplicate_id_and_zero_vector():
    with pytest.raises(ValueError, match="no gallery positive"):
        retrieval([[1.0, 0.0]], [0], [[1.0, 0.0]], [0], ["same"], ["same"])
    with pytest.raises(ValueError, match="unique"):
        retrieval([[1.0, 0.0]], [0], [[1.0, 0.0], [1.0, 0.0]], [0, 0], ["q"], ["g", "g"])
    with pytest.raises(ValueError, match="Zero"):
        retrieval([[0.0, 0.0]], [0], [[1.0, 0.0]], [0], ["q"], ["g"])


def test_compactness_matches_explicit_pair_average():
    z = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    labels = np.array([0, 0, 0, 1, 1])
    direct = []
    for identity in [0, 1]:
        subset = z[labels == identity]
        direct.append(
            np.mean([a @ b for i, a in enumerate(subset) for j, b in enumerate(subset) if i != j])
        )
    assert cluster_compactness(z, labels) == pytest.approx(np.mean(direct))


@pytest.mark.parametrize("hard,expected", [(False, 0.72), (True, 0.96)])
def test_dispersion_anchor_weighting_matches_paper(hard, expected):
    z = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, -1.0]], requires_grad=True
    )
    labels = torch.tensor([0, 0, 1, 1, 1])
    loss = dispersion_loss(z, labels, margin=0.2, hard=hard)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("hard", [False, True])
def test_dispersion_skips_singletons_and_self_pairs(hard):
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    assert dispersion_loss(z, torch.tensor([0, 0, 1]), hard=hard).item() == pytest.approx(1.2)
    zero = dispersion_loss(z, torch.arange(3), hard=hard)
    assert zero.item() == 0
    zero.backward()
    assert torch.isfinite(z.grad).all()


def test_preservation_detaches_reference_and_uses_squared_distance():
    current = torch.tensor([[1.0, 0.0]], requires_grad=True)
    original = torch.tensor([[-1.0, 0.0]], requires_grad=True)
    value = embedding_preservation_loss(current, original)
    assert value.item() == pytest.approx(4.0)
    value.backward()
    assert original.grad is None


def test_capped_allocation_redistributes_and_breaks_ties_deterministically():
    assert allocate_slots({"low": 100.0, "high": 1.0}, {"low": 3, "high": 15}, 10) == {
        "low": 3,
        "high": 7,
    }
    assert allocate_slots({"b": 1.0, "a": 1.0}, {"b": 5, "a": 5}, 3) == {"b": 1, "a": 2}
    assert sum(allocate_slots({"a": 0.0, "b": 0.0}, {"a": 1, "b": 5}, 4).values()) == 4
    with pytest.raises(ValueError):
        allocate_slots({"a": 1.0}, {"a": 1}, 2)


def test_allocation_invariants_across_random_saturating_cases():
    rng = random.Random(2026)
    for _ in range(150):
        capacities = {str(i): rng.randrange(0, 15) for i in range(rng.randrange(1, 10))}
        weights = {k: rng.choice([0.0, rng.random() * 10]) for k in capacities}
        total = rng.randrange(sum(capacities.values()) + 1)
        allocation = allocate_slots(weights, capacities, total)
        assert sum(allocation.values()) == total
        assert all(0 <= allocation[k] <= capacities[k] for k in capacities)
        assert allocation == allocate_slots(weights, capacities, total)


@pytest.mark.parametrize(
    "method", ["random", "uniform", "count_only", "damage_only", "damage_count", "shuffled_damage"]
)
def test_selectors_have_exact_budget_coverage_caps_and_same_probes(method):
    pools = {"low": [f"l{i}" for i in range(4)], "high": [f"h{i}" for i in range(16)]}
    damage = {"low": 2.0, "high": 0.1}
    result = select_retained(pools, 9, damage, method=method, seed=42)
    images = [image for images in result["selected"].values() for image in images]
    assert len(images) == len(set(images)) == 9
    assert all(result["probes"][key] in result["selected"][key] for key in pools)
    assert all(1 <= result["allocations"][key] <= len(pools[key]) for key in pools)
    assert result == select_retained(pools, 9, damage, method=method, seed=42)
    assert (
        result["probes"] == select_retained(pools, 9, damage, method="uniform", seed=42)["probes"]
    )


def test_inverse_count_gives_more_slots_to_low_count_when_not_saturated():
    pools = {"low": [f"l{i}" for i in range(4)], "high": [f"h{i}" for i in range(16)]}
    result = select_retained(pools, 6, {"low": 1.0, "high": 1.0})
    assert result["allocations"]["low"] > result["allocations"]["high"]


def test_ledger_counts_union_and_rejects_access_without_mutating():
    ledger = AccessLedger({"a", "b", "c"}, 2)
    assert ledger.record(["a", "a"], "probe") == 1
    assert ledger.record(["a", "b"], "cache") == 2
    assert ledger.record(["a"], "reuse") == 2
    with pytest.raises(ValueError, match="exceeds budget"):
        ledger.record(["c"], "scan")
    with pytest.raises(ValueError, match="disallowed"):
        ledger.record(["test_image"], "leak")
    assert ledger.seen == {"a", "b"}


def test_cosface_inference_does_not_use_ground_truth_margin():
    head = CosFaceHead(2, 2, scale=1.0, margin=0.4)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2))
    z = torch.tensor([[1.0, 0.0]])
    assert torch.allclose(head(z), torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(head(z, torch.tensor([0])), torch.tensor([[0.6, 0.0]]))
