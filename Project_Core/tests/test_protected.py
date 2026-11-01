"""Software-only fixtures for budget access ordering, targets and weighting."""

import pytest
import torch

from face_unlearning.budget import AccessLedger
from face_unlearning.protected_support import (
    BudgetDataset,
    LuClassPolicy,
    select_baseline,
    squared_distances,
)


def rows():
    return [
        {"identity": str(c), "image_id": f"{c}_{i}", "role": "train_candidate"}
        for c, n in enumerate([16, 8, 4])
        for i in range(n)
    ]


def test_all_baseline_cardinalities_caps_and_shared_probes():
    for multiple in [2, 3, 4]:
        results = {
            m: select_baseline(rows(), multiple, m, 44002)
            for m in ["random", "uniform", "count_only", "lu_weighted"]
        }
        for result in results.values():
            ids = [i for values in result["selected"].values() for i in values]
            assert len(ids) == len(set(ids)) == multiple * 3
            assert result == select_baseline(rows(), multiple, result["method"], 44002)
            assert result["probes"] == results["uniform"]["probes"]
            assert all(1 <= n <= [16, 8, 4][int(k)] for k, n in result["allocations"].items())
        assert results["uniform"]["selected"] == results["lu_weighted"]["selected"]
    with pytest.raises(ValueError, match="contribution"):
        select_baseline(rows(), 3, "damage_count", 44002)


def test_budget_rejects_before_any_dataset_or_file_initialization():
    ledger = AccessLedger({"0_0"}, 0)
    with pytest.raises(ValueError, match="exceeds budget"):
        BudgetDataset(
            rows()[:1], ledger, image_root="nonexistent", identity_to_label={}, preprocessing={}
        )
    assert not ledger.seen
    with pytest.raises(ValueError, match="Held-out"):
        BudgetDataset([{"image_id": "held", "role": "test"}], AccessLedger({"held"}, 1))


def test_preservation_is_squared_l2_not_dimension_mean_and_detaches_targets():
    current = torch.tensor([[1.0, 0.0]], requires_grad=True)
    original = torch.tensor([[0.0, 1.0]], requires_grad=True)
    error = squared_distances(current, original)
    assert error.item() == pytest.approx(2.0)
    error.mean().backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0.0, -2.0]]))
    assert original.grad is None
    assert squared_distances(current, 2 * current.detach()).item() == pytest.approx(0.0)


def test_lu_attacker_ascent_weights_hard_class_with_detached_defender_policy():
    policy = LuClassPolicy(["a", "b"], learning_rate=1.0)
    errors = torch.tensor([0.0, 1.0], requires_grad=True)
    w = policy.update_and_weights(errors, ["a", "b"], 44003, 1)
    assert policy.alpha[1] > policy.alpha[0]
    assert not w.requires_grad
    (w * errors).mean().backward()
    assert errors.grad is not None
    other = LuClassPolicy(["a", "b"], learning_rate=1.0)
    torch.testing.assert_close(w, other.update_and_weights(errors, ["a", "b"], 44003, 1))
    assert sum(policy.expectation_weights()) == pytest.approx(2.0)


def test_operational_no_pilot_does_not_prepare_or_lookup_shared_pilot(monkeypatch):
    from face_unlearning import train_protected

    class ContextReached(Exception):
        pass

    def forbidden(*args, **kwargs):
        pytest.fail("Operational control tried to prepare a pilot")

    def context(*args, **kwargs):
        raise ContextReached

    monkeypatch.setattr(train_protected, "prepare_pilot", forbidden)
    monkeypatch.setattr(train_protected, "context", context)
    with pytest.raises(ContextReached):
        train_protected.run_baseline({}, "not_a_real_request", "uniform", 3, 0.1, "no_pilot")
