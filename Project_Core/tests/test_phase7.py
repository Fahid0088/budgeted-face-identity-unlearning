import importlib.util

import numpy as np
import pytest

from face_unlearning import phase7_stats as s
from face_unlearning.paths import ROOT


def test_boot_bound_matches_frozen_phase6_code():
    spec = importlib.util.spec_from_file_location("a6", ROOT / "Project_Core/scripts/analyze_phase6.py")
    a6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a6)
    d = np.random.default_rng(3).normal(0.01, 0.02, size=37)
    assert s.boot_bound(d, "lower") == a6.bound(d, "lower")
    assert s.boot_bound(d, "upper") == a6.bound(d, "upper")
    assert s.boot_bound([], "lower") is None


def test_boot_p_and_bound_agree_on_side_of_margin():
    d = np.random.default_rng(4).normal(0.03, 0.01, size=30)
    lb = s.boot_bound(d, "lower")
    assert (s.boot_p(d, 0.01, "lower") <= 0.05) == (lb >= 0.01)
    ub = s.boot_bound(-d, "upper")
    assert (s.boot_p(-d, -0.01, "upper") <= 0.05) == (ub <= -0.01)


def test_hierarchical_bootstrap_is_wider_with_model_effects():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(6), 8)
    d = rng.normal(0, 0.002, size=48) + rng.normal(0, 0.02, size=6)[groups]
    flat = d.mean() - s.boot_bound(d, "lower")
    hier = d.mean() - s.hier_bound(d, groups, "lower", resamples=4000)
    assert hier > flat


def test_hierarchical_single_cell_groups_equal_to_flat_in_distribution():
    d = np.arange(10, dtype=float)
    m = s.hier_means(d, np.arange(10), seed=1, resamples=3000)
    assert abs(m.mean() - d.mean()) < 0.15


def test_sign_flip_exact_small_sample():
    # all positive and identical: only the observed pattern reaches the observed mean -> p = 1 / 2^n
    p = s.sign_flip_p([0.02] * 5, 0.0, "lower")
    assert p == pytest.approx(1 / 32)
    assert s.sign_flip_p([0.02] * 5, 0.0, "upper") == pytest.approx(1.0)
    assert s.sign_flip_p([], 0.0, "lower") is None


def test_sign_flip_margin_shift_and_monte_carlo():
    d = np.random.default_rng(6).normal(0.0, 0.01, size=40)
    p_easy = s.sign_flip_p(d, -0.05, "lower", draws=20000)
    p_hard = s.sign_flip_p(d, 0.05, "lower", draws=20000)
    assert p_easy < 0.01
    assert p_hard > 0.99


def test_holm_step_down_stops_at_first_failure():
    out = s.holm({"a": 0.01, "b": 0.02, "c": 0.04})
    assert out["a"]["reject"] and out["a"]["level"] == pytest.approx(0.05 / 3)
    assert out["b"]["reject"] and out["b"]["level"] == pytest.approx(0.025)
    assert out["c"]["reject"]
    out = s.holm({"a": 0.03, "b": 0.001, "c": None})
    assert out["b"]["reject"] and not out["a"]["reject"] and not out["c"]["reject"]


def test_fixed_sequence_gatekeeping():
    out = s.fixed_sequence([("E1", True), ("E2", False), ("E3", True)])
    assert [o["confirmed"] for o in out] == [True, False, False]
    assert out[2]["tested_confirmatory"] is False and out[2]["frozen_rule_pass"] is True


def test_matched_uses_frozen_tolerances():
    a = {"forgotten_map": 0.20, "forgotten_rank1": 0.25, "forgotten_compactness": 0.05}
    assert s.matched(a, {"forgotten_map": 0.25, "forgotten_rank1": 0.5, "forgotten_compactness": 0.15})
    assert not s.matched(a, {"forgotten_map": 0.2501, "forgotten_rank1": 0.25, "forgotten_compactness": 0.05})


def test_shared_shift_pure_translation_and_identity_specific():
    rng = np.random.default_rng(7)
    ids = np.repeat(np.arange(20), 4)
    o = rng.normal(size=(80, 16))
    o /= np.linalg.norm(o, axis=1, keepdims=True)
    same = s.shared_shift(o, o, ids)
    assert same["centroid_cosine_mean"] == pytest.approx(1.0)
    common = o + 0.3 * np.eye(16)[0]
    assert s.shared_shift(o, common, ids)["shared_share"] > 0.5
    specific = o + 0.3 * rng.normal(size=(20, 16))[ids]
    assert s.shared_shift(o, specific, ids)["shared_share"] < 0.2
