import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


an = load("analyze_phase6")


def arm(retained, forgotten=0.1, rank1=0.25, compact=0.5, ext=0.2):
    return {"test_raw_retained_map": retained, "test_raw_forgotten_map": forgotten,
            "test_raw_forgotten_rank1": rank1, "test_raw_forgotten_compactness": compact,
            "test_ext_raw_forgotten_map": ext, "test_ext_centered_forgotten_map": ext}


def test_bound_is_one_sided_and_ordered():
    d = np.linspace(0.0, 0.04, 12)
    lo, hi = an.bound(d, "lower"), an.bound(d, "upper")
    assert lo < d.mean() < hi
    assert an.bound([0.02] * 5, "lower") == pytest.approx(0.02)
    assert an.bound([], "lower") is None


def test_missing_cells_are_listed_and_count_against_matching():
    cells = {f"c{i}": {"real_B25": arm(0.85), "uniform_B3R": arm(0.85)} for i in range(5)}
    cells["c5"] = {"uniform_B3R": arm(0.85)}  # no feasible B25: missing, never imputed
    out = an.contrast(cells, "real_B25", "uniform_B3R", "test_raw_retained_map", "lower", -0.01, match=True)
    assert out["missing"] == ["c5"] and out["n_pairs"] == 5
    assert out["matched_fraction_incl_missing"] == pytest.approx(5 / 6)
    cells.update({f"m{i}": {"uniform_B3R": arm(0.85)} for i in range(2)})
    out = an.contrast(cells, "real_B25", "uniform_B3R", "test_raw_retained_map", "lower", -0.01, match=True)
    assert out["matched_fraction_incl_missing"] == pytest.approx(5 / 8) and out["pass"] is False


def test_unmatched_forgetting_fails_even_with_good_retention():
    cells = {f"c{i}": {"real_B25": arm(0.90, forgotten=0.5), "uniform_B3R": arm(0.85, forgotten=0.1)}
             for i in range(6)}
    out = an.contrast(cells, "real_B25", "uniform_B3R", "test_raw_retained_map", "lower", -0.01, match=True)
    assert out["lower_bound"] > 0 and out["matched"] == 0 and out["pass"] is False


def test_c4_upper_bound_rule():
    cells = {f"c{i}": {"real_B25": arm(0.85, ext=0.30), "uniform_B3R": arm(0.85, ext=0.20)} for i in range(6)}
    out = an.contrast(cells, "real_B25", "uniform_B3R", "test_ext_raw_forgotten_map", "upper", 0.05)
    assert out["upper_bound"] == pytest.approx(0.10) and out["pass"] is False


def test_firewall_rejects_development_cells_and_proxy_draws_differ():
    from face_unlearning import phase6
    entry = {"role": "primary", "overrides": {"original_sha256": phase6.SEED42}}
    with pytest.raises(ValueError):
        phase6.firewall({"k": 1, "request_id": "K1_high_00"}, {"original_sha256": phase6.SEED42}, entry)
    phase6.firewall({"k": 1, "request_id": "K1_high_02"}, {"original_sha256": phase6.SEED42}, entry)
    assert phase6.proxy_seed("P6_high_s42_00") != phase6.proxy_seed("P6_high_s42_01")
