"""Reject retention gains when a forgetting constraint is weaker than the frozen rule."""

import runpy
from pathlib import Path

import pytest

FEASIBLE = runpy.run_path(str(Path(__file__).parents[1] / "scripts/analyze_phase4.py"))["feasible"]


@pytest.mark.parametrize(
    "metric,value",
    [("forgotten_map", 0.201), ("forgotten_rank1", 0.501), ("forgotten_compactness", 0.301)],
)
def test_each_frozen_forgetting_constraint_independently_blocks_candidate(metric, value):
    reference = {
        "validation": {"forgotten_map": 0.15, "forgotten_rank1": 0.25, "forgotten_compactness": 0.2}
    }
    candidate = {
        "validation": {
            "forgotten_map": 0.15,
            "forgotten_rank1": 0.25,
            "forgotten_compactness": 0.2,
            "retained_map": 1.0,
        }
    }
    candidate["validation"][metric] = value
    passed, _ = FEASIBLE(candidate, reference)
    assert not passed  # Perfect retention never compensates for violated forgetting.


def test_declared_forgetting_boundaries_are_inclusive():
    reference = {
        "validation": {"forgotten_map": 0.15, "forgotten_rank1": 0.25, "forgotten_compactness": 0.2}
    }
    candidate = {
        "validation": {"forgotten_map": 0.2, "forgotten_rank1": 0.5, "forgotten_compactness": 0.3}
    }
    passed, checks = FEASIBLE(candidate, reference)
    assert passed and all(checks.values())
