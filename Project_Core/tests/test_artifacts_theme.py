import json

import pytest

from face_unlearning.artifacts import Run
from face_unlearning.theme import PALETTE, THEME, apply_theme


def test_locked_palette_and_plot_colors():
    from matplotlib import pyplot as plt

    assert list(PALETTE) == [
        "#282E2E",
        "#303028",
        "#877257",
        "#AFA07F",
        "#574034",
        "#A17F62",
        "#EAD5BE",
        "#E56800",
        "#A60000",
    ]
    apply_theme()
    assert plt.rcParams["figure.facecolor"] == "#EAD5BE"
    assert plt.rcParams["axes.labelcolor"] == "#282E2E"
    assert set(THEME["method_colors"].values()) <= set(PALETTE)
    assert set(plt.rcParams["axes.prop_cycle"].by_key()["color"]) <= set(PALETTE)


def test_runs_preserve_failures_and_capture_stdout_stderr(tmp_path):
    import sys

    run = Run("intentional_failure_fixture", {"synthetic": True}, "test", base=tmp_path)
    with pytest.raises(RuntimeError, match="intentional"), run:
        print("recorded stdout")
        print("recorded stderr", file=sys.stderr)
        run.metric(0, loss=1.0)
        raise RuntimeError("intentional test exception")
    meta = json.loads((run.path / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert meta["wall_seconds"] >= 0
    console = (run.path / "console.log").read_text(encoding="utf-8")
    assert "recorded stdout" in console and "recorded stderr" in console
    assert "intentional test exception" in (run.path / "failure.txt").read_text(encoding="utf-8")
    assert (run.path / "source_hashes.json").exists()
    assert (run.path / "environment.json").exists()
    assert len((run.path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 1
