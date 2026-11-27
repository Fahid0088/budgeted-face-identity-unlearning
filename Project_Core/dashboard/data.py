"""Read-only loaders for the saved Phase 6 release and the exported Phase 7 results.

Nothing here writes outside Project_Core/dashboard/.cache. Every value the dashboard shows comes from one of the
files named in SOURCES, so each payload carries the relative path it was read from.
"""

import csv
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from face_unlearning.paths import ROOT

RELEASE = ROOT / "Runs/phase6_test_release/20261119T175658440747Z_release"
RESULTS = ROOT / "Results"
TABLES = RESULTS / "phase7/tables"
FIGURE_DATA = RESULTS / "phase7/figures"
PAPER_FIGURES = ROOT / "Technical_Research_Paper/paper/figures"
IMAGES = ROOT / "Data/raw/img_align_celeba"

ARMS = {
    "Original": {"label": "Original", "budget": "before forgetting"},
    "no_repair": {"label": "No repair", "budget": "B = 0"},
    "real_B25": {"label": "Real B25", "budget": "B = 25 retained"},
    "proxy_P25": {"label": "Proxy P25", "budget": "P = 25 outside"},
    "uniform_B3R": {"label": "Uniform B3R", "budget": "B = 297 retained"},
    "lu_weighted_B3R": {"label": "LU-weighted B3R", "budget": "B = 297 retained"},
    "uniform_B3R_no_pilot": {"label": "Uniform B3R, no pilot", "budget": "B = 297 retained"},
    "retrain": {"label": "Retrain without target", "budget": "full retained set"},
}
DEMO_ARMS = ("Original", "no_repair", "real_B25", "proxy_P25", "uniform_B3R")
STRATA = ("high", "medium", "low")
IMAGE_ID = re.compile(r"^\d{6}\.jpg$")


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def num(value):
    """CSV cell to float; empty or non-numeric cells become None (never 0)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def endpoints():
    return read_csv(RELEASE / "test_endpoints.csv")


@lru_cache(maxsize=1)
def cells():
    """Cell -> metadata, sealed target identity and which demo arms have a saved endpoint."""
    out = {}
    for row in endpoints():
        cell = out.setdefault(row["cell"], {"cell": row["cell"], "stratum": row["stratum"], "model": row["model"],
                                             "split": row["split"], "arms": {}})
        cell["arms"][row["arm"]] = {"status": row["status"], "gamma": num(row["gamma"])}
    for name, cell in out.items():
        sealed = read_json(RELEASE / name / "Original/sealed_test/SEALED.json")
        cell["target"] = str(sealed["target"])
        for arm, info in cell["arms"].items():
            info["saved"] = (RELEASE / name / arm / "test_base/embeddings.npz").exists()
    return out


def cell_label(cell):
    split = {"original": "", "rot1": "rotated split 1", "rot2": "rotated split 2", "balanced": "balanced split"}
    extra = split.get(cell["split"], cell["split"])
    model = cell["model"].replace("s", "seed ") if cell["model"].startswith("s") else cell["model"]
    return ", ".join(x for x in (model, extra) if x)


def arm_dir(cell, arm):
    path = RELEASE / cell / arm / "test_base"
    if not (path / "embeddings.npz").exists():
        raise FileNotFoundError(f"No saved endpoint for {arm} in {cell}")
    return path


def saved_metrics(cell, arm):
    return read_json(arm_dir(cell, arm) / "robust_metrics.json")


def image_path(image_id):
    """Local CelebA file for an image id; validated so the server can never read outside the image folder."""
    if not IMAGE_ID.match(image_id):
        raise ValueError("Invalid image id")
    path = IMAGES / image_id
    if not path.is_file():
        raise FileNotFoundError(image_id)
    return path
