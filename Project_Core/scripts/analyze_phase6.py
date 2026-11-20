"""Phase 6 confirmatory analysis of the released test endpoints (claims C1-C4 of the frozen spec).

    python Project_Core/scripts/analyze_phase6.py --release Runs/phase6_test_release/<stamp>_release

Unit: target identity on one original model (one primary cell). Statistics: paired differences over cells,
one-sided 95% bootstrap bounds (10,000 resamples of cells, seed 60606), pooled and per stratum.
Missing cells (no feasible gamma or a missing run) are never imputed. They are reported with every bound, and
they count as unmatched in the two-thirds matching condition of C2 and C3 (decided 2026-11-14, before any
Phase 6 test read). A claim covers only the strata that pass.
"""

import argparse
import csv
import importlib.util
import json
from collections import defaultdict

import numpy as np

from face_unlearning.paths import ROOT

SEED, RESAMPLES = 60606, 10000
spec = importlib.util.spec_from_file_location("a5", ROOT / "Project_Core/scripts/analyze_phase5.py")
a5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a5)


def bound(diffs, side):
    """One-sided 95% bootstrap bound of the mean paired difference ('lower' or 'upper')."""
    d = np.asarray(diffs, dtype=float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
    return float(np.quantile(means, 0.05 if side == "lower" else 0.95))


def matched_test(a, b):
    """Spec pairwise_match on test raw forgotten metrics (mAP 0.05, Rank-1 0.25, compactness 0.10)."""
    return a5.matched({"forgotten_map": a["test_raw_forgotten_map"], "forgotten_rank1": a["test_raw_forgotten_rank1"],
                       "forgotten_compactness": a["test_raw_forgotten_compactness"]},
                      {"forgotten_map": b["test_raw_forgotten_map"], "forgotten_rank1": b["test_raw_forgotten_rank1"],
                       "forgotten_compactness": b["test_raw_forgotten_compactness"]})


def contrast(cells, left, right, metric, side, threshold, match=False):
    """Paired contrast left - right over cells; cells missing either arm are listed, never imputed."""
    diffs, missing, matched = [], [], 0
    for cell, arms in cells.items():
        if left not in arms or right not in arms:
            missing.append(cell)
            continue
        a, b = arms[left], arms[right]
        if a.get(metric) in (None, "") or b.get(metric) in (None, ""):
            missing.append(cell)
            continue
        diffs.append(float(a[metric]) - float(b[metric]))
        if match and matched_test(a, b):
            matched += 1
    value = bound(diffs, side)
    n = len(cells)
    passed = value is not None and (value >= threshold if side == "lower" else value <= threshold)
    out = {"left": left, "right": right, "metric": metric, "n_cells": n, "n_pairs": len(diffs),
           "missing": sorted(missing), "mean": float(np.mean(diffs)) if diffs else None, f"{side}_bound": value,
           "threshold": threshold}
    if match:
        out["matched"] = matched
        out["matched_fraction_incl_missing"] = matched / n if n else None
        passed = passed and n > 0 and matched / n >= 2 / 3
    out["pass"] = bool(passed)
    return out


def load(release):
    rows = list(csv.DictReader((ROOT / release / "test_endpoints.csv").open(encoding="utf-8")))
    cells = defaultdict(dict)
    meta = {}
    for r in rows:
        if r["status"] not in ("ok", "selected", "reference"):
            continue
        for k, v in list(r.items()):
            if k.startswith("test_") and v not in ("", None):
                r[k] = float(v)
        cells[r["cell"]][r["arm"]] = r
        meta[r["cell"]] = (r["stratum"], r["model"], r["split"])
    return cells, meta


def claims(cells):
    R = "test_raw_retained_map"
    out = {}
    for arm in ("real_B25", "proxy_P25"):
        out[f"C1_{arm}"] = contrast(cells, arm, "no_repair", R, "lower", 0.01)
    out["C2_real_B25_vs_uniform_B3R"] = contrast(cells, "real_B25", "uniform_B3R", R, "lower", -0.01, match=True)
    out["C3_proxy_P25_vs_real_B25"] = contrast(cells, "proxy_P25", "real_B25", R, "lower", -0.01, match=True)
    out["C3_proxy_P25_vs_uniform_B3R"] = contrast(cells, "proxy_P25", "uniform_B3R", R, "lower", -0.01, match=True)
    for arm in ("real_B25", "proxy_P25"):
        for view in ("raw", "centered"):
            out[f"C4_{arm}_{view}"] = contrast(cells, arm, "uniform_B3R", f"test_ext_{view}_forgotten_map",
                                               "upper", 0.05)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    cells, meta = load(args.release)
    result = {"pooled": claims(cells)}
    for stratum in ("high", "medium", "low"):
        result[stratum] = claims({c: a for c, a in cells.items() if meta[c][0] == stratum})
    summary = {"by_claim": {name: {scope: result[scope][name]["pass"] for scope in result}
                            for name in result["pooled"]}}
    descriptive = {}
    for arm in ("retrain", "Original", "lu_weighted_B3R", "uniform_B3R_no_pilot"):
        for metric in ("test_raw_forgotten_map", "test_raw_retained_map"):
            vals = [a[arm][metric] for a in cells.values() if arm in a and metric in a[arm]]
            descriptive[f"{arm}_{metric}_mean"] = float(np.mean(vals)) if vals else None
    out = ROOT / args.release / "claims.json"
    out.write_text(json.dumps({"claims": result, "summary": summary, "descriptive": descriptive,
                               "doc": __doc__}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
