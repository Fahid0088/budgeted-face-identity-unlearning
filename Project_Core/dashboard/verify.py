"""Live reproducibility checks: input hashes, frozen claims and saved metrics, recomputed on demand."""

import importlib.util
import math
import time

from . import data, retrieval


def _analyze_phase6():
    spec = importlib.util.spec_from_file_location("analyze_phase6", data.ROOT / "Project_Core/scripts/analyze_phase6.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def input_hashes():
    rows = []
    for r in data.read_csv(data.TABLES / "input_hashes.csv"):
        path = data.ROOT / r["file"]
        current = data.sha256(path) if path.exists() else None
        rows.append({"file": r["file"], "match": current == r["manifest_sha256"], "present": current is not None})
    return {"checked": len(rows), "matching": sum(r["match"] for r in rows), "rows": rows}


def claims():
    """Re-run the frozen Phase 6 claim code (bootstrap seed 60606, 10,000 resamples) on the released endpoints."""
    a6 = _analyze_phase6()
    cells, meta = a6.load(data.rel(data.RELEASE))
    live = {"pooled": a6.claims(cells)}
    for stratum in data.STRATA:
        live[stratum] = a6.claims({c: a for c, a in cells.items() if meta[c][0] == stratum})
    saved = data.read_json(data.RELEASE / "claims.json")["claims"]
    rows, worst = [], 0.0
    for scope, items in live.items():
        for name, value in items.items():
            old = saved[scope][name]
            key = "lower_bound" if "lower_bound" in value else "upper_bound"
            pairs = [(value["mean"], old["mean"]), (value[key], old[key])]
            diff = max((abs(a - b) for a, b in pairs if a is not None and b is not None), default=0.0)
            same = value["pass"] == old["pass"] and all((a is None) == (b is None) for a, b in pairs)
            worst = max(worst, diff)
            rows.append({"scope": scope, "claim": name, "bound": value[key], "saved_bound": old[key],
                         "pass": value["pass"], "match": same and diff == 0.0})
    h1 = live["pooled"]["C1_real_B25"]
    return {"checked": len(rows), "matching": sum(r["match"] for r in rows), "max_abs_diff": worst,
            "h1": {"mean": h1["mean"], "bound": h1["lower_bound"],
                   "saved_bound": saved["pooled"]["C1_real_B25"]["lower_bound"]},
            "rows": rows}


def run_count():
    rows = data.read_csv(data.TABLES / "compute_by_run.csv")
    recon = data.read_json(data.RESULTS / "phase7/stats/reconciliation.json")
    return {"records": len(rows), "planned": recon["manifest_planned_grid"]}


def run_all(cell=None):
    started = time.perf_counter()
    steps = {}
    for name, fn in (("hashes", input_hashes), ("claims", claims), ("runs", run_count)):
        t = time.perf_counter()
        steps[name] = fn()
        steps[name]["seconds"] = time.perf_counter() - t
    t = time.perf_counter()
    cell = cell or sorted(data.cells())[0]
    steps["metrics"] = retrieval.cell_check(cell)
    steps["metrics"]["seconds"] = time.perf_counter() - t
    ok = (steps["hashes"]["matching"] == steps["hashes"]["checked"]
          and steps["claims"]["matching"] == steps["claims"]["checked"]
          and steps["runs"]["records"] == steps["runs"]["planned"]
          and math.isfinite(steps["metrics"]["max_diff"]) and steps["metrics"]["max_diff"] < 1e-6)
    return {"ok": ok, "seconds": time.perf_counter() - started, "steps": steps}
