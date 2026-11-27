"""Result payloads for the dashboard, shaped from the exported Phase 6-7 files. No number is typed here."""

from collections import defaultdict

import numpy as np

from . import data

HYPOTHESES = [
    ("H1", "Real B25 beats no repair", "C1_real_B25", "retained mAP, lower bound at least +0.01"),
    ("H1", "Proxy P25 beats no repair", "C1_proxy_P25", "retained mAP, lower bound at least +0.01"),
    ("H2", "Real B25 is non-inferior to uniform B3R", "C2_real_B25_vs_uniform_B3R",
     "lower bound above -0.01 and at least 2/3 of cells matched"),
    ("H3", "Proxy P25 is non-inferior to real B25", "C3_proxy_P25_vs_real_B25", "same rule as H2"),
    ("H3", "Proxy P25 is non-inferior to uniform B3R", "C3_proxy_P25_vs_uniform_B3R", "same rule as H2"),
    ("H4", "Real B25 forgets no worse than B3R (raw)", "C4_real_B25_raw", "upper bound at most +0.05"),
    ("H4", "Real B25 forgets no worse than B3R (centered)", "C4_real_B25_centered", "upper bound at most +0.05"),
    ("H4", "Proxy P25 forgets no worse than B3R (raw)", "C4_proxy_P25_raw", "upper bound at most +0.05"),
    ("H4", "Proxy P25 forgets no worse than B3R (centered)", "C4_proxy_P25_centered", "upper bound at most +0.05"),
]
VIEW_ROWS = [
    ("Raw, base gallery", "test_raw_retained_map", "test_raw_forgotten_map"),
    ("Gallery-centered", "test_centered_retained_map", "test_centered_forgotten_map"),
    ("Distractor gallery, extended queries", "test_ext_raw_retained_map", "test_ext_raw_forgotten_map"),
    ("Extended, centered", "test_ext_centered_retained_map", "test_ext_centered_forgotten_map"),
    ("Cached Original gallery", "test_cached_original_gallery_retained_map",
     "test_cached_original_gallery_forgotten_map"),
]
NESTED = [
    ("Add anchors: 25 real (B25)", "real_B25", "no_repair"),
    ("Add anchors: 25 proxy (P25)", "proxy_P25", "no_repair"),
    ("Add anchors: 297 real (B3R)", "uniform_B3R", "no_repair"),
    ("Real to proxy anchors", "proxy_P25", "real_B25"),
    ("297 to 25 retained images", "real_B25", "uniform_B3R"),
    ("Uniform to LU-type weights", "lu_weighted_B3R", "uniform_B3R"),
    ("Drop the shared pilot", "uniform_B3R_no_pilot", "uniform_B3R"),
]


def _contrasts():
    return {(r["left"], r["right"], r["metric"], r["scope"]): r
            for r in data.read_csv(data.TABLES / "exploratory_contrasts.csv")}


def _ci(row):
    return {"mean": data.num(row["mean"]), "low": data.num(row["ci95_low"]), "high": data.num(row["ci95_high"]),
            "n": int(row["n"])}


def claims():
    return data.read_json(data.RELEASE / "claims.json")


def overview():
    c = _contrasts()
    cl = claims()["claims"]["pooled"]
    loss = c[("no_repair", "Original", "test_raw_retained_map", "pooled")]
    b25 = c[("real_B25", "no_repair", "test_raw_retained_map", "pooled")]
    p25 = c[("proxy_P25", "no_repair", "test_raw_retained_map", "pooled")]
    cached = c[("real_B25", "no_repair", "test_cached_original_gallery_forgotten_map", "pooled")]
    h2 = cl["C2_real_B25_vs_uniform_B3R"]
    recon = data.read_json(data.RESULTS / "phase7/stats/reconciliation.json")
    runs = data.read_csv(data.TABLES / "compute_by_run.csv")
    grid_hours = sum(data.num(r["wall_seconds"]) or 0 for r in runs if r["excluded_sleep"] == "False") / 3600
    models = sorted({cell["model"] for cell in data.cells().values()})
    return {
        "loss": _ci(loss), "b25": _ci(b25), "p25": _ci(p25), "cached": _ci(cached),
        "recovered_share": -float(b25["mean"]) / float(loss["mean"]),
        "h2": {"matched": h2["matched"], "n_cells": h2["n_cells"], "bound": h2["lower_bound"]},
        "scale": {"models": len(models), "cells": recon["cells"], "runs": recon["manifest_completed_grid"],
                  "runs_planned": recon["manifest_planned_grid"], "grid_gpu_hours": grid_hours},
        "sources": ["Results/phase7/tables/exploratory_contrasts.csv", data.rel(data.RELEASE / "claims.json"),
                    "Results/phase7/stats/reconciliation.json", "Results/phase7/tables/compute_by_run.csv"],
    }


def hypotheses():
    sens = {(r["claim"], r["scope"]): r for r in data.read_csv(data.TABLES / "claims_sensitivity.csv")}
    rows = []
    for h, test, key, rule in HYPOTHESES:
        r = sens[(key, "pooled")]
        rows.append({
            "h": h, "test": test, "rule": rule, "n": int(r["n_pairs"]), "mean": data.num(r["mean"]),
            "bound": data.num(r["frozen_bound"]), "side": r["side"],
            "matched": f"{r['matched']}/{r['n_cells']}" if r["matched"] else None,
            "supported": r["frozen_pass"] == "True",
            "strata": {s: sens[(key, s)]["frozen_pass"] == "True" for s in data.STRATA},
        })
    names = {"count_only_B3R": "count-only", "shuffled_damage_B3R": "shuffled-damage"}
    for r in data.read_csv(data.TABLES / "h_d_comparators.csv"):
        if r["left"] == "damage_count_B3R" and r["right"] in names:
            rows.append({"h": "H5", "test": f"Damage-guided beats {names[r['right']]} allocation",
                         "rule": "lower bound at least +0.005", "n": int(r["n_pairs"]), "mean": data.num(r["mean"]),
                         "bound": data.num(r["lower_bound"]), "side": "lower",
                         "matched": f"{r['matched']}/{r['n_pairs']}",
                         "supported": r["h_d_rule_gain_ge_0.005"] == "True", "strata": None})
    return {"rows": rows, "sources": ["Results/phase7/tables/claims_sensitivity.csv",
                                      "Results/phase7/tables/h_d_comparators.csv"]}


def saturation():
    rows = data.read_csv(data.FIGURE_DATA / "p7_budget_saturation_data.csv")
    out = defaultdict(lambda: defaultdict(dict))
    original = {}
    for r in rows:
        out[r["metric"]][r["stratum"]][r["arm"]] = {"mean": data.num(r["mean"]), "low": data.num(r["ci95_low"]),
                                                    "high": data.num(r["ci95_high"]), "n": int(r["n_cells"])}
        original[(r["metric"], r["stratum"])] = data.num(r["original_mean"])
    return {"panels": {m: {s: {"arms": arms, "original": original[(m, s)]} for s, arms in strata.items()}
                       for m, strata in out.items()},
            "sources": ["Results/phase7/figures/p7_budget_saturation_data.csv"]}


def paired():
    rows = data.read_csv(data.FIGURE_DATA / "p7_paired_differences_data.csv")
    out = defaultdict(list)
    for r in rows:
        out[r["claim"]].append({"cell": r["cell"], "stratum": r["stratum"], "diff": data.num(r["diff"]),
                                "matched": r["matched"] == "True"})
    margins = {"C1_real_B25": 0.01, "C1_proxy_P25": 0.01, "C2_real_B25_vs_uniform_B3R": -0.01,
               "C3_proxy_P25_vs_real_B25": -0.01, "C3_proxy_P25_vs_uniform_B3R": -0.01}
    return {"claims": [{"claim": k, "margin": margins.get(k), "points": v} for k, v in out.items()],
            "sources": ["Results/phase7/figures/p7_paired_differences_data.csv"]}


def views():
    c = _contrasts()
    rows = []
    for name, ret, fog in VIEW_ROWS:
        rows.append({"view": name, **{f"{arm}_{side}": _ci(c[(arm, "no_repair", metric, "pooled")])
                                      for arm in ("real_B25", "proxy_P25")
                                      for side, metric in (("retained", ret), ("forgotten", fog))}})
    strata = {s: {"retained": _ci(c[("real_B25", "no_repair", "test_ext_raw_retained_map", s)]),
                  "forgotten": _ci(c[("real_B25", "no_repair", "test_ext_raw_forgotten_map", s)])}
              for s in data.STRATA}
    return {"rows": rows, "strata": strata, "sources": ["Results/phase7/tables/exploratory_contrasts.csv"]}


def robustness():
    rows = data.read_csv(data.FIGURE_DATA / "p7_claim_sensitivity_data.csv")
    sens = {(r["claim"], r["scope"]): r for r in data.read_csv(data.TABLES / "claims_sensitivity.csv")}
    out = []
    for r in rows:
        s = sens[(r["claim"], r["scope"])]
        out.append({"claim": r["claim"], "scope": r["scope"], "mean": data.num(r["mean"]),
                    "frozen": data.num(r["frozen_bound"]), "hier": data.num(r["hier_bound"]),
                    "seed_min": data.num(r["seed_sweep_bound_min"]), "seed_max": data.num(r["seed_sweep_bound_max"]),
                    "seed_share": data.num(r["seed_sweep_bound_pass_share"]), "matched": r["matched"],
                    "n_cells": r["n_cells"], "pass": r["frozen_pass"] == "True",
                    "sign_flip_p": data.num(s["sign_flip_p"]), "holm": s["holm_pass"] or None,
                    "best_case": s["best_case_missing_as_matched"] or None})
    c = _contrasts()
    nested = []
    for name, left, right in NESTED:
        nested.append({"variant": name, "retained": _ci(c[(left, right, "test_raw_retained_map", "pooled")]),
                       "forgotten": _ci(c[(left, right, "test_ext_raw_forgotten_map", "pooled")])})
    names = {"count_only_B3R": "count-only", "shuffled_damage_B3R": "shuffled", "uniform_B3R": "uniform"}
    for r in data.read_csv(data.TABLES / "h_d_comparators.csv"):
        if r["left"] == "damage_count_B3R":
            nested.append({"variant": f"Damage-guided vs {names[r['right']]}", "h5": True,
                           "retained": {"mean": data.num(r["mean"]), "bound": data.num(r["lower_bound"]),
                                        "n": int(r["n_pairs"])}})
    return {"rows": out, "nested": nested,
            "sources": ["Results/phase7/figures/p7_claim_sensitivity_data.csv",
                        "Results/phase7/tables/claims_sensitivity.csv",
                        "Results/phase7/tables/exploratory_contrasts.csv", "Results/phase7/tables/h_d_comparators.csv"]}


def attacks():
    rows = [r for r in data.read_csv(data.TABLES / "attacks_by_method.csv") if r["split"] == "test"]
    out = [{"arm": r["arm"], "label": data.ARMS[r["arm"]]["label"], "n": int(r["n_cells"]),
            "prototype": data.num(r["prototype_target_top1"]), "probe": data.num(r["probe_target_acc"]),
            "relearn25": data.num(r["relearn25_forgotten_map"]), "relearn100": data.num(r["relearn100_forgotten_map"]),
            "retained100": data.num(r["relearn100_retained_map"])} for r in rows]
    groups = {(r["scope"], r["arm"], r["metric"]): r for r in data.read_csv(data.TABLES / "per_group_test.csv")}
    retrain = {arm: data.num(groups[("pooled", arm, "test_ext_raw_forgotten_map")]["mean"])
               for arm in ("Original", "retrain", "no_repair")}
    return {"rows": out, "retrain": retrain,
            "sources": ["Results/phase7/tables/attacks_by_method.csv", "Results/phase7/tables/per_group_test.csv"]}


def mechanism():
    rows = data.read_csv(data.TABLES / "shared_shift_test.csv")
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    out = []
    for arm in ("no_repair", "proxy_P25", "real_B25", "uniform_B3R"):
        rs = by_arm.get(arm, [])
        if rs:
            out.append({"arm": arm, "label": data.ARMS[arm]["label"], "n": len(rs),
                        **{k: float(np.mean([float(r[k]) for r in rs]))
                           for k in ("centroid_cosine_mean", "shared_share", "mean_displacement_norm")}})
    return {"rows": out, "sources": ["Results/phase7/tables/shared_shift_test.csv"]}


def compute():
    rows = {r["arm"]: r for r in data.read_csv(data.TABLES / "compute_by_arm.csv")}
    out = [{"arm": a, "label": data.ARMS[a]["label"], "runs": int(rows[a]["runs"]),
            "median_s": data.num(rows[a]["median_wall_seconds"]), "vram_gib": data.num(rows[a]["max_peak_reserved_gib"]),
            "retained_access": int(rows[a]["max_retained_access"]), "proxy_access": int(rows[a]["max_proxy_access"])}
           for a in ("no_repair", "real_B25", "proxy_P25", "uniform_B3R") if a in rows]
    return {"rows": out, "max_vram_gib": max(data.num(r["max_peak_reserved_gib"]) for r in rows.values()),
            "sources": ["Results/phase7/tables/compute_by_arm.csv"]}


def cell_list():
    out = []
    for name, cell in sorted(data.cells().items()):
        out.append({"cell": name, "stratum": cell["stratum"], "model": cell["model"], "split": cell["split"],
                    "label": data.cell_label(cell), "target": cell["target"],
                    "arms": {a: cell["arms"].get(a, {}).get("saved", False) for a in data.DEMO_ARMS}})
    return {"cells": out, "source": data.rel(data.RELEASE / "test_endpoints.csv")}
