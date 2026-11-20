"""Phase 7 statistical analysis over the immutable Phase 6 artifacts (read-only; nothing is retrained or re-read
from the sealed test beyond the embeddings the Phase 6 release already wrote).

    python Project_Core/scripts/analyze_phase7.py

Follows Project_Guides/phase07_analysis_plan.json and refuses to run if its hash differs from
Project_Guides/phase07_plan_lock.json. Writes Runs/phase7_analysis/<stamp>_phase7_analysis_<id>/ with
tables/*.csv, stats/*.json and provenance. Every measured value comes from a stored run artifact.
"""

import csv
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict

import numpy as np

from face_unlearning import phase7_stats as st
from face_unlearning.artifacts import Run, file_sha256
from face_unlearning.paths import ROOT

PLAN = ROOT / "Project_Guides/phase07_analysis_plan.json"
LOCK = ROOT / "Project_Guides/phase07_plan_lock.json"
RELEASE = "Runs/phase6_test_release/20261119T175658440747Z_release"
VAL = ROOT / "Runs/contribution_analysis/phase06_validation_endpoints.csv"
SEAL = ROOT / "Project_Guides/phase06_selection_seal.json"
MANIFEST = ROOT / "Project_Guides/phase06_run_manifest.json"
ATTACKS = {"validation": "Runs/phase6_attacks/20261119T184421182882Z_validation",
           "test": "Runs/phase6_attacks/20261119T184606156561Z_test"}
STRATA = ("high", "medium", "low")
R = "test_raw_retained_map"
TOL = {"forgotten_map": 0.05, "forgotten_rank1": 0.25, "forgotten_compactness": 0.10}
CONTRASTS = [("real_B25", "no_repair"), ("proxy_P25", "no_repair"), ("real_B25", "uniform_B3R"),
             ("proxy_P25", "real_B25"), ("proxy_P25", "uniform_B3R"), ("uniform_B3R", "no_repair"),
             ("lu_weighted_B3R", "uniform_B3R"), ("uniform_B3R_no_pilot", "uniform_B3R"),
             ("retrain", "Original"), ("no_repair", "Original")]
VIEWS = ["test_raw_retained_map", "test_centered_retained_map", "test_cached_original_gallery_retained_map",
         "test_ext_raw_retained_map", "test_ext_centered_retained_map", "test_ext_raw_unseen_map",
         "test_raw_forgotten_map", "test_centered_forgotten_map", "test_cached_original_gallery_forgotten_map",
         "test_ext_raw_forgotten_map", "test_ext_centered_forgotten_map", "test_raw_forgotten_rank1"]

_spec = importlib.util.spec_from_file_location("a6", ROOT / "Project_Core/scripts/analyze_phase6.py")
a6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a6)


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8") as s:
        return list(csv.DictReader(s))


def write_csv(path, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("x", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def check_inputs(run):
    lock = read_json(LOCK)
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() != lock["sha256"]:
        raise SystemExit("analysis plan hash differs from phase07_plan_lock.json")
    manifest = read_json(MANIFEST)
    rows, frozen_bad = [], []
    for f, sha in manifest["inputs"].items():
        now = file_sha256(ROOT / f) if (ROOT / f).exists() else None
        rows.append({"file": f, "manifest_sha256": sha, "current_sha256": now, "match": now == sha})
        if now != sha and not f.endswith(".md"):
            frozen_bad.append(f)
    write_csv(run.path / "tables/input_hashes.csv", rows)
    if frozen_bad:
        raise SystemExit(f"read-only Phase 6 inputs changed: {frozen_bad}")
    scripts = {f: file_sha256(ROOT / f) for f in ("Project_Core/scripts/analyze_phase7.py",
                                                   "Project_Core/scripts/analyze_phase6.py",
                                                   "Project_Core/scripts/analyze_phase5.py",
                                                   "Project_Core/src/face_unlearning/phase7_stats.py")}
    return {"plan_sha256": lock["sha256"], "manifest_sha256": file_sha256(MANIFEST), "script_sha256": scripts,
            "inputs_checked": len(rows), "inputs_matching": sum(r["match"] for r in rows),
            "mismatches": [r["file"] for r in rows if not r["match"]]}


def load_test():
    rows = read_csv(f"{RELEASE}/test_endpoints.csv")
    design = read_json("Project_Guides/phase06_design.json")
    meta = {c["cell"]: c for c in design["cells"]}
    cells = defaultdict(dict)
    for r in rows:
        r["registry_request"] = bool(meta.get(r["cell"], {}).get("registry_request"))
        if r["status"] in ("ok", "selected", "reference"):
            cells[r["cell"]][r["arm"]] = {k: (num(v) if k.startswith("test_") else v) for k, v in r.items()}
    return rows, cells, meta, design


def master_tables(run, rows, cells):
    out = []
    for r in rows:
        row = dict(r)
        orig, nr = cells[r["cell"]].get("Original"), cells[r["cell"]].get("no_repair")
        for k in VIEWS:
            v = num(r.get(k))
            row[f"{k}_minus_original"] = v - orig[k] if v is not None and orig and orig.get(k) is not None else ""
            row[f"{k}_minus_no_repair"] = v - nr[k] if v is not None and nr and nr.get(k) is not None else ""
        out.append(row)
    write_csv(run.path / "tables/master_test.csv", out)
    groups = []
    arms = sorted({r["arm"] for r in rows})
    for scope in ("pooled", *STRATA):
        for arm in arms:
            sel = [c[arm] for c in cells.values() if arm in c and (scope == "pooled" or c[arm]["stratum"] == scope)]
            n_all = sum(1 for r in rows if r["arm"] == arm and (scope == "pooled" or r["stratum"] == scope))
            for k in VIEWS:
                vals = [x[k] for x in sel if x.get(k) is not None]
                deltas = [x[k] - cells[x["cell"]]["Original"][k] for x in sel if x.get(k) is not None]
                if not vals:
                    continue
                groups.append({"scope": scope, "arm": arm, "metric": k, "n_cells_available": len(vals),
                               "n_cells_planned": n_all, "mean": np.mean(vals), "sd": np.std(vals, ddof=1)
                               if len(vals) > 1 else "", "mean_change_from_original": np.mean(deltas)})
    write_csv(run.path / "tables/per_group_test.csv", groups)


def paired(cells, left, right, metric, keep=None):
    out = []
    for cell, arms in sorted(cells.items()):
        if keep and not keep(arms):
            continue
        a, b = arms.get(left), arms.get(right)
        if a is None or b is None or a.get(metric) is None or b.get(metric) is None:
            out.append({"cell": cell, "left": left, "right": right, "metric": metric, "available": False})
            continue
        m = st.matched({k: a[f"test_raw_{k}"] for k in TOL}, {k: b[f"test_raw_{k}"] for k in TOL})
        out.append({"cell": cell, "left": left, "right": right, "metric": metric, "available": True,
                    "diff": a[metric] - b[metric], "matched": m, "stratum": a["stratum"], "model": a["model"],
                    "split": a["split"], "left_value": a[metric], "right_value": b[metric]})
    return out


FROZEN = {  # name -> (left, right, metric, side, threshold, needs_match)
    "C1_real_B25": ("real_B25", "no_repair", R, "lower", 0.01, False),
    "C1_proxy_P25": ("proxy_P25", "no_repair", R, "lower", 0.01, False),
    "C2_real_B25_vs_uniform_B3R": ("real_B25", "uniform_B3R", R, "lower", -0.01, True),
    "C3_proxy_P25_vs_real_B25": ("proxy_P25", "real_B25", R, "lower", -0.01, True),
    "C3_proxy_P25_vs_uniform_B3R": ("proxy_P25", "uniform_B3R", R, "lower", -0.01, True),
    "C4_real_B25_raw": ("real_B25", "uniform_B3R", "test_ext_raw_forgotten_map", "upper", 0.05, False),
    "C4_real_B25_centered": ("real_B25", "uniform_B3R", "test_ext_centered_forgotten_map", "upper", 0.05, False),
    "C4_proxy_P25_raw": ("proxy_P25", "uniform_B3R", "test_ext_raw_forgotten_map", "upper", 0.05, False),
    "C4_proxy_P25_centered": ("proxy_P25", "uniform_B3R", "test_ext_centered_forgotten_map", "upper", 0.05, False),
}
ENDPOINTS = {"E1": ["C1_real_B25", "C1_proxy_P25"],
             "E2": ["C2_real_B25_vs_uniform_B3R", "C4_real_B25_raw", "C4_real_B25_centered"],
             "E3": ["C3_proxy_P25_vs_real_B25", "C3_proxy_P25_vs_uniform_B3R", "C4_proxy_P25_raw",
                    "C4_proxy_P25_centered"]}


def in_scope(scope, stratum_of):
    return lambda arms: scope == "pooled" or stratum_of(arms) == scope


def stratum_of(arms):
    return next(iter(arms.values()))["stratum"]


def frozen_and_sensitivity(run, cells):
    claims_file = read_json(f"{RELEASE}/claims.json")["claims"]
    recomputed = {"pooled": a6.claims(cells)}
    for g in STRATA:
        recomputed[g] = a6.claims({c: a for c, a in cells.items() if stratum_of(a) == g})
    reproduces = json.dumps(recomputed, sort_keys=True) == json.dumps(claims_file, sort_keys=True)
    rows, paired_rows = [], []
    for name, (left, right, metric, side, thr, need) in FROZEN.items():
        for scope in ("pooled", *STRATA):
            pr = paired(cells, left, right, metric, in_scope(scope, stratum_of))
            for p in pr:
                p.update(claim=name, scope=scope)
            if scope == "pooled":
                paired_rows += pr
            avail = [p for p in pr if p["available"]]
            d = [p["diff"] for p in avail]
            n_cells = len(pr)
            n_match = sum(p["matched"] for p in avail)
            frozen = claims_file[scope][name]
            match_ok = (n_cells > 0 and n_match / n_cells >= 2 / 3) if need else True
            hb = st.hier_bound(d, [p["model"] for p in avail], side) if d else None
            sf = st.sign_flip_p(d, thr, side)
            seed_bounds = [st.boot_bound(d, side, seed=s) for s in range(1, 51)] if d else []
            seed_pass = [b is not None and (b >= thr if side == "lower" else b <= thr) for b in seed_bounds]
            row = {"claim": name, "scope": scope, "side": side, "threshold": thr, "n_cells": n_cells,
                   "n_pairs": len(d), "mean": frozen["mean"], "frozen_bound": frozen[f"{side}_bound"],
                   "frozen_pass": frozen["pass"], "matched": n_match if need else "",
                   "matched_fraction_incl_missing": n_match / n_cells if need and n_cells else "",
                   "matched_fraction_available": n_match / len(d) if need and d else "",
                   "best_case_missing_as_matched": ((n_match + n_cells - len(d)) / n_cells >= 2 / 3)
                   if need and n_cells else "",
                   "sd": float(np.std(d, ddof=1)) if len(d) > 1 else "",
                   "boot_p": st.boot_p(d, thr, side), "hier_bound": hb,
                   "hier_pass": hb is not None and (hb >= thr if side == "lower" else hb <= thr) and match_ok,
                   "sign_flip_p": sf, "sign_flip_pass": sf is not None and sf <= 0.05 and match_ok,
                   "seed_sweep_bound_pass_share": float(np.mean(seed_pass)) if seed_pass else "",
                   "seed_sweep_bound_min": min(seed_bounds) if seed_bounds else "",
                   "seed_sweep_bound_max": max(seed_bounds) if seed_bounds else "",
                   "pass_margin_minus_0.001": frozen[f"{side}_bound"] is not None and match_ok and (
                       frozen[f"{side}_bound"] >= thr - 0.001 if side == "lower"
                       else frozen[f"{side}_bound"] <= thr + 0.001),
                   "pass_margin_plus_0.001": frozen[f"{side}_bound"] is not None and match_ok and (
                       frozen[f"{side}_bound"] >= thr + 0.001 if side == "lower"
                       else frozen[f"{side}_bound"] <= thr - 0.001)}
            rows.append(row)
    # Holm over strata (sensitivity)
    for name in FROZEN:
        ps = {r["scope"]: r["boot_p"] for r in rows if r["claim"] == name and r["scope"] in STRATA}
        h = st.holm(ps)
        for r in rows:
            if r["claim"] == name and r["scope"] in STRATA:
                match_ok = r["matched"] == "" or (r["n_cells"] and r["matched"] / r["n_cells"] >= 2 / 3)
                r["holm_level"] = h[r["scope"]]["level"]
                r["holm_pass"] = h[r["scope"]]["reject"] and bool(match_ok)
                side = r["side"]
                d = [p["diff"] for p in paired(cells, *FROZEN[name][:3], in_scope(r["scope"], stratum_of))
                     if p["available"]]
                r["bound_at_holm_level"] = st.boot_bound(d, side, alpha=h[r["scope"]]["level"]) if d else ""
    write_csv(run.path / "tables/claims_sensitivity.csv", rows)
    write_csv(run.path / "tables/paired_test.csv", paired_rows)
    # endpoints and gatekeeping
    by = {(r["claim"], r["scope"]): r for r in rows}
    endpoints = {}
    for scope in ("pooled", *STRATA):
        endpoints[scope] = {e: all(by[(c, scope)]["frozen_pass"] for c in names) for e, names in ENDPOINTS.items()}
    gate = st.fixed_sequence([(e, endpoints["pooled"][e]) for e in ("E1", "E2", "E3")])
    return {"reproduces_phase6_claims_json": reproduces, "endpoints_frozen_rule": endpoints,
            "gatekeeping_pooled": gate, "rows": rows}


def exploratory_views(run, cells):
    rows = []
    for left, right in CONTRASTS:
        for metric in VIEWS:
            for scope in ("pooled", *STRATA):
                pr = [p for p in paired(cells, left, right, metric, in_scope(scope, stratum_of)) if p["available"]]
                if not pr:
                    continue
                d = np.array([p["diff"] for p in pr])
                means = st.boot_means(d, seed=70709, resamples=5000)
                rows.append({"left": left, "right": right, "metric": metric, "scope": scope, "n": len(d),
                             "mean": d.mean(), "ci95_low": np.quantile(means, 0.025),
                             "ci95_high": np.quantile(means, 0.975), "matched": sum(p["matched"] for p in pr),
                             "label": "exploratory"})
    write_csv(run.path / "tables/exploratory_contrasts.csv", rows)


def comparators(run, cells, design):
    comp = {c: cells[c] for c in design["comparator_cells"]}
    rows = []
    for left, right in [("damage_count_B3R", "count_only_B3R"), ("damage_count_B3R", "shuffled_damage_B3R"),
                        ("damage_count_B3R", "uniform_B3R"), ("count_only_B3R", "uniform_B3R"),
                        ("shuffled_damage_B3R", "uniform_B3R")]:
        pr = [p for p in paired(comp, left, right, R) if p["available"]]
        d = [p["diff"] for p in pr]
        lb = st.boot_bound(d, "lower") if d else None
        rows.append({"left": left, "right": right, "n_cells": len(comp), "n_pairs": len(d),
                     "mean": float(np.mean(d)) if d else "", "lower_bound": lb,
                     "matched": sum(p["matched"] for p in pr),
                     "h_d_rule_gain_ge_0.005": lb is not None and lb >= 0.005, "label": "exploratory, H_D negative"})
    write_csv(run.path / "tables/h_d_comparators.csv", rows)
    return rows


def achieved_forgetting(run, cells):
    rows = []
    for cell, arms in sorted(cells.items()):
        ref = arms["no_repair"]
        for arm, r in arms.items():
            if arm in ("Original", "no_repair", "retrain"):
                continue
            fails = [k for k, t in TOL.items() if r[f"test_raw_{k}"] > ref[f"test_raw_{k}"] + t]
            rows.append({"cell": cell, "arm": arm, "stratum": r["stratum"], "gamma": r["gamma"],
                         "test_feasible_vs_no_repair": not fails, "failed_tolerances": ";".join(fails),
                         **{f"{k}_minus_no_repair": r[f"test_raw_{k}"] - ref[f"test_raw_{k}"] for k in TOL}})
    write_csv(run.path / "tables/test_tolerance_check.csv", rows)
    summary = Counter((r["arm"], r["stratum"], r["test_feasible_vs_no_repair"]) for r in rows)
    return {f"{a}|{g}|{'feasible' if f else 'tolerance_failure'}": v for (a, g, f), v in sorted(summary.items())}


def validation_tier(run, cells, design):
    """Re-selection on validation (frozen rule, plus the two declared sensitivity rules), near ties, and the
    validation-tier contrasts beside the Phase 5 development values. No test value is used here."""
    seal = read_json(SEAL)
    val = read_csv(VAL)
    for r in val:
        for k in list(r):
            if k not in ("plan_id", "cell", "arm", "role", "stratum", "model", "run", "sealed_test_sha256"):
                r[k] = num(r[k])
    by = defaultdict(list)
    for r in val:
        by[(r["cell"], r["arm"])].append(r)
    rules = {"frozen": ("forgotten_map", "forgotten_rank1", "retained_map"),
             "extended_queries": ("ext_forgotten_map", "ext_forgotten_rank1", "retained_map"),
             "centered": ("centered_forgotten_map", "forgotten_rank1", "centered_retained_map")}
    chosen, near = defaultdict(dict), []
    for (cell, arm), cands in sorted(by.items()):
        if arm == "no_repair":
            continue
        ref = by[(cell, "no_repair")][0]
        for rule, (fm, r1, ret) in rules.items():
            ok = [c for c in cands if c[fm] <= ref[fm] + 0.05 and c[r1] <= ref[r1] + 0.25
                  and c["forgotten_compactness"] <= ref["forgotten_compactness"] + 0.10]
            best = max(ok, key=lambda c: (c[ret], -c["gamma"])) if ok else None
            chosen[rule][(cell, arm)] = best
            if rule == "frozen" and best and len(ok) > 1:
                gap = best[ret] - max(c[ret] for c in ok if c is not best)
                near.append({"cell": cell, "arm": arm, "selected_gamma": best["gamma"], "feasible": len(ok),
                             "gap_to_next_feasible": gap, "near_tie_0.001": gap <= 0.001})
    sealed = {(s["cell"], s["arm"]): s for s in seal["selections"] if s["arm"] != "no_repair"}
    agree = sum(1 for k, s in sealed.items() if (chosen["frozen"].get(k) or {}).get("gamma") == s["gamma"]
                or (chosen["frozen"].get(k) is None and s["status"] != "selected"))
    write_csv(run.path / "tables/validation_near_ties.csv", near)
    changes = []
    for rule in ("extended_queries", "centered"):
        for k, best in sorted(chosen["frozen"].items()):
            alt = chosen[rule].get(k)
            changes.append({"rule": rule, "cell": k[0], "arm": k[1],
                            "frozen_gamma": best["gamma"] if best else "", "alt_gamma": alt["gamma"] if alt else "",
                            "changed": (best or {}).get("gamma") != (alt or {}).get("gamma")})
    write_csv(run.path / "tables/validation_selection_sensitivity.csv", changes)
    # validation-tier contrasts, primary cells, frozen selection
    spec = read_json("Project_Guides/frozen_method_spec.json")["confirmatory_claims"]
    dev = {"C2_real_B25_vs_uniform_B3R": list(spec["C2_saturation"]["development_values"]
                                              ["by_request_at_carried_gamma"].values()),
           "C3_proxy_P25_vs_uniform_B3R": list(spec["C3_proxy"]["development_values"]["by_request_vs_uniform"].values())}
    tier = []
    for rule in rules:
        sel = chosen[rule]
        for name, (left, right) in {"C1_real_B25": ("real_B25", "no_repair"), "C1_proxy_P25": ("proxy_P25", "no_repair"),
                                    "C2_real_B25_vs_uniform_B3R": ("real_B25", "uniform_B3R"),
                                    "C3_proxy_P25_vs_real_B25": ("proxy_P25", "real_B25"),
                                    "C3_proxy_P25_vs_uniform_B3R": ("proxy_P25", "uniform_B3R")}.items():
            d = []
            for c in design["cells"]:
                a = sel.get((c["cell"], left)) if left != "no_repair" else by[(c["cell"], "no_repair")][0]
                b = sel.get((c["cell"], right)) if right != "no_repair" else by[(c["cell"], "no_repair")][0]
                if a and b:
                    d.append(a["retained_map"] - b["retained_map"])
            thr = 0.01 if name.startswith("C1") else -0.01
            row = {"selection_rule": rule, "claim": name, "tier": "primary cells, validation", "n": len(d),
                   "mean": float(np.mean(d)) if d else "", "lower_bound": st.boot_bound(d, "lower") if d else "",
                   "threshold": thr}
            tier.append(row)
            if rule == "frozen" and name in dev:
                both = d + dev[name]
                tier.append({"selection_rule": "frozen + Phase 5 carried gamma", "claim": name,
                             "tier": "primary validation + 6 development requests (validation)", "n": len(both),
                             "mean": float(np.mean(both)), "lower_bound": st.boot_bound(both, "lower"),
                             "threshold": thr})
                tier.append({"selection_rule": "Phase 5 carried gamma", "claim": name,
                             "tier": "development only (validation)", "n": len(dev[name]),
                             "mean": float(np.mean(dev[name])), "lower_bound": st.boot_bound(dev[name], "lower"),
                             "threshold": thr})
    write_csv(run.path / "tables/validation_tier_contrasts.csv", tier)
    return {"seal_agreement": f"{agree}/{len(sealed)}",
            "near_ties_0.001": sum(r["near_tie_0.001"] for r in near), "cell_arms_with_2plus_feasible": len(near),
            "selection_changes": {rule: sum(1 for c in changes if c["rule"] == rule and c["changed"])
                                  for rule in ("extended_queries", "centered")},
            "selection_cell_arms": len(chosen["frozen"])}


def registry_only(run, cells):
    rows = []
    for cell in sorted(c for c in cells if c.startswith("K1_")):
        for name, (left, right, metric, *_rest) in FROZEN.items():
            a, b = cells[cell].get(left), cells[cell].get(right)
            rows.append({"cell": cell, "claim": name, "diff": a[metric] - b[metric] if a and b else "",
                         "available": bool(a and b), "label": "descriptive, 3 registry cells"})
    write_csv(run.path / "tables/registry_only.csv", rows)


def mechanisms(run, cells, seal):
    val = read_csv(VAL)
    sel_runs = {(s["cell"], s["arm"]): s["run"] for s in seal["selections"] if s.get("run")}
    # zero loss by n, all 924 grid runs
    zl = []
    for r in val:
        s = read_json(f"{r['run']}/summary.json")
        zl.append({"cell": r["cell"], "arm": r["arm"], "gamma": r["gamma"], "stratum": r["stratum"],
                   "model": r["model"], "n_forget_images": s["n_forget_images"],
                   "zero_loss_steps": s["zero_loss_logged_steps"], "post_pilot_updates": s["actual_post_pilot_updates"],
                   "zero_loss_fraction": s["zero_loss_logged_steps"] / s["actual_post_pilot_updates"],
                   "bound_attainable": s["margin_used"] <= 1 / (s["n_forget_images"] - 1),
                   "selected": sel_runs.get((r["cell"], r["arm"])) == r["run"], "run": r["run"]})
    write_csv(run.path / "tables/zero_loss_by_n.csv", zl)
    # trajectories for selected endpoints (validation)
    traj = []
    for (cell, arm), path in sorted(sel_runs.items()):
        for t in read_csv(f"{path}/tables/trajectory.csv"):
            traj.append({"cell": cell, "arm": arm, "stratum": cells[cell]["Original"]["stratum"],
                         "step": int(t["step"]), **{k: num(t[k]) for k in (
                             "forgotten_map", "forgotten_rank1", "retained_map", "centered_forgotten_map",
                             "centered_retained_map", "cached_forgotten_map", "cached_retained_map")}, "run": path})
    write_csv(run.path / "tables/trajectories_selected_validation.csv", traj)
    # covered vs uncovered (validation per-identity tables at step 500)
    cov = []
    for (cell, arm), path in sorted(sel_runs.items()):
        if arm not in ("real_B25", "proxy_P25", "uniform_B3R"):
            continue
        target = set(read_json(f"{path}/summary.json")["forgotten_identities"])
        covered = set(read_json(f"{path}/selection.json").get("selected", {})) if arm == "real_B25" else set()
        mine = {r["identity"]: num(r["map"]) for r in read_csv(f"{path}/validation_000500/per_identity.csv")}
        base = {r["identity"]: num(r["map"]) for r in
                read_csv(f"{sel_runs[(cell, 'no_repair')]}/validation_000500/per_identity.csv")}
        groups = {r["identity"]: r["group"] for r in read_csv(f"{path}/validation_000500/per_identity.csv")}
        for kind, ids in (("covered", covered), ("uncovered", set(mine) - covered - target)):
            if arm == "uniform_B3R" and kind == "uncovered":
                ids = set(mine) - target
                kind = "all_retained_covered"
            if not ids:
                continue
            ch = [mine[i] - base[i] for i in ids]
            cov.append({"cell": cell, "arm": arm, "stratum": cells[cell]["Original"]["stratum"], "kind": kind,
                        "identities": len(ids), "mean_change_from_no_repair": float(np.mean(ch)),
                        **{f"mean_change_{g}": float(np.mean([mine[i] - base[i] for i in ids if groups[i] == g]))
                           for g in STRATA if any(groups[i] == g for i in ids)}})
    write_csv(run.path / "tables/covered_uncovered_validation.csv", cov)
    pairs = defaultdict(dict)
    for c in cov:
        if c["arm"] == "real_B25":
            pairs[c["cell"]][c["kind"]] = c["mean_change_from_no_repair"]
    d = [p["covered"] - p["uncovered"] for p in pairs.values() if len(p) == 2]
    cov_stats = {"n_cells": len(d), "covered_minus_uncovered_mean": float(np.mean(d)),
                 "ci95": [float(np.quantile(st.boot_means(d, 70710, 5000), q)) for q in (0.025, 0.975)],
                 "uncovered_mean": float(np.mean([p["uncovered"] for p in pairs.values() if "uncovered" in p])),
                 "covered_mean": float(np.mean([p["covered"] for p in pairs.values() if "covered" in p]))}
    # shared shift on released test embeddings
    shift = []
    for cell, arms in sorted(cells.items()):
        o = np.load(ROOT / RELEASE / cell / "Original/test_base/embeddings.npz")
        target = set(read_json(f"{sel_runs[(cell, 'no_repair')]}/summary.json")["forgotten_identities"])
        keep = np.array([i not in target for i in o["identities"]])
        for arm in ("no_repair", "real_B25", "proxy_P25", "uniform_B3R"):
            p = ROOT / RELEASE / cell / arm / "test_base/embeddings.npz"
            if arm not in arms or not p.exists():
                continue
            z = np.load(p)
            if not np.array_equal(z["image_ids"], o["image_ids"]):
                raise SystemExit(f"image order differs in {p}")
            m = st.shared_shift(o["embeddings"][keep], z["embeddings"][keep], o["identities"][keep])
            shift.append({"cell": cell, "arm": arm, "stratum": arms["Original"]["stratum"], **m,
                          "label": "exploratory, released test embeddings"})
    write_csv(run.path / "tables/shared_shift_test.csv", shift)
    # count groups across splits (test)
    cg = []
    for cell, arms in sorted(cells.items()):
        o = arms["Original"]
        for arm in ("no_repair", "real_B25", "proxy_P25", "uniform_B3R", "retrain"):
            if arm not in arms:
                continue
            for g in STRATA:
                for view in ("raw", "centered", "cached_original_gallery"):
                    k = f"test_{view}_retained_{g}_map"
                    cg.append({"cell": cell, "arm": arm, "split": o["split"], "target_stratum": o["stratum"],
                               "count_group": g, "view": view, "original": o[k], "value": arms[arm][k],
                               "change_from_original": arms[arm][k] - o[k]})
    write_csv(run.path / "tables/count_groups_test.csv", cg)
    # B3R allocations by count group (validation-time selection, no outcome involved)
    alloc = []
    for (cell, arm), path in sorted(sel_runs.items()):
        if not arm.endswith("B3R") and arm != "uniform_B3R_no_pilot":
            continue
        rows = read_csv(f"{path}/tables/allocations.csv")
        for g in STRATA:
            sel = [num(r["selected_images"]) for r in rows if r["group"] == g]
            if sel:
                alloc.append({"cell": cell, "arm": arm, "count_group": g, "identities": len(sel),
                              "mean_images_per_identity": float(np.mean(sel)), "total": float(np.sum(sel))})
    write_csv(run.path / "tables/allocations_by_group.csv", alloc)
    return {"covered_uncovered_real_B25": cov_stats,
            "zero_loss": {str(n): {"runs": sum(1 for z in zl if z["n_forget_images"] == n),
                                   "mean_fraction": float(np.mean([z["zero_loss_fraction"] for z in zl
                                                                   if z["n_forget_images"] == n])),
                                   "runs_with_any_zero_loss": sum(1 for z in zl if z["n_forget_images"] == n
                                                                  and z["zero_loss_steps"] > 0)}
                          for n in sorted({z["n_forget_images"] for z in zl})},
            "shared_shift_means": {arm: {k: float(np.mean([s[k] for s in shift if s["arm"] == arm]))
                                         for k in ("centroid_cosine_mean", "shared_share", "mean_displacement_norm")}
                                   for arm in ("no_repair", "real_B25", "proxy_P25", "uniform_B3R")}}


def attacks_and_compute(run, manifest):
    rows = []
    for split, path in ATTACKS.items():
        for r in read_csv(f"{path}/attacks.csv"):
            if r["status"] != "ok":
                rows.append({"split": split, "cell": r["cell"], "arm": r["arm"], "status": r["status"]})
                continue
            rows.append({"split": split, **{k: (num(v) if k not in ("cell", "arm", "status", "stratum", "model")
                                                else v) for k, v in r.items()}})
    write_csv(run.path / "tables/attacks_all.csv", rows)
    metrics = ["prototype_target_top1", "prototype_retained_top1", "probe_target_acc", "probe_retained_acc",
               "relearn25_forgotten_map", "relearn100_forgotten_map", "relearn25_retained_map", "relearn100_retained_map"]
    summ = []
    for split in ATTACKS:
        for arm in ("Original", "no_repair", "real_B25", "proxy_P25"):
            ok = [r for r in rows if r["split"] == split and r["arm"] == arm and r.get("status") == "ok"]
            summ.append({"split": split, "arm": arm, "n_cells": len(ok),
                         **{m: float(np.mean([r[m] for r in ok])) for m in metrics}})
    write_csv(run.path / "tables/attacks_by_method.csv", summ)
    sleep = set(manifest["accounting"]["grid_excluded_sleep_plan_ids"])
    comp = []
    for g in manifest["grid_runs"]:
        comp.append({"plan_id": g["plan_id"], "cell": g["cell"], "arm": g["arm"], "gamma": g["gamma"],
                     "wall_seconds": g["wall_seconds"], "peak_reserved_gib": g["peak_reserved_bytes"] / 1024 ** 3,
                     "retained_access": g["retained_access"], "proxy_access": g["proxy_access"],
                     "excluded_sleep": g["plan_id"] in sleep})
    write_csv(run.path / "tables/compute_by_run.csv", comp)
    by_arm = []
    for arm in sorted({c["arm"] for c in comp}):
        x = [c for c in comp if c["arm"] == arm and not c["excluded_sleep"] and c["wall_seconds"] is not None]
        no_wall = sum(1 for c in comp if c["arm"] == arm and c["wall_seconds"] is None)
        by_arm.append({"arm": arm, "runs": len(x), "runs_without_ledger_wall_time": no_wall, "median_wall_seconds": float(np.median([c["wall_seconds"] for c in x])),
                       "mean_wall_seconds": float(np.mean([c["wall_seconds"] for c in x])),
                       "max_peak_reserved_gib": max(c["peak_reserved_gib"] for c in comp if c["arm"] == arm),
                       "max_retained_access": max(c["retained_access"] for c in comp if c["arm"] == arm),
                       "max_proxy_access": max(c["proxy_access"] for c in comp if c["arm"] == arm)})
    write_csv(run.path / "tables/compute_by_arm.csv", by_arm)
    return summ, by_arm


def reference_panel(run):
    rows = read_csv("Project_Guides/published_reference/zakharov_main_tables.csv")
    for r in rows:
        r["comparability"] = ("published reference only; not locally measured. Different backbone, forget-set size "
                              "and retain benchmark from this study (K=1 targets, 100-identity CelebA FaceNet with "
                              "CosFace head); not comparable to local numbers")
    write_csv(run.path / "tables/reference_panel_published.csv", rows)
    return len(rows)


def claims_to_evidence(run, fs, comp_rows, val_info, mech):
    rows = []
    by = {(r["claim"], r["scope"]): r for r in fs["rows"]}
    for name in FROZEN:
        for scope in ("pooled", *STRATA):
            r = by[(name, scope)]
            rows.append({"claim": name, "scope": scope, "tier": "primary, sealed test", "verdict":
                         "pass" if r["frozen_pass"] else "fail", "mean": r["mean"], "bound": r["frozen_bound"],
                         "threshold": r["threshold"], "n_pairs": r["n_pairs"], "n_cells": r["n_cells"],
                         "matched": r["matched"], "hierarchical_pass": r["hier_pass"],
                         "sign_flip_pass": r["sign_flip_pass"], "holm_pass": r.get("holm_pass", ""),
                         "source": f"{RELEASE}/claims.json; tables/claims_sensitivity.csv"})
    for g in fs["gatekeeping_pooled"]:
        rows.append({"claim": g["endpoint"], "scope": "pooled", "tier": "primary endpoint (Phase 7 grouping)",
                     "verdict": "confirmed" if g["confirmed"] else ("fail" if g["tested_confirmatory"]
                                                                    else "not confirmatory (gate closed)"),
                     "source": "stats/primary.json"})
    for c in comp_rows:
        rows.append({"claim": f"H_D {c['left']} vs {c['right']}", "scope": "comparator cells",
                     "tier": "exploratory, sealed test", "verdict": "pass" if c["h_d_rule_gain_ge_0.005"] else "fail",
                     "mean": c["mean"], "bound": c["lower_bound"], "threshold": 0.005, "n_pairs": c["n_pairs"],
                     "source": "tables/h_d_comparators.csv"})
    rows.append({"claim": "retraining is not a forgetting reference", "scope": "pooled", "tier": "control, test",
                 "verdict": "descriptive", "source": "tables/exploratory_contrasts.csv (retrain vs Original)"})
    rows.append({"claim": "shared repair mechanism (uncovered identities recover)", "scope": "pooled",
                 "tier": "exploratory, validation", "verdict": "descriptive",
                 "mean": mech["covered_uncovered_real_B25"]["covered_minus_uncovered_mean"],
                 "source": "tables/covered_uncovered_validation.csv"})
    rows.append({"claim": "suppression vs attacks", "scope": "attack subset (9 cells)", "tier": "exploratory",
                 "verdict": "descriptive", "source": "tables/attacks_by_method.csv"})
    write_csv(run.path / "tables/claims_to_evidence.csv", rows)
    return rows


def main():
    with Run("phase7_analysis", {"classification": "phase7_analysis", "plan": str(PLAN), "release": RELEASE},
             "phase7_analysis") as run:
        (run.path / "tables").mkdir(exist_ok=True)
        (run.path / "stats").mkdir(exist_ok=True)
        inputs = check_inputs(run)
        rows, cells, meta, design = load_test()
        manifest = read_json(MANIFEST)
        seal = read_json(SEAL)
        recon = {"release_rows": len(rows), "cells": len(cells), "planned_cells": design["n_cells"],
                 "arms_ok": dict(Counter(r["arm"] for r in rows if r["status"] in ("ok", "selected", "reference"))),
                 "arms_missing": dict(Counter(r["arm"] for r in rows if r["status"] == "no feasible candidate")),
                 "seal_selected": sum(1 for s in seal["selections"] if s["status"] == "selected"),
                 "seal_no_feasible": sum(1 for s in seal["selections"] if s["status"] == "no feasible candidate"),
                 "manifest_completed_grid": manifest["counts"]["completed_grid"],
                 "manifest_planned_grid": manifest["counts"]["planned_grid"],
                 "validation_rows": len(read_csv(VAL))}
        recon["checks"] = {
            "cells_equal_design": recon["cells"] == recon["planned_cells"] == 51,
            "release_rows_equal_3x51_plus_seal": recon["release_rows"] == 3 * 51 + recon["seal_selected"]
            + recon["seal_no_feasible"],
            "grid_complete": recon["manifest_completed_grid"] == recon["manifest_planned_grid"] == recon["validation_rows"]}
        if not all(recon["checks"].values()):
            raise SystemExit(f"reconciliation failed: {recon}")
        master_tables(run, rows, cells)
        fs = frozen_and_sensitivity(run, cells)
        if not fs["reproduces_phase6_claims_json"]:
            raise SystemExit("frozen claims do not reproduce from test_endpoints.csv")
        exploratory_views(run, cells)
        comp_rows = comparators(run, cells, design)
        tol = achieved_forgetting(run, cells)
        val_info = validation_tier(run, cells, design)
        registry_only(run, cells)
        mech = mechanisms(run, cells, seal)
        attacks, compute = attacks_and_compute(run, manifest)
        n_ref = reference_panel(run)
        claims_to_evidence(run, fs, comp_rows, val_info, mech)
        primary = {k: v for k, v in fs.items() if k != "rows"}
        for name, body in (("inputs", inputs), ("reconciliation", recon), ("primary", primary),
                           ("test_tolerance_check", tol), ("validation_tier", val_info), ("mechanisms", mech),
                           ("reference_panel", {"rows": n_ref})):
            (run.path / f"stats/{name}.json").write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
        print(json.dumps({"reconciliation": recon["checks"], "primary": primary, "validation": val_info,
                          "tolerance": tol}, indent=1, default=str))
        print("ANALYSIS", run.path)


if __name__ == "__main__":
    main()
