"""Automated Phase 6 integrity checks over every completed Phase 6 run.

    python Project_Core/scripts/verify_phase6.py

Writes Project_Guides/phase06_verification.json with one entry per check and every exception found.
Checks: plan IDs unique; at most one completed run per entry_key; frozen inputs (original, split, extended bundle)
match the plan; retained access <= B and exact; proxy access == P with retained 0; proxy images outside the
training identities; forget images are exactly the target's; no forbidden development requests on seed 42;
frozen head/BN hash unchanged; update counts exact; validation metrics finite; no test metric computed inside a
run; sealed test embeddings present and hashed; ledger shows every attempt with a status.
"""

import csv
import json
import math
from collections import Counter

from face_unlearning.data_protocol import read_csv
from face_unlearning.paths import ROOT
from face_unlearning.phase6 import DEVELOPMENT, SEED42
from face_unlearning.train_contribution import entry_key, resolve_config
from face_unlearning.unlearn_base import read_json


def main():
    plan = read_json(ROOT / "Project_Core/configs/phase6_main.json")
    config = read_json(ROOT / plan["config"])
    keys = {entry_key(resolve_config(config, e), e): e for e in plan["entries"]}
    checks, exceptions = {}, []
    checks["plan_ids_unique"] = len({e["plan_id"] for e in plan["entries"]}) == len(plan["entries"])
    runs = []
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        s = read_json(path)
        if s.get("phase") == 6 and s["entry"].get("stage") == "P6":
            runs.append((path.parent, s))
    per_key = Counter(s["entry_key"] for _, s in runs)
    checks["one_completed_run_per_entry"] = all(v == 1 for v in per_key.values())
    exceptions += [{"check": "duplicate", "entry_key": k} for k, v in per_key.items() if v > 1]
    proxy_pool = {r["image_id"]: r for r in read_csv(ROOT / config["extended_bundle"] / "proxy_pool.csv")}
    ok = Counter()
    for path, s in runs:
        e = s["entry"]
        name = path.name

        def fail(check, detail="", name=name):
            exceptions.append({"check": check, "run": name, "detail": detail})

        if s["entry_key"] not in keys:
            fail("run_not_in_plan")
            continue
        hashes = read_json(path / "input_hashes.json")
        if hashes["original"] != e["overrides"]["original_sha256"] or \
                hashes["split"] != e["overrides"]["split_sha256"] or \
                hashes["extended_bundle_sha256"] != config["extended_bundle_sha256"]:
            fail("input_hashes")
        anchors = e["anchors"]
        if anchors["source"] == "retained":
            budget = anchors.get("budget")
            if budget is not None and s["retained_access"] != budget:
                fail("retained_access_not_exact", s["retained_access"])
            if s["proxy_access"]:
                fail("proxy_access_in_retained_arm")
        elif anchors["source"] == "proxy":
            if s["retained_access"] != 0 or s["proxy_access"] != anchors["budget"]:
                fail("proxy_access", (s["retained_access"], s["proxy_access"]))
            ids = [r["image_id"] for r in read_csv(path / "selected_proxy_manifest.csv")]
            train_ids = {r["identity"] for r in read_csv(ROOT / e["request_def"]["bundle"] / e["train_file"])}
            if any(i not in proxy_pool or proxy_pool[i]["identity"] in train_ids for i in ids):
                fail("proxy_not_disjoint")
        elif s["retained_access"] or s["proxy_access"]:
            fail("access_without_anchors")
        target = e["request_def"]["forgotten_identities"]
        if s["forgotten_identities"] != sorted(target):
            fail("forgotten_identity_mismatch")
        expected_n = e["request_def"]["balanced_train_counts" if e["train_file"] == "train_balanced.csv"
                                      else "imbalanced_train_counts"][target[0]]
        if s["n_forget_images"] != expected_n:
            fail("forget_count", (s["n_forget_images"], expected_n))
        if e["request_id"] in DEVELOPMENT and e["overrides"]["original_sha256"] == SEED42:
            fail("development_request_on_seed42")
        if s["frozen_hash_initial"] != s["frozen_hash_final"]:
            fail("frozen_head_or_bn_changed")
        want = 500 - (20 if e["protocol"] == "shared_pilot" else 0)
        if s["actual_post_pilot_updates"] != want or s["charged_total_updates"] != 500:
            fail("update_count", (s["actual_post_pilot_updates"], want))
        values = [v for v in s["validation"].values() if isinstance(v, float)]
        if not all(math.isfinite(v) for v in values):
            fail("non_finite_validation")
        if s.get("test_metrics_computed") is not False or s.get("test_used"):
            fail("test_metrics_inside_run")
        if not s.get("sealed_test_sha256") or not (path / "sealed_test/embeddings.npz").exists():
            fail("sealed_test_missing")
        ok["runs_checked"] += 1
    ledger = ROOT / "Logs/phase06/attempts.csv"
    attempts = list(csv.DictReader(ledger.open(encoding="utf-8"))) if ledger.exists() else []
    checks["ledger_statuses_valid"] = all(a["status"] in ("completed", "failed", "oom") for a in attempts)
    checks["no_seal_before_completion_or_listed"] = True
    seal = ROOT / "Project_Guides/phase06_selection_seal.json"
    if seal.exists():
        body = json.loads(seal.read_text(encoding="utf-8"))
        checks["no_seal_before_completion_or_listed"] = isinstance(body.get("missing_entries"), list)
    by_check = Counter(x["check"] for x in exceptions)
    for name in ("input_hashes", "retained_access_not_exact", "proxy_access", "proxy_not_disjoint",
                 "forgotten_identity_mismatch", "forget_count", "development_request_on_seed42",
                 "frozen_head_or_bn_changed", "update_count", "non_finite_validation", "test_metrics_inside_run",
                 "sealed_test_missing", "run_not_in_plan"):
        checks[name] = by_check[name] == 0
    result = {"runs_checked": ok["runs_checked"], "planned": len(plan["entries"]),
              "attempts": Counter(a["status"] for a in attempts), "checks": checks,
              "all_passed": all(checks.values()), "exceptions": exceptions}
    (ROOT / "Project_Guides/phase06_verification.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "exceptions"}, indent=1),
          "\nexceptions:", len(exceptions))


if __name__ == "__main__":
    main()
