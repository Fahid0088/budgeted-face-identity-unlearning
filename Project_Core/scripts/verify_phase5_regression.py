"""Check the Phase5 runner against Phase4 endpoints, per query, at the fixed validation step."""

import csv
import json

from face_unlearning.artifacts import write_json
from face_unlearning.paths import ROOT


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def latest(arm):
    found = None
    for path in sorted((ROOT / "Runs/contribution_pilot").glob(f"*_{arm}_*/summary.json")):
        found = path.parent
    if found is None:
        raise FileNotFoundError(arm)
    return found


def phase4(request, method, gamma):
    endpoints = rows(
        ROOT / "Runs/budget_analysis/20261023T150939381041Z_phase04_final_f2873e/tables"
        / "all_validation_endpoints.csv"
    )
    for row in endpoints:
        if (
            row["request_id"] == request
            and row["method"] == method
            and float(row["gamma"]) == gamma
            and row["protocol"] == "shared_pilot"
            and row["budget_multiple"] == "3"
        ):
            return ROOT / row["run"]
    raise LookupError((request, method, gamma))


def compare(new, old, label):
    a = {r["query_id"]: float(r["ap"]) for r in rows(new / "validation_000500/per_query.csv")}
    b = {r["query_id"]: float(r["ap"]) for r in rows(old / "validation_000500/per_query.csv")}
    if set(a) != set(b):
        raise ValueError("Query sets differ")
    differences = [abs(a[k] - b[k]) for k in a]
    new_v = json.loads((new / "validation_000500/subset_metrics.json").read_text())
    old_v = json.loads((old / "validation_000500/subset_metrics.json").read_text())
    return {
        "label": label,
        "new_run": str(new.relative_to(ROOT)),
        "phase4_run": str(old.relative_to(ROOT)),
        "max_query_ap_difference": max(differences),
        "queries_differing_over_1e-3": sum(d > 1e-3 for d in differences),
        "forgotten_map_new": new_v["forgotten"]["map"],
        "forgotten_map_phase4": old_v["forgotten"]["map"],
        "retained_map_new": new_v["retained"]["map"],
        "retained_map_phase4": old_v["retained"]["map"],
    }


def main():
    results = [
        compare(
            latest("regression_uniform_b3"),
            phase4("K1_medium_00", "uniform", 0.1),
            "uniform B3R gamma 0.1, same protocol: must reproduce",
        ),
        compare(
            latest("regression_base_no_pilot"),
            phase4("K1_low_00", "no_repair", 0.0),
            "base margin no pilot against shared pilot: same updates, should reproduce",
        ),
    ]
    output = ROOT / "Project_Guides/phase05_regression.json"
    write_json(output, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
