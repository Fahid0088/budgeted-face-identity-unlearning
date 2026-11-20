"""Per-metric breakdown of the float16 storage effect on validation metrics (diagnostic, validation only).

    python Project_Core/scripts/phase6_fp16_breakdown.py

Same rebuild as release_phase6_test.selfcheck, but records |fp16 - stored| for each view and scope (forgotten,
retained) separately, with max, 99th percentile and mean over all completed Phase 6 grid runs. Scratch copies go
to PHASE6_SELFCHECK_TMP (outside the project); the result goes to Runs/phase6_selfcheck/fp16_breakdown.json.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from face_unlearning.data_protocol import read_csv
from face_unlearning.paths import ROOT
from face_unlearning.robust_eval import robust_views
from face_unlearning.unlearn_base import read_json

import importlib.util

spec = importlib.util.spec_from_file_location("rel", ROOT / "Project_Core/scripts/release_phase6_test.py")
rel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rel)

VIEWS, SCOPES = ("raw", "centered", "cached_original_gallery"), ("forgotten", "retained")


def main():
    out = ROOT / "Runs/phase6_selfcheck/fp16_breakdown.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    tmp_root = Path(os.environ["PHASE6_SELFCHECK_TMP"]) / "breakdown"
    diffs = defaultdict(list)
    worst = {}
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        s = read_json(path)
        if s.get("phase") != 6 or s.get("entry", {}).get("stage") == "P6A" or not s.get("training_complete"):
            continue
        run = path.parent
        stored = read_json(run / "validation_000500/robust_metrics.json")
        groups = {r["identity"]: r["group"] for r in read_csv(ROOT / s["entry"]["request_def"]["bundle"] /
                                                            "groups.csv")}
        pilot = read_json(run / "resolved_config.json")["pilot_run"]
        baseline = (ROOT / pilot / "validation_000000") if pilot else (run / "validation_000000")
        with np.load(run / "validation_000500/embeddings.npz") as v:
            z, ids, im = v["embeddings"], v["identities"], v["image_ids"]
        d = tmp_root / run.name
        if not d.exists():
            rel.write_npz(d, z.astype(np.float16).astype(np.float32), ids, im)
        again = robust_views(d, baseline, set(s["forgotten_identities"]), groups, write=False)
        for view in VIEWS:
            for scope in SCOPES:
                key = f"{view}_{scope}_map"
                diff = abs(again[view][scope]["map"] - stored[view][scope]["map"])
                diffs[key].append(diff)
                if diff > worst.get(key, (0, ""))[0]:
                    worst[key] = (diff, run.name)
    result = {"runs": len(diffs["raw_retained_map"]),
              "metrics": {k: {"max": float(np.max(v)), "p99": float(np.quantile(v, 0.99)),
                              "mean": float(np.mean(v)), "n_over_0.001": int(np.sum(np.asarray(v) > 0.001)),
                              "worst_run": worst.get(k, (0, ""))[1]} for k, v in diffs.items()}}
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
