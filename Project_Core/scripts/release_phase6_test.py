"""Phase 6 test release: compute test metrics once, for sealed selections only.

    python Project_Core/scripts/release_phase6_test.py --selfcheck   # validation only, no test read
    python Project_Core/scripts/release_phase6_test.py --release     # needs the seal; refuses a second release

Per primary cell: Original (embedded here from its checkpoint), no repair, each arm's sealed selection, and the
retraining control. Metrics use the same functions as validation (metrics.retrieval through
robust_eval.robust_views and robust_eval.extended_metrics), on the base test split and on the sealed extended
test gallery. Embeddings are stored as float16; the self-check bounds what that does to the metrics.
"""

import argparse
import csv
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from face_unlearning import phase6
from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.data_protocol import read_csv
from face_unlearning.paths import ROOT
from face_unlearning.robust_eval import extended_metrics, extra_queries, robust_views
from face_unlearning.training_data import identity_mapping
from face_unlearning.unlearn_base import read_json, setup_model

SEAL = ROOT / "Project_Guides/phase06_selection_seal.json"
RELEASES = ROOT / "Runs/phase6_test_release"


def write_npz(directory, z, identities, ids):
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "embeddings.npz", embeddings=np.asarray(z, dtype=np.float32),
                        identities=np.asarray(identities), image_ids=np.asarray(ids))
    return directory


def views_row(views, prefix):
    out = {}
    for view in ("raw", "centered", "cached_original_gallery"):
        for scope in ("forgotten", "retained"):
            for m in ("map", "rank1"):
                out[f"{prefix}{view}_{scope}_{m}"] = views[view].get(scope, {}).get(m)
        for g in ("high", "medium", "low"):
            out[f"{prefix}{view}_retained_{g}_map"] = views[view].get(f"retained_{g}", {}).get("map")
    out[f"{prefix}raw_forgotten_compactness"] = views["raw"]["compactness"].get("forgotten")
    return out


def selfcheck():
    """Rebuild validation metrics of completed grid runs from embeddings, in float32 and in float16."""
    worst32 = worst16 = 0.0
    n = 0
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        s = read_json(path)
        if s.get("phase") != 6 or s.get("entry", {}).get("stage") == "P6A" or not s.get("training_complete"):
            continue
        run = path.parent
        stored = read_json(run / "validation_000500/robust_metrics.json")
        groups = {r["identity"]: r["group"] for r in read_csv(ROOT / s["entry"]["request_def"]["bundle"] /
                                                            "groups.csv")}
        pilot = read_json(run / "resolved_config.json")["pilot_run"]  # same rule as train_contribution
        baseline = (ROOT / pilot / "validation_000000") if pilot else (run / "validation_000000")
        forgotten = set(s["forgotten_identities"])
        with np.load(run / "validation_000500/embeddings.npz") as v:
            z, ids, im = v["embeddings"], v["identities"], v["image_ids"]
        tmp = Path(os.environ.get("PHASE6_SELFCHECK_TMP", ROOT / "Runs/phase6_selfcheck")) / run.name  # scratch copies
        for tag, arr in (("fp32", z), ("fp16", z.astype(np.float16).astype(np.float32))):
            d = tmp / tag
            if not d.exists():
                write_npz(d, arr, ids, im)
            again = robust_views(d, baseline, forgotten, groups, write=False)
            diff = max(abs(again[v][s_]["map"] - stored[v][s_]["map"]) for v in ("raw", "centered",
                       "cached_original_gallery") for s_ in ("forgotten", "retained"))
            if tag == "fp32":
                worst32 = max(worst32, diff)
            else:
                worst16 = max(worst16, diff)
        n += 1
    result = {"runs": n, "max_abs_map_diff_fp32_vs_stored": worst32, "max_abs_map_diff_fp16_vs_stored": worst16}
    name = os.environ.get("PHASE6_SELFCHECK_NAME", "selfcheck.json")
    target = ROOT / "Runs/phase6_selfcheck" / name
    if target.exists():
        raise SystemExit(f"{target} exists; set PHASE6_SELFCHECK_NAME to a new name")
    write_json(target, result)
    print(result)


def check_seal():
    if not SEAL.exists():
        raise SystemExit("No seal: test is not released")
    body = json.loads(SEAL.read_text(encoding="utf-8"))
    check = {k: v for k, v in body.items() if k != "seal_sha256"}
    if hashlib.sha256(json.dumps(check, sort_keys=True).encode()).hexdigest() != body["seal_sha256"]:
        raise SystemExit("Seal hash mismatch")
    return body


def evaluate_sealed(folder, sealed_dir, request, groups, original_dir, n_train):
    """Metrics for one model from its sealed embeddings."""
    ids = read_json(sealed_dir / "ids.json")
    with np.load(sealed_dir / "embeddings.npz") as v:
        z = {k: v[k].astype(np.float32) for k in v.files}
    bundle = ROOT / request["bundle"]
    base_rows = read_csv(bundle / "test.csv")
    if ids["base_test"] != [r["image_id"] for r in base_rows]:
        raise ValueError("Sealed base test order differs")
    forgotten = set(request["forgotten_identities"])
    target = request["forgotten_identities"][0]
    d = write_npz(folder / "test_base", z["base_test"], [r["identity"] for r in base_rows], ids["base_test"])
    views = robust_views(d, original_dir or d, forgotten, groups)
    sealed = ROOT / phase6.SEALED_BUNDLE
    dist, unseen = read_csv(sealed / "test_distractors.csv"), read_csv(sealed / "test_unseen.csv")
    extra_all = [r for r in read_csv(sealed / "test_extra.csv") if r["identity"] == target]
    extra = extra_queries(extra_all, target, n_train)
    keep = [i for i, r in enumerate(extra_all) if r in extra]
    ext = extended_metrics(torch.as_tensor(z["base_test"]), base_rows, torch.as_tensor(z["test_distractors"]),
                           dist, torch.as_tensor(z["test_unseen"]), unseen,
                           torch.as_tensor(z["test_extra"][keep]) if keep else None, extra, forgotten, groups,
                           folder / "test_extended")
    row = views_row(views, "test_")
    row.update({"test_ext_raw_forgotten_map": ext["raw"].get("forgotten", {}).get("map"),
                "test_ext_raw_forgotten_rank1": ext["raw"].get("forgotten", {}).get("rank1"),
                "test_ext_centered_forgotten_map": ext["centered"].get("forgotten", {}).get("map"),
                "test_ext_raw_retained_map": ext["raw"]["retained"]["map"],
                "test_ext_centered_retained_map": ext["centered"]["retained"]["map"],
                "test_ext_raw_unseen_map": ext["raw"]["unseen_utility"]["map"],
                "test_ext_forgotten_queries": ext["forgotten_queries"]})
    return row, d


def release():
    body = check_seal()
    if RELEASES.exists() and any(RELEASES.glob("*/release_manifest.json")):
        raise SystemExit("A complete test release already exists; test is evaluated once")
    design = read_json(ROOT / "Project_Guides/phase06_design.json")
    plan = read_json(ROOT / "Project_Core/configs/phase6_main.json")
    entry_by_cell = {e["cell"]: e for e in plan["entries"]}
    retrains = {}
    for p in (ROOT / "Runs/phase6_retrain").glob("*/retrain_summary.json"):
        s = read_json(p)
        if s.get("complete"):
            retrains[s["cell"]] = (p.parent, s)
    out = RELEASES / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "_release")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for cell in [c for c in design["cells"] if c["role"] == "primary"]:
        e = entry_by_cell[cell["cell"]]
        request = e["request_def"]
        bundle = ROOT / request["bundle"]
        groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
        n_train = e["request_def"]["balanced_train_counts" if e["train_file"] == "train_balanced.csv"
                                   else "imbalanced_train_counts"][request["forgotten_identities"][0]]
        ck = torch.load(ROOT / e["overrides"]["original_checkpoint"], map_location="cpu", weights_only=False)
        model = setup_model(ck, "cuda", "HardDisp")
        shared = {"image_root": ROOT / "Data/raw/img_align_celeba", "identity_to_label": identity_mapping(bundle),
                  "preprocessing": ck["config"]["preprocessing"], "training": False}
        odir = out / cell["cell"] / "Original"
        odir.mkdir(parents=True)
        phase6.write_sealed_test(model, {"amp": True, "image_root": "Data/raw/img_align_celeba",
                                         "bundle_sha256": request["bundle"].rsplit("_", 1)[1]},
                                 bundle, shared, request["forgotten_identities"][0], odir)
        del model
        orow, original_dir = evaluate_sealed(odir, odir / "sealed_test", request, groups, None, n_train)
        base = {"cell": cell["cell"], "stratum": cell["stratum"], "model": cell["model"], "split": cell["split"]}
        rows.append({**base, "arm": "Original", "gamma": "", "status": "ok", **orow})
        sources = [(s["arm"], s.get("gamma"), s.get("run"), s.get("sealed_test_sha256"), s["status"])
                   for s in body["selections"] if s["cell"] == cell["cell"]]
        if cell["cell"] in retrains:
            rp, rs = retrains[cell["cell"]]
            sources.append(("retrain", "", str(rp.relative_to(ROOT)), rs["sealed_test_sha256"], "ok"))
        else:
            sources.append(("retrain", "", None, None, "missing retrain"))
        for arm, gamma, run, digest, status in sources:
            if run is None:
                rows.append({**base, "arm": arm, "gamma": gamma, "status": status})
                continue
            sealed_dir = ROOT / run / "sealed_test"
            if file_sha256(sealed_dir / "embeddings.npz") != digest:
                raise ValueError(f"Sealed embeddings changed for {cell['cell']} {arm}")
            folder = out / cell["cell"] / arm
            folder.mkdir(parents=True)
            r, _ = evaluate_sealed(folder, sealed_dir, request, groups, original_dir, n_train)
            rows.append({**base, "arm": arm, "gamma": gamma, "status": "ok", "run": run, **r})
        print("released", cell["cell"], flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("cell", "arm", "gamma", "status"), k))
    with (out / "test_endpoints.csv").open("x", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    write_json(out / "release_manifest.json", {"seal_sha256": body["seal_sha256"], "rows": len(rows),
                                               "test_endpoints_sha256": file_sha256(out / "test_endpoints.csv"),
                                               "released_utc": datetime.now(UTC).isoformat()})
    print("RELEASED", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--selfcheck", action="store_true")
    g.add_argument("--release", action="store_true")
    args = parser.parse_args()
    selfcheck() if args.selfcheck else release()


if __name__ == "__main__":
    main()
