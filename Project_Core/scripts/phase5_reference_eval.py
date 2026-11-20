"""Compute robust and extended validation views for Original and saved Phase4 endpoints.

No training and no retained-training access. Phase4 run folders are read only; all outputs go to
a new run. Original is evaluated once per development request, because extra queries depend on the
target.
"""

import csv
import json

import numpy as np
import torch
from PIL import Image

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_protocol import csv_bytes, read_csv
from face_unlearning.paths import ROOT
from face_unlearning.robust_eval import (
    embed_tensors,
    extended_metrics,
    extended_tensors,
    extra_queries,
    load_extended,
    robust_views,
)
from face_unlearning.training_backend import build_model
from face_unlearning.training_data import identity_mapping, preprocess_image
from face_unlearning.unlearn_base import read_json

ANALYSIS = "Runs/budget_analysis/20261023T150939381041Z_phase04_final_f2873e/tables"
DEVELOPMENT = ("K1_high_00", "K1_medium_00", "K1_low_00", "K1_high_01", "K1_medium_01", "K1_low_01")


def flatten(prefix, values):
    return {f"{prefix}_{k}": v for k, v in values.items() if k != "identities"}


def main():
    config = read_json(ROOT / "Project_Core/configs/contribution_main.json")
    with Run("phase5_reference_views", {"classification": "phase5_reference"}, "contribution_pilot") as run:
        bundle = ROOT / config["manifest_bundle"]
        requests = {r["request_id"]: r for r in read_json(bundle / "requests.json")}
        groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
        counts = {"high": 16, "medium": 8, "low": 4}
        validation = read_csv(bundle / "validation.csv")
        original = torch.load(ROOT / config["original_checkpoint"], map_location="cpu", weights_only=False)
        preprocessing = original["config"]["preprocessing"]
        extended = load_extended(config)
        cache = ROOT / "Data/cache" / f"phase5_ext_{config['extended_bundle_sha256'][:16]}"
        tensors = {
            name: extended_tensors(
                extended[name], cache / f"{name}.pt", ROOT / config["image_root"], preprocessing
            )
            for name in ("val_distractors", "val_unseen")
        }
        model = build_model(original["config"], initialize=False).to("cuda").eval()
        mapping = identity_mapping(bundle)
        write_json(run.path / "identity_mapping_size.json", {"classes": len(mapping)})

        def extra_tensor(rows):
            if not rows:
                return None
            out = []
            for row in rows:
                path = ROOT / config["image_root"] / row["relative_path"]
                if file_sha256(path) != row["sha256"]:
                    raise ValueError("Changed extra image")
                with Image.open(path) as image:
                    out.append(preprocess_image(image, preprocessing, False))
            return torch.stack(out)

        def evaluate_state(state, z_base, request_id):
            target = requests[request_id]["forgotten_identities"][0]
            model.load_state_dict(state, strict=True)
            z_d = embed_tensors(model, tensors["val_distractors"], True)
            z_u = embed_tensors(model, tensors["val_unseen"], True)
            rows = extra_queries(extended["val_extra"], target, counts[groups[target]])
            batch = extra_tensor(rows)
            z_e = None if batch is None else embed_tensors(model, batch, True)
            return extended_metrics(
                z_base, validation, z_d, extended["val_distractors"], z_u, extended["val_unseen"],
                z_e, rows, {target}, groups,
            )  # fmt: skip

        pilots = {
            p.name.split("_shared20")[0].split("Z_", 1)[1]: p
            for p in (ROOT / "Runs/budget_pilot").iterdir()
            if "_shared20_" in p.name
        }
        table = []
        for request_id in DEVELOPMENT:
            target = requests[request_id]["forgotten_identities"][0]
            # Original validation embeddings are identical for every request.
            source = pilots.get(request_id) or next(iter(pilots.values()))
            baseline = source / "validation_000000"
            with np.load(baseline / "embeddings.npz") as values:
                z_base = torch.as_tensor(values["embeddings"])
            views = robust_views(baseline, baseline, {target}, groups, write=False)
            ext = evaluate_state(original["model"], z_base, request_id)
            table.append(
                {
                    "run": "ORIGINAL",
                    "method": "original",
                    "request_id": request_id,
                    "protocol": "",
                    "budget_multiple": "",
                    "budget": 0,
                    "gamma": "",
                    "raw_forgotten_map": views["raw"]["forgotten"]["map"],
                    "raw_forgotten_rank1": views["raw"]["forgotten"]["rank1"],
                    "raw_retained_map": views["raw"]["retained"]["map"],
                    "centered_forgotten_map": views["centered"]["forgotten"]["map"],
                    "centered_forgotten_rank1": views["centered"]["forgotten"]["rank1"],
                    "centered_retained_map": views["centered"]["retained"]["map"],
                    "cached_forgotten_map": views["cached_original_gallery"]["forgotten"]["map"],
                    "cached_retained_map": views["cached_original_gallery"]["retained"]["map"],
                    "ext_forgotten_queries": ext["forgotten_queries"],
                    "ext_raw_forgotten_map": ext["raw"]["forgotten"]["map"],
                    "ext_raw_forgotten_rank1": ext["raw"]["forgotten"]["rank1"],
                    "ext_raw_retained_map": ext["raw"]["retained"]["map"],
                    "ext_centered_forgotten_map": ext["centered"]["forgotten"]["map"],
                    "ext_centered_forgotten_rank1": ext["centered"]["forgotten"]["rank1"],
                    "ext_centered_retained_map": ext["centered"]["retained"]["map"],
                    "ext_raw_unseen_map": ext["raw"]["unseen_utility"]["map"],
                    "ext_centered_unseen_map": ext["centered"]["unseen_utility"]["map"],
                    "ext_raw_retained_low_map": ext["raw"]["retained_low"]["map"],
                    "ext_raw_retained_medium_map": ext["raw"]["retained_medium"]["map"],
                    "ext_raw_retained_high_map": ext["raw"]["retained_high"]["map"],
                }
            )
            print("ORIGINAL", request_id, table[-1]["ext_raw_forgotten_map"], flush=True)
        endpoints = list(csv.DictReader((ROOT / ANALYSIS / "all_validation_endpoints.csv").open(encoding="utf-8")))
        for row in endpoints:
            path = ROOT / row["run"]
            final = torch.load(path / "checkpoints/final.pt", map_location="cpu", weights_only=False)
            request_id = row["request_id"]
            target = requests[request_id]["forgotten_identities"][0]
            pilot = pilots.get(request_id)
            baseline = pilot / "validation_000000"
            views = robust_views(path / "validation_000500", baseline, {target}, groups, write=False)
            with np.load(path / "validation_000500/embeddings.npz") as values:
                z_base = torch.as_tensor(values["embeddings"])
            ext = evaluate_state(final["model"], z_base, request_id)
            table.append(
                {
                    "run": row["run"],
                    "method": row["method"],
                    "request_id": request_id,
                    "protocol": row["protocol"],
                    "budget_multiple": row["budget_multiple"],
                    "budget": row["budget"],
                    "gamma": row["gamma"],
                    "raw_forgotten_map": views["raw"]["forgotten"]["map"],
                    "raw_forgotten_rank1": views["raw"]["forgotten"]["rank1"],
                    "raw_retained_map": views["raw"]["retained"]["map"],
                    "centered_forgotten_map": views["centered"]["forgotten"]["map"],
                    "centered_forgotten_rank1": views["centered"]["forgotten"]["rank1"],
                    "centered_retained_map": views["centered"]["retained"]["map"],
                    "cached_forgotten_map": views["cached_original_gallery"]["forgotten"]["map"],
                    "cached_retained_map": views["cached_original_gallery"]["retained"]["map"],
                    "ext_forgotten_queries": ext["forgotten_queries"],
                    "ext_raw_forgotten_map": ext["raw"]["forgotten"]["map"],
                    "ext_raw_forgotten_rank1": ext["raw"]["forgotten"]["rank1"],
                    "ext_raw_retained_map": ext["raw"]["retained"]["map"],
                    "ext_centered_forgotten_map": ext["centered"]["forgotten"]["map"],
                    "ext_centered_forgotten_rank1": ext["centered"]["forgotten"]["rank1"],
                    "ext_centered_retained_map": ext["centered"]["retained"]["map"],
                    "ext_raw_unseen_map": ext["raw"]["unseen_utility"]["map"],
                    "ext_centered_unseen_map": ext["centered"]["unseen_utility"]["map"],
                    "ext_raw_retained_low_map": ext["raw"].get("retained_low", {}).get("map", ""),
                    "ext_raw_retained_medium_map": ext["raw"].get("retained_medium", {}).get("map", ""),
                    "ext_raw_retained_high_map": ext["raw"].get("retained_high", {}).get("map", ""),
                }
            )
            print(row["method"], request_id, row["gamma"], flush=True)
        (run.path / "tables/reference_views.csv").write_bytes(csv_bytes(table, list(table[0])))
        write_json(
            run.path / "summary.json",
            {
                "test_artifacts_read": False,
                "retained_training_images_read": 0,
                "phase4_runs": len(endpoints),
                "note": "Original validation baseline is shared across requests.",
            },
        )
        print(json.dumps({"rows": len(table), "run": str(run.path)}))


if __name__ == "__main__":
    main()
