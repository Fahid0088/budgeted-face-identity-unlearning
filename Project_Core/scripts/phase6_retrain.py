"""Phase 6 control: retrain each cell's original without the target, from the same pretrained initialisation.

    python Project_Core/scripts/phase6_retrain.py [--only-cells A,B] [--limit N]

Runs the unchanged face_unlearning.train_original.run_training with the original's own config (so the frozen
Phase 2 training lock still verifies), seed and selection rule. Only two things differ, both recorded:
  * the target identity's rows are removed from the training manifest when it is read;
  * checkpoint payloads are kept in memory instead of on disk (51 retrains x ~2 GB would not fit), and the
    trainer's reload-and-reproduce check runs against that in-memory copy.
The selected epoch is then evaluated on validation and written as sealed test embeddings.
"""

import argparse
import json
import sys
import time

import torch

from face_unlearning import phase6, train_original
from face_unlearning.artifacts import Run, write_json
from face_unlearning.data_protocol import read_csv
from face_unlearning.paths import ROOT
from face_unlearning.protected_support import state_hash
from face_unlearning.training_data import identity_mapping
from face_unlearning.unlearn_base import setup_model
from face_unlearning.unlearning_data import CachedDataset
from face_unlearning.unlearning_eval import evaluate

REAL = {"read_csv": train_original.read_csv, "save_checkpoint": train_original.save_checkpoint,
        "file_sha256": train_original.file_sha256, "Run": train_original.Run, "load": torch.load}
CONFIGS = {"s42": "original_seed_42.json", "s123": "original_seed_123.json", "s2026": "original_seed_2026.json",
           "rot1": "phase5_original_rot1.json", "rot2": "phase5_original_rot2.json",
           "balanced": "phase5_original_balanced.json"}


def done_cells():
    found = {}
    for path in (ROOT / "Runs/phase6_retrain").glob("*/retrain_summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        if s.get("complete"):
            found[s["cell"]] = path.parent
    return found


def retrain(cell, request):
    config = json.loads((ROOT / "Project_Core/configs" / CONFIGS[cell["model"]]).read_text(encoding="utf-8"))
    target = request["forgotten_identities"][0]
    memory, real_load, real_read = {}, REAL["load"], REAL["read_csv"]
    removed = {}

    def read_csv_without_target(path):
        rows = real_read(path)
        if str(path).replace("\\", "/").rsplit("/", 1)[-1].startswith("train_"):
            removed[str(path)] = sum(1 for r in rows if r["identity"] == target)
            rows = [r for r in rows if r["identity"] != target]
        return rows

    def save_in_memory(path, model, *_args, **_kw):
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        memory[str(type(path)(path).resolve())] = state
        return state_hash(state)

    def load(path, *a, **kw):
        key = str(path)
        if key in memory:
            return {"model": memory[key]}
        return real_load(path, *a, **kw)

    def sha(path):
        key = str(path)
        return state_hash(memory[key]) if key in memory else REAL["file_sha256"](path)

    train_original.read_csv = read_csv_without_target
    train_original.save_checkpoint = save_in_memory
    train_original.file_sha256 = sha
    train_original.Run = lambda name, cfg, kind: Run(f"retrain_{cell['cell']}", cfg, "phase6_retrain")
    torch.load = load
    try:
        started = time.perf_counter()
        run_path = train_original.run_training(config)
        seconds = time.perf_counter() - started
    finally:
        torch.load = real_load
        for name in ("read_csv", "save_checkpoint", "file_sha256", "Run"):
            setattr(train_original, name, REAL[name])
    summary = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))
    best = memory[summary["best_checkpoint"]]
    model = setup_model({"model": best, "config": config}, "cuda", "HardDisp")
    bundle = ROOT / request["bundle"]
    shared = {"image_root": ROOT / config["image_root"], "identity_to_label": identity_mapping(bundle),
              "preprocessing": config["preprocessing"], "training": False}
    groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
    validation = CachedDataset(read_csv(bundle / "validation.csv"), **shared)
    _result, subset = evaluate(model, validation, groups, config, run_path / "retrain_validation", {target}, None)
    sealed = phase6.write_sealed_test(
        model, {"amp": config["training"]["amp"], "image_root": config["image_root"],
                "bundle_sha256": request["bundle"].rsplit("_", 1)[1]}, bundle, shared, target, run_path)
    out = {"cell": cell["cell"], "request_id": request["request_id"], "model": cell["model"], "target": target,
           "removed_training_rows": removed, "best_epoch": summary["best_epoch"],
           "best_state_sha256": state_hash(best), "validation": {k: subset[k] for k in subset},
           "retrain_seconds": seconds, "checkpoints_on_disk": False, "complete": True, **sealed,
           "test_metrics_computed": False, "argv": sys.argv}
    write_json(run_path / "retrain_summary.json", out)
    return run_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-cells", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    design = json.loads((ROOT / "Project_Guides/phase06_design.json").read_text(encoding="utf-8"))
    plan = json.loads((ROOT / "Project_Core/configs/phase6_main.json").read_text(encoding="utf-8"))
    requests = {e["cell"]: e["request_def"] for e in plan["entries"]}
    cells = [c for c in design["cells"] if c["role"] == "primary"]
    if args.only_cells:
        cells = [c for c in cells if c["cell"] in set(args.only_cells.split(","))]
    done, ran = done_cells(), 0
    for cell in cells:
        if cell["cell"] in done:
            print("REUSE retrain", cell["cell"], flush=True)
            continue
        if args.limit and ran >= args.limit:
            break
        print("RETRAIN", cell["cell"], flush=True)
        path = retrain(cell, requests[cell["cell"]])
        print("DONE", path, flush=True)
        ran += 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
