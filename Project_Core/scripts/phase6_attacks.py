"""Phase 6 residual-information attacks on the fixed attack subset (selected endpoints only).

    python Project_Core/scripts/phase6_attacks.py rerun                 # after the seal: checkpointed reruns
    python Project_Core/scripts/phase6_attacks.py attack --split validation
    python Project_Core/scripts/phase6_attacks.py attack --split test   # refuses without the seal

Arms per cell: Original, no repair, real_B25, proxy_P25 (frozen methods). Attacks, each a declared adaptation:
  * prototype (after Ha et al., Prototypical Relearning Attack): per-identity prototypes from k=5 training images
    (the target's from its forget set), nearest-prototype identification of held-out queries. Ha et al. re-attach
    the prototype to a classifier head; for an embedding model the nearest-prototype rule is the equivalent.
  * linear_probe (after Gao et al., An Illusion of Unlearning): multinomial logistic regression on embeddings of
    all training images, including the target's, evaluated on held-out queries.
  * relearning: 25 and 100 SGD updates on retained training images only (cross-entropy through the frozen head,
    lr 1e-4), then forgotten retrieval mAP again.
Gallery-centered and cached-Original-gallery retrieval are already computed for every run by robust_views.
"""

import argparse
import copy
import csv
import hashlib
import json
import random
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from face_unlearning.artifacts import file_sha256, write_json
from face_unlearning.data_protocol import read_csv
from face_unlearning.paths import ROOT
from face_unlearning.train_contribution import embed_rows
from face_unlearning.training_data import identity_mapping
from face_unlearning.unlearn_base import read_json, setup_model
from face_unlearning.unlearning_data import CachedDataset
from face_unlearning.unlearning_eval import evaluate

SEAL = ROOT / "Project_Guides/phase06_selection_seal.json"
ARMS = ("no_repair", "real_B25", "proxy_P25")
K_PROTO, SEED = 5, 66006
RELEARN_STEPS = (25, 100)


def seal():
    if not SEAL.exists():
        raise SystemExit("Selections are not sealed yet")
    body = json.loads(SEAL.read_text(encoding="utf-8"))
    check = {k: v for k, v in body.items() if k != "seal_sha256"}
    if hashlib.sha256(json.dumps(check, sort_keys=True).encode()).hexdigest() != body["seal_sha256"]:
        raise SystemExit("Seal hash mismatch")
    return body


def rerun():
    body = seal()
    design = read_json(ROOT / "Project_Guides/phase06_design.json")
    plan = read_json(ROOT / "Project_Core/configs/phase6_main.json")
    entries = []
    for s in body["selections"]:
        if s["cell"] in design["attack_subset"] and s["arm"] in ARMS and s.get("run"):
            e = next(x for x in plan["entries"] if x["cell"] == s["cell"] and x["arm"] == s["arm"]
                     and x["gamma"] == s["gamma"])
            entries.append({**e, "save_checkpoint": True, "stage": "P6A", "source_run": s["run"],
                            "plan_id": e["plan_id"] + "_ckpt"})
    out = ROOT / "Project_Core/configs/phase6_attack_reruns.json"
    if not out.exists():
        write_json(out, {**{k: plan[k] for k in ("config", "disk_reserve_gib")}, "name": "phase6_attack_reruns",
                         "run_cap": len(entries), "wall_budget_seconds": 6 * 3600, "entries": entries})
    subprocess.run([sys.executable, "-X", "utf8", "-u", str(ROOT / "Project_Core/scripts/run_phase6_plan.py"),
                    "--plan", str(out)], check=True)


def matching_reruns():
    """Checkpointed reruns whose validation embeddings equal the selected run's, byte for byte."""
    found = {}
    for path in (ROOT / "Runs/contribution_pilot").glob("*/summary.json"):
        s = read_json(path)
        e = s.get("entry", {})
        if e.get("stage") != "P6A" or not s.get("checkpoint"):
            continue
        a = file_sha256(path.parent / "validation_000500/embeddings.npz")
        b = file_sha256(ROOT / e["source_run"] / "validation_000500/embeddings.npz")
        found[(e["cell"], e["arm"])] = {"run": path.parent, "checkpoint": ROOT / s["checkpoint"],
                                        "entry": e, "deterministic_match": a == b}
    return found


def embed(model, rows, shared, config):
    ds = CachedDataset(rows, **shared)
    z = embed_rows(model, ds, list(range(len(rows))), config)
    return torch.nn.functional.normalize(z.float(), dim=1).cpu().numpy()


def attack_one(model, request, config, split, out_dir):
    bundle = ROOT / request["bundle"]
    target = request["forgotten_identities"][0]
    shared = {"image_root": ROOT / config["image_root"], "identity_to_label": identity_mapping(bundle),
              "preprocessing": config["preprocessing"], "training": False}
    train = read_csv(bundle / request["train_file"])
    queries = read_csv(bundle / f"{split}_queries.csv")
    rng = random.Random(SEED)
    by_id = {}
    for r in sorted(train, key=lambda r: r["image_id"]):
        by_id.setdefault(r["identity"], []).append(r)
    proto_rows = [r for i in sorted(by_id) for r in rng.sample(by_id[i], min(K_PROTO, len(by_id[i])))]
    zp, zq, zt = embed(model, proto_rows, shared, config), embed(model, queries, shared, config), \
        embed(model, train, shared, config)
    ids = sorted(by_id)
    protos = np.stack([zp[[k for k, r in enumerate(proto_rows) if r["identity"] == i]].mean(0) for i in ids])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    pred = np.array(ids)[np.argmax(zq @ protos.T, axis=1)]
    truth = np.array([r["identity"] for r in queries])
    is_t = truth == target
    probe = LogisticRegression(max_iter=3000, C=1.0)
    probe.fit(zt, [r["identity"] for r in train])
    ppred = probe.predict(zq)
    return {"prototype_target_top1": float((pred[is_t] == target).mean()),
            "prototype_retained_top1": float((pred[~is_t] == truth[~is_t]).mean()),
            "probe_target_acc": float((ppred[is_t] == target).mean()),
            "probe_retained_acc": float((ppred[~is_t] == truth[~is_t]).mean()),
            "target_queries": int(is_t.sum())}


def relearn(model, request, config, split, out_dir, steps):
    bundle = ROOT / request["bundle"]
    target = request["forgotten_identities"][0]
    shared = {"image_root": ROOT / config["image_root"], "identity_to_label": identity_mapping(bundle),
              "preprocessing": config["preprocessing"], "training": False}
    rows = [r for r in read_csv(bundle / request["train_file"]) if r["identity"] != target]
    ds = CachedDataset(rows, **shared)
    m = copy.deepcopy(model)
    m.train()
    m.eval()  # same policy as unlearning: BN buffers frozen, dropout off, head frozen
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-4, momentum=0.9)
    gen = random.Random(SEED + max(steps))  # one draw sequence; checkpoints at each step count in `steps`
    results = {}
    groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
    held = CachedDataset(read_csv(bundle / f"{split}.csv"), **shared)
    for step in range(1, max(steps) + 1):
        idx = gen.sample(range(len(rows)), 16)
        x = torch.stack([ds[i][0] for i in idx]).to("cuda")
        y = torch.tensor([shared["identity_to_label"][rows[i]["identity"]] for i in idx], device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config["amp"]):
            logits = m.classifier(m(x), None).float()
        loss = torch.nn.functional.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in steps:
            _r, subset = evaluate(m, held, groups, config, out_dir / f"relearn_{step:03d}", {target}, None)
            results[step] = {"forgotten_map": subset["forgotten"]["map"], "retained_map": subset["retained"]["map"]}
    return results


def attack(split):
    if split == "test":
        seal()
    design = read_json(ROOT / "Project_Guides/phase06_design.json")
    plan = read_json(ROOT / "Project_Core/configs/phase6_main.json")
    requests = {e["cell"]: e for e in plan["entries"]}
    reruns = matching_reruns()
    out = ROOT / "Runs/phase6_attacks" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + f"_{split}")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for cell in design["attack_subset"]:
        e = requests[cell]
        request, overrides = e["request_def"], e["overrides"]
        original = torch.load(ROOT / overrides["original_checkpoint"], map_location="cpu", weights_only=False)
        models = {"Original": original}
        for arm in ARMS:
            r = reruns.get((cell, arm))
            if r is None or not r["deterministic_match"]:
                rows.append({"cell": cell, "arm": arm, "status": "missing or non-deterministic rerun"})
                continue
            ck = torch.load(r["checkpoint"], map_location="cpu", weights_only=False)
            models[arm] = {"model": ck["model"], "config": original["config"]}
        for arm, ck in models.items():
            model = setup_model(ck, "cuda", "HardDisp")
            cfg = {**original["config"], "amp": True, "image_root": "Data/raw/img_align_celeba"}
            d = out / f"{cell}_{arm}"
            d.mkdir()
            res = attack_one(model, request, cfg, split, d)
            res.update({f"relearn{k}_{m}": v[m] for k, v in relearn(model, request, cfg, split, d,
                                                                       RELEARN_STEPS).items() for m in v})
            rows.append({"cell": cell, "arm": arm, "stratum": e["stratum"], "model": e["model"], "status": "ok",
                         **res})
            print(cell, arm, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)}, flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("cell", "arm", "status"), k))
    with (out / "attacks.csv").open("x", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    write_json(out / "attack_protocol.json", {"split": split, "k_prototype": K_PROTO, "seed": SEED,
                                              "relearn_steps": RELEARN_STEPS, "doc": __doc__})
    print("WROTE", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["rerun", "attack"])
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    rerun() if args.step == "rerun" else attack(args.split)


if __name__ == "__main__":
    main()
