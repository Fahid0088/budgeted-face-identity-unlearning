"""Stage E, descriptive: do group differences and saturation follow image count or the identity?

Reads validation only. The same identity appears at different training counts across the base,
rot1, rot2 and balanced originals, all seed 42 with the same held-out images.
"""

import json
from collections import defaultdict

import numpy as np
import torch
from make_phase5_stage_e import BASE, CONDITIONS, trained

from face_unlearning.artifacts import Run, write_json
from face_unlearning.data_protocol import csv_bytes, read_csv
from face_unlearning.metrics import retrieval
from face_unlearning.paths import ROOT
from face_unlearning.robust_eval import center_with, embed_tensors, extended_tensors, load_extended
from face_unlearning.training_backend import build_model
from face_unlearning.unlearn_base import read_json

COUNTS = {"high": 16, "medium": 8, "low": 4}
CONFIG = "Project_Core/configs/contribution_main.json"


def condition_table(config):
    """One row per identity per original, on the base gallery and with distractors added."""
    runs = {name: value["run"] for name, value in trained().items()}
    runs["base"] = (ROOT / config["original_checkpoint"]).parent.parent
    extended = load_extended(config)
    cache = ROOT / "Data/cache" / f"phase5_ext_{config['extended_bundle_sha256'][:16]}"
    table = []
    base_groups = {r["identity"]: r["group"] for r in read_csv(ROOT / BASE / "groups.csv")}
    for name, run in sorted(runs.items()):
        spec = CONDITIONS.get(name, {"bundle": BASE, "condition": "imbalanced"})
        groups = {r["identity"]: r for r in read_csv(ROOT / spec["bundle"] / "groups.csv")}
        registry = [json.loads(line) for line in (run / "checkpoint_registry.jsonl").open()]
        best = [r for r in registry if r["selected_best"]][-1]
        checkpoint = run / "checkpoints" / best["checkpoint"].replace("\\", "/").rsplit("/", 1)[1]
        original = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = build_model(original["config"], initialize=False).to("cuda").eval()
        model.load_state_dict(original["model"], strict=True)
        with np.load(run / "best_validation_reloaded/embeddings.npz") as values:
            z, labels, ids = values["embeddings"], values["identities"], values["image_ids"]
        tensors = extended_tensors(
            extended["val_distractors"], cache / "val_distractors.pt", ROOT / config["image_root"],
            original["config"]["preprocessing"],
        )  # fmt: skip
        z_d = embed_tensors(model, tensors, True)
        labels, ids = labels.astype(str).tolist(), ids.astype(str).tolist()
        z = torch.as_tensor(z)
        gallery = torch.cat([z, z_d])
        gallery_labels = labels + [r["identity"] for r in extended["val_distractors"]]
        gallery_ids = ids + [r["image_id"] for r in extended["val_distractors"]]
        centered_gallery, centered_query = center_with(gallery, z)
        views = {
            "raw_base": retrieval(z, labels, z, labels, ids, ids),
            "raw_distractors": retrieval(z, labels, gallery, gallery_labels, ids, gallery_ids),
            "centered_distractors": retrieval(
                centered_query, labels, centered_gallery, gallery_labels, ids, gallery_ids
            ),
        }
        cells = defaultdict(dict)
        for view, result in views.items():
            for row in result["per_identity"]:
                cells[row["identity"]][view] = row["map"]
        key = "balanced_train" if spec["condition"] == "balanced" else "imbalanced_train"
        for identity, values in sorted(cells.items()):
            table.append(
                {
                    "condition": name,
                    "identity": identity,
                    "base_group": base_groups[identity],
                    "n": int(groups[identity][key]),
                    **values,
                }
            )
    return table


def identity_count_summary(table, view):
    """Means by base group and count, plus within-identity count effects."""
    cells = defaultdict(list)
    for row in table:
        cells[(row["base_group"], row["n"])].append(row[view])
    means = [
        {
            "view": view,
            "base_group": group,
            "n": n,
            "observations": len(values),
            "mean_map": float(np.mean(values)),
        }
        for (group, n), values in sorted(cells.items())
    ]
    by_identity = defaultdict(dict)
    for row in table:
        by_identity[row["identity"]].setdefault(row["n"], []).append(row[view])
    effects = []
    for low, high in ((4, 8), (8, 16), (4, 16)):
        differences = np.array(
            [
                np.mean(v[high]) - np.mean(v[low])
                for v in by_identity.values()
                if high in v and low in v
            ]
        )
        rng = np.random.default_rng(6)
        boots = [
            differences[rng.integers(0, len(differences), len(differences))].mean()
            for _ in range(2000)
        ]
        effects.append(
            {
                "view": view,
                "contrast": f"n{high}_minus_n{low}",
                "identities": len(differences),
                "mean_change": float(differences.mean()),
                "low": float(np.percentile(boots, 2.5)),
                "high": float(np.percentile(boots, 97.5)),
            }
        )
    # Share of variance left after removing identity means, versus after removing count means.
    values = np.array([row[view] for row in table])
    identity_mean = {i: np.mean([r[view] for r in table if r["identity"] == i]) for i in by_identity}
    count_mean = {n: np.mean([r[view] for r in table if r["n"] == n]) for n in (4, 8, 16)}
    total = float(((values - values.mean()) ** 2).sum())
    variance = {
        "view": view,
        "observations": len(values),
        "r2_identity": 1 - float(sum((r[view] - identity_mean[r["identity"]]) ** 2 for r in table)) / total,
        "r2_count": 1 - float(sum((r[view] - count_mean[r["n"]]) ** 2 for r in table)) / total,
    }
    return means, effects, variance


def target_table():
    """Zero-loss and retrieval for the same forget target at different counts."""
    rows = []
    for path in sorted((ROOT / "Runs/contribution_pilot").glob("*/summary.json")):
        summary = read_json(path)
        entry = summary.get("entry")
        if not entry or not summary.get("training_complete"):
            continue
        if read_json(path.parent / "metadata.json")["status"] != "completed":
            continue
        if entry["stage"] == "A" and entry["arm"] != "base":
            continue
        if entry["stage"] not in {"A", "E"}:
            continue
        rows.append(
            {
                "run": str(path.parent.relative_to(ROOT)),
                "arm": entry["arm"],
                "condition": entry.get("overrides", {}).get("rotation_name", "base"),
                "request_id": entry["request_id"],
                "target": read_json(path.parent / "resolved_config.json")["request"][
                    "forgotten_identities"
                ][0],
                "n": summary["n_forget_images"],
                "zero_loss_logged_steps": summary["zero_loss_logged_steps"],
                "first_zero_loss_step": summary["first_zero_loss_step"],
                "last20_gradient_norm": summary["last20_gradient_norm"],
                "forgotten_map": summary["validation"]["forgotten_map"],
                "forgotten_rank1": summary["validation"]["forgotten_rank1"],
                "ext_forgotten_queries": summary["extended"]["forgotten_queries"],
                "ext_forgotten_map": summary["extended"]["raw"]["forgotten"]["map"],
                "ext_centered_forgotten_map": summary["extended"]["centered"]["forgotten"]["map"],
                "retained_map": summary["validation"]["retained_map"],
                "ext_retained_map": summary["extended"]["raw"]["retained"]["map"],
            }
        )
    return sorted(rows, key=lambda r: (r["target"], r["n"]))


def main():
    config = read_json(ROOT / CONFIG)
    with Run("phase5_analysis_E", {"stage": "E", "test_allowed": False}, "contribution_analysis") as run:
        table = condition_table(config)
        (run.path / "tables/identity_by_condition.csv").write_bytes(csv_bytes(table, list(table[0])))
        means, effects, variances = [], [], []
        for view in ("raw_base", "raw_distractors", "centered_distractors"):
            m, e, v = identity_count_summary(table, view)
            means += m
            effects += e
            variances.append(v)
        (run.path / "tables/group_by_count_means.csv").write_bytes(csv_bytes(means, list(means[0])))
        (run.path / "tables/within_identity_effects.csv").write_bytes(
            csv_bytes(effects, list(effects[0]))
        )
        (run.path / "tables/variance_shares.csv").write_bytes(
            csv_bytes(variances, list(variances[0]))
        )
        targets = target_table()
        (run.path / "tables/targets_by_count.csv").write_bytes(csv_bytes(targets, list(targets[0])))
        result = {
            "classification": "descriptive, validation only, one seed per condition",
            "means": means,
            "within_identity": effects,
            "variance": variances,
            "targets": targets,
            "test_used": False,
        }
        write_json(run.path / "summary.json", result)
        print(json.dumps({k: result[k] for k in ("within_identity", "variance")}, indent=2))
        for row in targets:
            print(
                row["condition"], row["target"], "n", row["n"], "zero", row["zero_loss_logged_steps"],
                "first", row["first_zero_loss_step"], "f4q", round(row["forgotten_map"], 3),
                "ext", round(row["ext_forgotten_map"], 3), "ret", round(row["retained_map"], 3),
            )  # fmt: skip
        print("ANALYSIS", run.path)


if __name__ == "__main__":
    main()
