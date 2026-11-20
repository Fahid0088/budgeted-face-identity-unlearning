"""Measure one-image probe noise for H_D: several probe seeds, forward passes only, no training."""

import itertools
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from face_unlearning.artifacts import Run, write_json
from face_unlearning.budget import select_retained
from face_unlearning.data_protocol import csv_bytes, derived_seed
from face_unlearning.paths import ROOT
from face_unlearning.train_contribution import embed_rows
from face_unlearning.train_protected import context
from face_unlearning.training_backend import build_model
from face_unlearning.unlearn_base import read_json
from face_unlearning.unlearning_data import CachedDataset

REQUESTS = ("K1_medium_00", "K1_low_00", "K1_high_00", "K1_medium_01")
SEEDS = 5


def probe_ce(model, state, dataset, order, target, config):
    model.load_state_dict(state, strict=True)
    z = embed_rows(model, dataset, order, config)
    return torch.nn.functional.cross_entropy(
        model.classifier(z, None).float(), target, reduction="none"
    ).tolist()


def main():
    config = read_json(ROOT / "Project_Core/configs/contribution_main.json")
    label = {"classification": "phase5_probe_noise", "seeds": SEEDS, "test_allowed": False}
    with Run("phase5_probe_noise", label, "contribution_pilot") as run:
        rows, pairs = [], []
        pilots = {
            p.name.split("_shared20")[0].split("Z_", 1)[1]: p
            for p in (ROOT / "Runs/budget_pilot").iterdir()
            if "_shared20_" in p.name
        }
        for request_id in REQUESTS:
            _, _, _, original, _, groups, _, _, rrows, shared = context(config, request_id)
            pilot = torch.load(
                pilots[request_id] / "checkpoints/pilot.pt", map_location="cpu", weights_only=False
            )
            pools = {}
            for row in rrows:
                pools.setdefault(row["identity"], []).append(row["image_id"])
            model = build_model(original["config"], initialize=False).to("cuda").eval()
            labels = shared["identity_to_label"]
            by_id = {r["image_id"]: r for r in rrows}
            damage = {}
            union = set()
            for seed_index in range(SEEDS):
                seed = derived_seed(44002, f"probe_noise:{request_id}:{seed_index}")
                probes = select_retained(pools, len(pools), {}, method="uniform", seed=seed)["probes"]
                union |= set(probes.values())
                identities = sorted(probes)
                dataset = CachedDataset([by_id[probes[i]] for i in identities], **shared)
                order = list(range(len(identities)))
                target = torch.tensor([labels[i] for i in identities], device="cuda")
                before, after = (
                    probe_ce(model, state, dataset, order, target, config)
                    for state in (original["model"], pilot["model"])
                )
                signed = np.array(after) - np.array(before)
                damage[seed_index] = dict(zip(identities, signed.tolist(), strict=True))
                rows.append(
                    {
                        "request_id": request_id,
                        "probe_seed": seed_index,
                        "mean_signed_ce_damage": float(signed.mean()),
                        "clamped_zero_probes": int((signed <= 0).sum()),
                        "probes": len(identities),
                    }
                )
            for a, b in itertools.combinations(range(SEEDS), 2):
                common = sorted(damage[a])
                pairs.append(
                    {
                        "request_id": request_id,
                        "seed_a": a,
                        "seed_b": b,
                        "spearman_all": float(
                            spearmanr(
                                [damage[a][i] for i in common], [damage[b][i] for i in common]
                            ).statistic
                        ),
                        **{
                            f"spearman_{g}": float(
                                spearmanr(
                                    [damage[a][i] for i in common if groups[i] == g],
                                    [damage[b][i] for i in common if groups[i] == g],
                                ).statistic
                            )
                            for g in ("high", "medium", "low")
                        },
                    }
                )
            rows[-1]["unique_probe_images_across_seeds_for_request"] = len(union)
        (run.path / "tables/probe_noise_seeds.csv").write_bytes(
            csv_bytes(rows, sorted({k for r in rows for k in r}))
        )
        (run.path / "tables/probe_noise_pairs.csv").write_bytes(csv_bytes(pairs, list(pairs[0])))
        summary = {}
        for request_id in REQUESTS:
            values = [p for p in pairs if p["request_id"] == request_id]
            summary[request_id] = {
                key: float(np.mean([v[key] for v in values]))
                for key in ("spearman_all", "spearman_high", "spearman_medium", "spearman_low")
            }
        write_json(run.path / "summary.json", {"mean_pairwise_spearman": summary, "test_used": False})
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
