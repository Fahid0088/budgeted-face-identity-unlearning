"""Phase5 preflight: mechanism diagnostics from saved seed42 VALIDATION artifacts, no training.

The only new image reads are the already-selected one-per-identity retained training probes, used
to measure the proposed frozen-head CE damage on CPU. No test artifact is read. Every result here
is a request-level diagnostic that may guide bounded Phase5 work, not a contribution finding.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

from face_unlearning.artifacts import Run, write_json
from face_unlearning.paths import ROOT
from face_unlearning.training_backend import build_model
from face_unlearning.training_data import preprocess_image

ORIGINAL_RUN = ROOT / "Runs/original_model/20261019T172523794887Z_cosface_seed42_c38f1a"
CHECKPOINT = ORIGINAL_RUN / "checkpoints/epoch_011_step_000770.pt"
ANALYSIS = ROOT / "Runs/budget_analysis/20261023T150939381041Z_phase04_final_f2873e/tables"
PILOTS = ROOT / "Runs/budget_pilot"
BUNDLE = ROOT / "Data/manifests/celeba100_5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac"
IMAGE_ROOT = ROOT / "Data/raw/img_align_celeba"
REQUESTS = ("K1_high_00", "K1_medium_00", "K1_low_00")
SELECTED_GAMMA = {"K1_high_00": 1.0, "K1_medium_00": 0.1, "K1_low_00": 0.01}
STEPS = (20, 25, 50, 100, 250, 500)
RESAMPLES = 2000


def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(path, records):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def spearman_ci(x, y, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": len(x), "rho": None, "low": None, "high": None}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(x), len(x))
        if np.ptp(x[pick]) and np.ptp(y[pick]):
            samples.append(spearmanr(x[pick], y[pick]).statistic)
    return {
        "n": len(x),
        "rho": float(spearmanr(x, y).statistic),
        "low": float(np.percentile(samples, 2.5)),
        "high": float(np.percentile(samples, 97.5)),
    }


def load_step(run, step):
    directory = Path(run) / f"validation_{step:06d}"
    data = np.load(directory / "embeddings.npz", allow_pickle=False)
    embeddings = data["embeddings"]
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return {
        "z": embeddings,
        "identity": data["identities"].astype(str),
        "image": data["image_ids"].astype(str),
        "per_identity": {r["identity"]: r for r in rows(directory / "per_identity.csv")},
        "ce": rows(directory / "classification_loss_per_query.csv"),
    }


def macro_ap(z, identities, keep):
    """Macro identity mAP over queries in `keep`, against the full leave-one-out gallery."""
    similarity = z @ z.T
    np.fill_diagonal(similarity, -np.inf)
    scores = {}
    for i, identity in enumerate(identities):
        if identity not in keep:
            continue
        order = np.argsort(-similarity[i], kind="stable")[:-1]
        relevant = identities[order] == identity
        ranks = np.flatnonzero(relevant) + 1
        ap = np.mean(np.arange(1, len(ranks) + 1) / ranks)
        scores.setdefault(identity, []).append(ap)
    return float(np.mean([np.mean(v) for v in scores.values()]))


def geometry(state, retained):
    z, identity = state["z"], state["identity"]
    mask = np.isin(identity, list(retained))
    z = z[mask]
    identity = identity[mask]
    centroids = np.stack([z[identity == i].mean(0) for i in sorted(set(identity))])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    off = centroids @ centroids.T
    off = off[~np.eye(len(off), dtype=bool)]
    singular = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    return {
        "between_identity_centroid_cosine": float(off.mean()),
        "mean_embedding_norm": float(np.linalg.norm(z.mean(0))),
        "top_component_variance_share": float(singular[0] / singular.sum()),
    }


def dose_slopes(data, pick):
    """Identity fixed-effect slopes of AP gain and embedding drift per extra selected image."""
    x = np.concatenate([data[i][:, 0] - data[i][:, 0].mean() for i in pick])
    ap = np.concatenate([data[i][:, 1] - data[i][:, 1].mean() for i in pick])
    drift = np.concatenate([data[i][:, 2] - data[i][:, 2].mean() for i in pick])
    denominator = float(x @ x)
    return float(x @ ap) / denominator, float(x @ drift) / denominator


def main():
    config = {"classification": "phase5_preflight_validation_diagnostic", "test_allowed": False}
    with Run("phase5_preflight", config, "contribution_pilot") as run:
        endpoints = rows(ANALYSIS / "all_validation_endpoints.csv")
        groups = {r["identity"]: r["group"] for r in rows(BUNDLE / "groups.csv")}
        counts = {"high": 16, "medium": 8, "low": 4}
        train = {r["image_id"]: r for r in rows(BUNDLE / "train_imbalanced.csv")}
        labels = json.loads((ORIGINAL_RUN / "identity_to_label.json").read_text(encoding="utf-8"))
        original = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        head = F.normalize(original["model"]["classifier.weight"].float(), dim=1).numpy()
        model = build_model(original["config"], initialize=False)
        spec = original["config"]

        forget_rows, identity_rows, correlation_rows, geometry_rows = [], [], [], []
        dose_rows, centered_rows = [], []
        damage_by_request = {}
        for request in REQUESTS:
            cell = [r for r in endpoints if r["request_id"] == request]
            no_repair = next(r for r in cell if r["method"] == "no_repair")["run"]
            no_repair = ROOT / no_repair
            pilot = next(p for p in PILOTS.iterdir() if f"{request}_shared20" in p.name)
            target = next(
                r["identity"]
                for r in rows(no_repair / "validation_000500/per_identity.csv")
                if r["identity"]
                in json.loads((no_repair / "resolved_config.json").read_text(encoding="utf-8"))[
                    "request"
                ]["forgotten_identities"]
            )
            base = load_step(pilot, 0)
            states = {step: load_step(no_repair, step) for step in STEPS}

            updates = rows(no_repair / "tables/updates.csv")
            losses = np.array([float(r["forget_loss"]) for r in updates])
            steps = np.array([int(r["step"]) for r in updates])
            zero = steps[losses == 0.0]
            n = counts[groups[target]]
            forget_rows.append(
                {
                    "request": request,
                    "forget_images": n,
                    "margin": 0.2,
                    "simplex_mean_cosine_floor": -1 / (n - 1),
                    "hinge_can_reach_zero": -1 / (n - 1) <= -0.2,
                    "first_logged_step_zero_loss": int(zero[0]) if len(zero) else None,
                    "logged_steps_zero_loss": len(zero),
                    "logged_steps": len(steps),
                    "last20_forget_loss": float(losses[-20:].mean()),
                    "last20_gradient_norm": float(
                        np.mean([float(r["gradient_norm"]) for r in updates[-20:]])
                    ),
                    **{
                        f"forgotten_map_step{step}": float(states[step]["per_identity"][target]["map"])
                        for step in STEPS
                    },
                    "forgotten_map_step0": float(base["per_identity"][target]["map"]),
                }
            )

            retained = [i for i in base["per_identity"] if i != target]
            head_target = head[labels[target]]
            z0 = base["z"]
            ids0 = base["identity"]
            centroid = {i: z0[ids0 == i].mean(0) for i in base["per_identity"]}
            centroid = {i: v / np.linalg.norm(v) for i, v in centroid.items()}

            uniform = next(
                r["run"]
                for r in cell
                if r["method"] == "uniform"
                and r["budget_multiple"] == "3"
                and r["protocol"] == "shared_pilot"
                and float(r["gamma"]) == SELECTED_GAMMA[request]
            )
            selection = json.loads((ROOT / uniform / "selection.json").read_text(encoding="utf-8"))
            drift_probe = {
                r["identity"]: float(r["normalized_embedding_damage"])
                for r in rows(ROOT / uniform / "tables/probes.csv")
            }

            # The proposed proxy: frozen-head CE of one TRAINING probe, before and after the pilot.
            pilot_state = torch.load(pilot / "checkpoints/pilot.pt", map_location="cpu", weights_only=False)
            probe_ce = {}
            for name, state in (("before", original["model"]), ("after", pilot_state["model"])):
                model.load_state_dict(state, strict=True)
                model.eval()
                with torch.inference_mode():
                    for identity, image_id in selection["probes"].items():
                        record = train[image_id]
                        with Image.open(IMAGE_ROOT / record["relative_path"]) as image:
                            tensor = preprocess_image(image, spec["preprocessing"], flip=False)
                        z = model(tensor.unsqueeze(0))
                        logits = model.classifier(z, None).float()
                        loss = F.cross_entropy(logits, torch.tensor([labels[identity]]))
                        probe_ce.setdefault(identity, {})[name] = float(loss)

            ce0 = {}
            for record in base["ce"]:
                ce0.setdefault(record["identity"], []).append(float(record["head_ce"]))
            ce20 = {}
            for record in states[20]["ce"]:
                ce20.setdefault(record["identity"], []).append(float(record["head_ce"]))

            table = []
            for identity in retained:
                ap0 = float(base["per_identity"][identity]["map"])
                mask = ids0 == identity
                table.append(
                    {
                        "request": request,
                        "identity": identity,
                        "group": groups[identity],
                        "n": counts[groups[identity]],
                        "ap0": ap0,
                        "damage_500": ap0 - float(states[500]["per_identity"][identity]["map"]),
                        "damage_20": ap0 - float(states[20]["per_identity"][identity]["map"]),
                        "head_cos_target": float(head[labels[identity]] @ head_target),
                        "val_centroid_cos_target": float(centroid[identity] @ centroid[target]),
                        "probe_ce_before": probe_ce[identity]["before"],
                        "probe_ce_after": probe_ce[identity]["after"],
                        "probe_ce_damage_signed": probe_ce[identity]["after"]
                        - probe_ce[identity]["before"],
                        "probe_embedding_drift": drift_probe[identity],
                        "val_ce_delta_20": float(np.mean(ce20[identity]) - np.mean(ce0[identity])),
                        "val_drift_20": float(
                            np.mean(1 - np.sum(z0[mask] * states[20]["z"][mask], axis=1))
                        ),
                        "val_drift_500": float(
                            np.mean(1 - np.sum(z0[mask] * states[500]["z"][mask], axis=1))
                        ),
                    }
                )
            identity_rows.extend(table)
            damage_by_request[request] = {r["identity"]: r["damage_500"] for r in table}

            predictors = (
                "n",
                "ap0",
                "head_cos_target",
                "val_centroid_cos_target",
                "probe_ce_before",
                "probe_ce_damage_signed",
                "probe_embedding_drift",
                "val_ce_delta_20",
                "val_drift_20",
                "damage_20",
            )
            for outcome in ("damage_500", "val_drift_500"):
                for scope in ("all", "high", "medium", "low"):
                    subset = [r for r in table if scope == "all" or r["group"] == scope]
                    for predictor in predictors:
                        if predictor == "n" and scope != "all":
                            continue
                        result = spearman_ci(
                            [r[predictor] for r in subset], [r[outcome] for r in subset]
                        )
                        correlation_rows.append(
                            {"request": request, "outcome": outcome, "scope": scope, "predictor": predictor, **result}
                        )
            clamped = sum(r["probe_ce_damage_signed"] <= 0 for r in table)
            print(request, "probes with non-positive CE damage", clamped, "of", len(table))

            uniform_500 = load_step(ROOT / uniform, 500)
            full = set(base["per_identity"])
            for name, state in (("original", base), ("no_repair_500", states[500]), ("uniform_500", uniform_500)):
                row = {"request": request, "state": name, **geometry(state, retained)}
                row["retained_map"] = macro_ap(state["z"], state["identity"], set(retained))
                row["forgotten_map"] = macro_ap(state["z"], state["identity"], {target})
                centered = state["z"] - state["z"].mean(0, keepdims=True)
                centered /= np.linalg.norm(centered, axis=1, keepdims=True)
                row["retained_map_gallery_centered"] = macro_ap(centered, state["identity"], set(retained))
                row["forgotten_map_gallery_centered"] = macro_ap(centered, state["identity"], {target})
                geometry_rows.append(row)
            assert full == set(base["per_identity"])

            # False positives: how often are the forgotten images responsible for retained AP loss?
            state = states[500]
            similarity = state["z"] @ state["z"].T
            np.fill_diagonal(similarity, -np.inf)
            leaked, examined = 0, 0
            for i, identity in enumerate(state["identity"]):
                if identity == target:
                    continue
                order = np.argsort(-similarity[i], kind="stable")[:-1]
                negatives = order[state["identity"][order] != identity][:3]
                leaked += int(np.sum(state["identity"][negatives] == target))
                examined += 3
            centered_rows.append(
                {
                    "request": request,
                    "share_of_top3_false_positives_from_target": leaked / examined,
                    "chance_share": 4 / 396,
                }
            )

            # Dose-response: same identity across policies and budgets, identity fixed effects.
            nr = states[500]
            contrast = {}
            for record in cell:
                if record["method"] not in {"random", "uniform", "count_only"}:
                    continue
                if record["protocol"] != "shared_pilot":
                    continue
                if float(record["gamma"]) != SELECTED_GAMMA[request]:
                    continue
                path = ROOT / record["run"]
                allocation = {r["identity"]: int(r["selected_images"]) for r in rows(path / "tables/allocations.csv")}
                end = load_step(path, 500)
                for identity in retained:
                    mask = end["identity"] == identity
                    contrast.setdefault(identity, []).append(
                        (
                            allocation[identity],
                            float(end["per_identity"][identity]["map"])
                            - float(nr["per_identity"][identity]["map"]),
                            float(np.mean(1 - np.sum(z0[mask] * end["z"][mask], axis=1))),
                        )
                    )
            data = {i: np.array(v, float) for i, v in contrast.items() if np.ptp(np.array(v)[:, 0]) > 0}
            ids = sorted(data)

            if ids:
                rng = np.random.default_rng(1)
                boots = np.array(
                    [
                        dose_slopes(data, [ids[j] for j in rng.integers(0, len(ids), len(ids))])
                        for _ in range(RESAMPLES)
                    ]
                )
                point = dose_slopes(data, ids)
                dose_rows.append(
                    {
                        "request": request,
                        "gamma": SELECTED_GAMMA[request],
                        "identities_with_varying_allocation": len(ids),
                        "ap_gain_per_extra_image": point[0],
                        "ap_low": float(np.percentile(boots[:, 0], 2.5)),
                        "ap_high": float(np.percentile(boots[:, 0], 97.5)),
                        "drift_change_per_extra_image": point[1],
                        "drift_low": float(np.percentile(boots[:, 1], 2.5)),
                        "drift_high": float(np.percentile(boots[:, 1], 97.5)),
                    }
                )

        # Is damage a repeatable property of identities or specific to the forgotten target?
        cross_rows = []
        names = list(damage_by_request)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                common = sorted(set(damage_by_request[a]) & set(damage_by_request[b]))
                cross_rows.append(
                    {
                        "left": a,
                        "right": b,
                        **spearman_ci(
                            [damage_by_request[a][c] for c in common],
                            [damage_by_request[b][c] for c in common],
                        ),
                    }
                )

        concentration_rows = []
        for request in REQUESTS:
            values = sorted((r["damage_500"] for r in identity_rows if r["request"] == request), reverse=True)
            positive = [v for v in values if v > 0]
            concentration_rows.append(
                {
                    "request": request,
                    "identities_damaged": len(positive),
                    "identities_improved_or_unchanged": len(values) - len(positive),
                    "share_of_positive_damage_top10": sum(positive[:10]) / sum(positive),
                    "mean_net_damage": float(np.mean(values)),
                }
            )

        group_rows = []
        for request in REQUESTS:
            for group in ("high", "medium", "low"):
                subset = [r for r in identity_rows if r["request"] == request and r["group"] == group]
                rng = np.random.default_rng(2)
                values = np.array([r["damage_500"] for r in subset])
                boots = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(RESAMPLES)]
                group_rows.append(
                    {
                        "request": request,
                        "group": group,
                        "identities": len(subset),
                        "mean_ap0": float(np.mean([r["ap0"] for r in subset])),
                        "mean_damage_500": float(values.mean()),
                        "low": float(np.percentile(boots, 2.5)),
                        "high": float(np.percentile(boots, 97.5)),
                        "mean_probe_ce_damage": float(np.mean([r["probe_ce_damage_signed"] for r in subset])),
                    }
                )

        tables = run.path / "tables"
        save(tables / "forget_saturation.csv", forget_rows)
        save(tables / "per_identity_diagnostics.csv", identity_rows)
        save(tables / "damage_correlations.csv", correlation_rows)
        save(tables / "embedding_geometry.csv", geometry_rows)
        save(tables / "false_positive_source.csv", centered_rows)
        save(tables / "allocation_dose_response.csv", dose_rows)
        save(tables / "cross_request_damage.csv", cross_rows)
        save(tables / "damage_concentration.csv", concentration_rows)
        save(tables / "group_damage.csv", group_rows)
        write_json(
            run.path / "summary.json",
            {
                "source_phase4_analysis": str(ANALYSIS.parent.relative_to(ROOT)),
                "original_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
                "bootstrap_unit": "retained identity within one request; 2000 resamples",
                "test_artifacts_read": False,
                "not_a_contribution_result": True,
                "training_image_reads": "one existing probe per retained identity, per request",
            },
        )
        print("Saved", run.path)


if __name__ == "__main__":
    main()
