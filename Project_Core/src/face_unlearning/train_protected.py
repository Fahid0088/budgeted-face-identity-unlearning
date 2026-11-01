"""Protected HardDisp baseline CLI. Validation only; strict retained-image union budget."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .artifacts import Run, file_sha256, write_json
from .data_protocol import csv_bytes, derived_seed, read_csv
from .losses import dispersion_loss
from .paths import ROOT
from .protected_support import (
    BASELINES,
    BudgetDataset,
    LuClassPolicy,
    frozen_hash,
    make_ledger,
    select_baseline,
    squared_distances,
    state_hash,
)
from .training_backend import synchronize
from .training_data import identity_mapping
from .training_state import capture_rng, config_hash, cpu_tree, restore_rng
from .unlearn_base import read_json, setup_model, verify_inputs
from .unlearning_data import (
    CachedDataset,
    augmented_batch,
    composition,
    positive_indices,
    random_indices,
)
from .unlearning_eval import evaluate


def context(config, request_id):
    if read_json(ROOT / "Project_Guides/phase03_gate.json")["next_phase"] != 4:
        raise ValueError("Phase3 prerequisite not passed")
    bundle, hashes = verify_inputs(config)
    request = next(r for r in read_json(bundle / "requests.json") if r["request_id"] == request_id)
    original = torch.load(
        ROOT / config["original_checkpoint"], map_location="cpu", weights_only=False
    )
    if original["split_sha256"] != config["split_sha256"]:
        raise ValueError("Checkpoint/split mismatch")
    seed = derived_seed(config["unlearning_seed"], request_id)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
    train = read_csv(bundle / "train_imbalanced.csv")
    forgotten = set(request["forgotten_identities"])
    frows = [r for r in train if r["identity"] in forgotten]
    rrows = [r for r in train if r["identity"] not in forgotten]
    shared = {
        "image_root": ROOT / config["image_root"],
        "identity_to_label": identity_mapping(bundle),
        "preprocessing": original["config"]["preprocessing"],
        "training": False,
    }
    return bundle, hashes, request, original, seed, groups, forgotten, frows, rrows, shared


def optimizer_for(model, config):
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["lr"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"], init_scale=1024.0)
    return opt, scaler


def update(
    model,
    opt,
    scaler,
    images,
    labels,
    ids,
    config,
    retain_images=None,
    targets=None,
    policy=None,
    retain_identities=None,
    seed=0,
    step=0,
):
    model.eval()
    opt.zero_grad(set_to_none=True)
    synchronize("cuda")
    start = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config["amp"]):
        forget = dispersion_loss(model(images), labels, config["dispersion_margin"], True, ids)
        if retain_images is not None:
            errors = squared_distances(model(retain_images), targets)
            weights = (
                torch.ones_like(errors)
                if policy is None
                else policy.update_and_weights(errors, retain_identities, seed, step)
            )
            retain = (weights * errors).mean()
        else:
            retain = forget.detach() * 0
            weights = None
        loss = forget + config.get("gamma", 0.0) * retain
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite protected objective")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    old = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    if scaler.get_scale() < old:
        raise FloatingPointError("Skipped AMP update")
    synchronize("cuda")
    return {
        "loss": float(loss.detach()),
        "forget_loss": float(forget.detach()),
        "retain_loss": float(retain.detach()),
        "gradient_norm": float(norm),
        "scaler": scaler.get_scale(),
        "update_seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }, None if weights is None else weights.detach().cpu().tolist()


def pilot_key(config, request):
    return config_hash(
        {
            k: config[k]
            for k in [
                "original_sha256",
                "split_sha256",
                "unlearning_seed",
                "lr",
                "momentum",
                "weight_decay",
                "amp",
                "dispersion_margin",
                "forget_batch_size",
                "pilot_steps",
            ]
        }
        | {"request": request}
    )


def prepare_pilot(config, request_id):
    key = pilot_key(config, request_id)
    for path in (ROOT / "Runs/budget_pilot").glob("*/summary.json"):
        s = read_json(path)
        if (
            s["pilot_key"] == key
            and read_json(path.parent / "metadata.json")["status"] == "completed"
        ):
            if file_sha256(ROOT / s["checkpoint"]) != s["checkpoint_sha256"]:
                raise ValueError("Pilot modified")
            return path.parent
    bundle, hashes, _request, original, seed, groups, forgotten, frows, _, shared = context(
        config, request_id
    )
    with Run(
        f"{request_id}_shared20",
        {"classification": "protected_adaptation_shared_pilot", "pilot_key": key, "config": config},
        "budget_pilot",
    ) as run:
        write_json(run.path / "resolved_config.json", config)
        write_json(
            run.path / "input_hashes.json",
            {
                "original": config["original_sha256"],
                "manifest_files": hashes["files"],
                "pilot_key": key,
            },
        )
        model = setup_model(original, "cuda", "HardDisp")
        initial = frozen_hash(model)
        opt, scaler = optimizer_for(model, config)
        forget = CachedDataset(frows, **shared)
        validation = CachedDataset(read_csv(bundle / "validation.csv"), **shared)
        evaluate(
            model, validation, groups, original["config"], run.path / "validation_000000", forgotten
        )
        torch.cuda.reset_peak_memory_stats()
        records = []
        with (run.path / "batches.jsonl").open("x", encoding="utf-8") as stream:
            for step in range(1, config["pilot_steps"] + 1):
                idx = positive_indices(frows, config["forget_batch_size"], seed, step)
                x, y, ids, views = augmented_batch(forget, idx, seed, step, "cuda")
                stats, _ = update(model, opt, scaler, x, y, ids, config)
                run.metric(step, event="shared_unprotected_update", **stats)
                records.append({"step": step, **stats})
                stream.write(
                    json.dumps(
                        {
                            "step": step,
                            "forget_image_ids": ids,
                            "view_ids": views,
                            **composition(frows, idx),
                        }
                    )
                    + "\n"
                )
        if frozen_hash(model) != initial:
            raise AssertionError("Frozen head/BN changed")
        evaluate(
            model,
            validation,
            groups,
            original["config"],
            run.path / "validation_000020",
            forgotten,
            run.path / "validation_000000",
        )
        path = run.path / "checkpoints/pilot.pt"
        payload = {
            "model": cpu_tree(model.state_dict()),
            "optimizer": cpu_tree(opt.state_dict()),
            "scaler": cpu_tree(scaler.state_dict()),
            "rng": capture_rng(),
            "step": config["pilot_steps"],
            "pilot_key": key,
            "seed": seed,
            "config": config,
            "frozen_hash": initial,
            "original_sha256": config["original_sha256"],
            "model_state_sha256": state_hash(model.state_dict()),
        }
        with path.open("xb") as out:
            torch.save(payload, out)
        write_json(
            run.path / "summary.json",
            {
                "pilot_key": key,
                "request_id": request_id,
                "checkpoint": str(path.relative_to(ROOT)),
                "checkpoint_sha256": file_sha256(path),
                "model_state_sha256": payload["model_state_sha256"],
                "updates": config["pilot_steps"],
                "retained_training_access": 0,
                "update_seconds": sum(r["update_seconds"] for r in records),
                "frozen_hash": initial,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            },
        )
        return run.path


def cache_original_targets(model, original, dataset, batch_size, config, output):
    # Reuse the SAME GPU model object; only CPU pilot/reference states coexist.
    model.load_state_dict(original["model"], strict=True)
    model.eval()
    original_state = state_hash(original["model"])
    if state_hash(model.state_dict()) != original_state:
        raise AssertionError("Target teacher is not exact ORIGINAL")
    synchronize("cuda")
    start = time.perf_counter()
    targets = []
    dataset.purpose = "original_target_cache"
    with torch.inference_mode():
        for offset in range(0, len(dataset), batch_size):
            samples = [dataset[i][0] for i in range(offset, min(len(dataset), offset + batch_size))]
            x = torch.stack(samples).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config["amp"]):
                a = model(x).float().cpu()
                b = model(x.flip(-1)).float().cpu()
            targets.append(torch.stack([a, b], dim=1))
    synchronize("cuda")
    z = torch.cat(targets)
    with (output / "targets.pt").open("xb") as stream:
        torch.save(z, stream)
    seconds = time.perf_counter() - start
    provenance = {
        "source_checkpoint_sha256": config["original_sha256"],
        "source_model_state_sha256": original_state,
        "target_cache_sha256": file_sha256(output / "targets.pt"),
        "image_ids": [r["image_id"] for r in dataset.rows],
        "views": ["canonical", "horizontal_flip"],
        "target_shape": list(z.shape),
        "target_forward_views": 2 * len(z),
        "cache_seconds": seconds,
        "large_gpu_model_instances": 1,
        "post_pilot_targets_used": False,
    }
    write_json(output / "target_provenance.json", provenance)
    return z, provenance


def run_baseline(config, request_id, method, multiple, gamma, protocol):
    if method not in BASELINES or protocol not in ("shared_pilot", "no_pilot"):
        raise ValueError("Unknown method/protocol")
    if protocol == "no_pilot" and method != "uniform":
        raise ValueError("Operational control is uniform only")
    pilot_path = prepare_pilot(config, request_id) if protocol == "shared_pilot" else None
    bundle, hashes, request, original, seed, groups, forgotten, frows, rrows, shared = context(
        config, request_id
    )
    selection_seed = derived_seed(config["selection_seed"], request_id)
    selection = select_baseline(rrows, multiple, method, selection_seed)
    selected_ids = {i for values in selection["selected"].values() for i in values}
    selected_rows = sorted(
        (r for r in rrows if r["image_id"] in selected_ids), key=lambda r: r["image_id"]
    )
    ledger = make_ledger(rrows, selection["budget"])
    resolved = {
        **config,
        "classification": "protected_adaptation",
        "request": request,
        "method": method,
        "budget_multiple": multiple,
        "gamma": gamma,
        "protocol": protocol,
        "selection_seed_derived": selection_seed,
        "pilot_run": None if pilot_path is None else str(pilot_path.relative_to(ROOT)),
        "original_model_config": original["config"],
    }
    with Run(
        f"{config['stage']}_{request_id}_{method}_B{multiple}_g{gamma}_{protocol}",
        resolved,
        "budget_baselines",
    ) as run:
        write_json(run.path / "resolved_config.json", resolved)
        write_json(run.path / "selection.json", selection)
        write_json(
            run.path / "input_hashes.json",
            {
                "config_sha256": config_hash(config),
                "original": config["original_sha256"],
                "split": config["split_sha256"],
                "manifest_files": hashes["files"],
                "request_registry_seed": request["request_seed"],
                "lu_source_sha256": config["lu_source_sha256"],
                "seed": seed,
            },
        )
        if selected_rows:
            (run.path / "selected_train_manifest.csv").write_bytes(
                csv_bytes(selected_rows, list(selected_rows[0]))
            )
        model = setup_model(original, "cuda", "HardDisp")
        initial = frozen_hash(model)
        opt, scaler = optimizer_for(model, config)
        pilot = (
            None
            if pilot_path is None
            else torch.load(
                pilot_path / "checkpoints/pilot.pt", map_location="cpu", weights_only=False
            )
        )
        start_step = 0 if protocol == "no_pilot" else config["pilot_steps"]
        stage_start = time.perf_counter()
        if start_step:
            model.load_state_dict(pilot["model"], strict=True)
            opt.load_state_dict(pilot["optimizer"])
            scaler.load_state_dict(pilot["scaler"])
            restore_rng(pilot["rng"])
        # Pilot checkpoint is already saved by prepare_pilot before this target-cache switch.
        preserve = BudgetDataset(selected_rows, ledger, **shared) if selected_rows else None
        target_provenance = None
        targets = None
        switch_seconds = 0.0
        if preserve is not None:
            targets, target_provenance = cache_original_targets(
                model, original, preserve, config["retain_batch_size"], config, run.path
            )
            if start_step:
                model.load_state_dict(pilot["model"], strict=True)
                opt.load_state_dict(pilot["optimizer"])
                scaler.load_state_dict(pilot["scaler"])
                restore_rng(pilot["rng"])
                if state_hash(model.state_dict()) != pilot["model_state_sha256"]:
                    raise AssertionError("Pilot restore differs")
            else:
                model.load_state_dict(original["model"], strict=True)
            switch_seconds = time.perf_counter() - stage_start
        if frozen_hash(model) != initial:
            raise AssertionError("Cache switch changed frozen state")
        forget = CachedDataset(frows, **shared)
        validation = CachedDataset(read_csv(bundle / "validation.csv"), **shared)
        original_baseline = (
            run.path / "validation_000000"
            if pilot_path is None
            else pilot_path / "validation_000000"
        )
        trajectories = []
        updates = []
        evaluations = 0.0

        def evaluate_step(step):
            nonlocal evaluations
            result, subset = evaluate(
                model,
                validation,
                groups,
                original["config"],
                run.path / f"validation_{step:06d}",
                forgotten,
                original_baseline,
            )
            evaluations += result["evaluation_seconds"]
            row = {
                "step": step,
                "method": method,
                "gamma": gamma,
                "budget": selection["budget"],
                "request_id": request_id,
                **{
                    f"{scope}_{key}": value
                    for scope in ("forgotten", "retained", "all")
                    for key, value in subset[scope].items()
                },
            }
            trajectories.append(row)
            run.metric(step, event="validation", **{k: v for k, v in row.items() if k != "step"})
            print(
                f"VAL {request_id} {method} B{multiple} g{gamma} step{step}: forgotten={row['forgotten_map']:.6f} retained={row['retained_map']:.6f}",
                flush=True,
            )

        evaluate_step(start_step)
        # Baseline probes measure the shared-pilot effect but NEVER influence allocation here.
        if preserve is not None and selection["probes"]:
            preserve.purpose = "shared_probe_diagnostic"
            id_to_index = {r["image_id"]: i for i, r in enumerate(selected_rows)}
            probe_rows = []
            with torch.inference_mode():
                for identity, image_id in sorted(selection["probes"].items()):
                    index = id_to_index[image_id]
                    image = preserve[index][0].unsqueeze(0).to("cuda")
                    with torch.autocast(
                        device_type="cuda", dtype=torch.float16, enabled=config["amp"]
                    ):
                        error = squared_distances(
                            model(image), targets[index, 0].unsqueeze(0).to("cuda")
                        )
                    probe_rows.append(
                        {
                            "identity": identity,
                            "image_id": image_id,
                            "normalized_embedding_damage": float(error),
                            "used_for_allocation": False,
                        }
                    )
            (run.path / "tables/probes.csv").write_bytes(csv_bytes(probe_rows, list(probe_rows[0])))
        policy = (
            LuClassPolicy(selection["selected"], config["policy_lr"], config["policy_temperature"])
            if method == "lu_weighted"
            else None
        )
        sample_seed = derived_seed(config["retained_sampling_seed"], request_id)
        local_config = {**config, "gamma": gamma}
        torch.cuda.reset_peak_memory_stats()
        data_seconds = 0.0
        with (run.path / "batches.jsonl").open("x", encoding="utf-8") as batchlog:
            for step in range(start_step + 1, config["total_steps"] + 1):
                synchronize("cuda")
                started = time.perf_counter()
                indices = positive_indices(frows, config["forget_batch_size"], seed, step)
                x, y, ids, views = augmented_batch(forget, indices, seed, step, "cuda")
                retained_x = selected_targets = None
                rids = []
                rviews = []
                ridentities = []
                if preserve is not None:
                    preserve.purpose = "protected_update"
                    ridx = random_indices(
                        selected_rows, config["retain_batch_size"], sample_seed, step
                    )
                    retained_x, _, rids, rviews = augmented_batch(
                        preserve, ridx, seed, step, "cuda"
                    )
                    flips = [int(v.endswith("flip1")) for v in rviews]
                    selected_targets = targets[torch.tensor(ridx), torch.tensor(flips)].to("cuda")
                    ridentities = [selected_rows[i]["identity"] for i in ridx]
                synchronize("cuda")
                data = time.perf_counter() - started
                data_seconds += data
                stats, weights = update(
                    model,
                    opt,
                    scaler,
                    x,
                    y,
                    ids,
                    local_config,
                    retained_x,
                    selected_targets,
                    policy,
                    ridentities,
                    seed,
                    step,
                )
                updates.append({"step": step, "data_seconds": data, **stats})
                run.metric(step, event="update", data_seconds=data, **stats)
                batchlog.write(
                    json.dumps(
                        {
                            "step": step,
                            "forget_image_ids": ids,
                            "forget_view_ids": views,
                            "retain_image_ids": rids,
                            "retain_view_ids": rviews,
                            "retain_identities": ridentities,
                            "retention_weights": weights,
                            "ledger_union": len(ledger.seen),
                            **composition(frows, indices),
                        }
                    )
                    + "\n"
                )
                if step in config["evaluate_steps"] or step == config["total_steps"]:
                    if frozen_hash(model) != initial:
                        raise AssertionError("Frozen head or BN buffers modified")
                    evaluate_step(step)
        if preserve is not None and len(ledger.seen) != selection["budget"]:
            raise AssertionError("Exact budget cardinality not consumed")
        if frozen_hash(model) != initial:
            raise AssertionError("Frozen parameter hash changed")
        checkpoint = run.path / "checkpoints/final.pt"
        # Endpoint-only to fit disk; the shared pilot retains complete optimizer/scaler/RNG state.
        final = {
            "model": cpu_tree(model.state_dict()),
            "config": resolved,
            "original_sha256": config["original_sha256"],
            "split_sha256": config["split_sha256"],
            "step": config["total_steps"],
            "rng": capture_rng(),
            "optimizer_state_saved": False,
            "checkpoint_scope": "immutable final endpoint; rerun deterministically from shared full pilot to resume",
            "policy_alpha": None if policy is None else policy.alpha.detach(),
            "frozen_hash": initial,
        }
        with checkpoint.open("xb") as stream:
            torch.save(final, stream)
        reload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state_hash(reload["model"]) != state_hash(model.state_dict()):
            raise AssertionError("CPU endpoint reload differs")
        model.load_state_dict(reload["model"], strict=True)
        write_json(
            run.path / "access_ledger.json",
            {
                "budget": ledger.budget,
                "seen": sorted(ledger.seen),
                "events": ledger.events,
                "all_reads_guarded_before_verification": True,
                "evaluation_access_separate": True,
            },
        )
        exposure = []
        if preserve is not None:
            for (image_id, purpose), n in sorted(preserve.exposure_counts.items()):
                row = selected_rows[
                    next(i for i, r in enumerate(selected_rows) if r["image_id"] == image_id)
                ]
                exposure.append(
                    {
                        "image_id": image_id,
                        "identity": row["identity"],
                        "group": row["group"],
                        "purpose": purpose,
                        "tensor_accesses": n,
                    }
                )
            (run.path / "tables/retained_exposures.csv").write_bytes(
                csv_bytes(exposure, list(exposure[0]))
            )
        allocation = []
        for identity, images in sorted(selection["selected"].items()):
            group = groups[identity]
            n = sum(r["identity"] == identity for r in rrows)
            allocation.append(
                {
                    "identity": identity,
                    "group": group,
                    "eligible_train_images": n,
                    "selected_images": len(images),
                    "implicit_image_uniform_identity_probability": len(images) / len(selected_rows),
                    "policy_expected_weight": 1.0
                    if policy is None
                    else policy.expectation_weights()[policy.mapping[identity]],
                }
            )
        if allocation:
            (run.path / "tables/allocations.csv").write_bytes(
                csv_bytes(allocation, list(allocation[0]))
            )
        (run.path / "tables/trajectory.csv").write_bytes(
            csv_bytes(trajectories, list(trajectories[0]))
        )
        (run.path / "tables/updates.csv").write_bytes(csv_bytes(updates, list(updates[0])))
        summary = {
            "classification": "protected_adaptation",
            "stage": config["stage"],
            "method": method,
            "protocol": protocol,
            "request_id": request_id,
            "budget_multiple": multiple,
            "gamma": gamma,
            "actual_unique_retained_access": len(ledger.seen),
            "budget": ledger.budget,
            "selected_ids": sorted(selected_ids),
            "config_sha256": config_hash(config),
            "original_sha256": config["original_sha256"],
            "pilot_key": None if pilot is None else pilot["pilot_key"],
            "charged_total_updates": config["total_steps"],
            "charged_shared_pilot_updates": start_step,
            "actual_post_pilot_updates": len(updates),
            "pilot_model_state_sha256": None if pilot is None else pilot["model_state_sha256"],
            "original_targets": target_provenance,
            "frozen_hash_initial": initial,
            "frozen_hash_final": frozen_hash(model),
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": file_sha256(checkpoint),
            "checkpoint_reload_exact": True,
            "training_complete": True,
            "test_used": False,
            "update_seconds": sum(u["update_seconds"] for u in updates),
            "data_seconds": data_seconds,
            "cache_switch_seconds": switch_seconds,
            "evaluation_seconds": evaluations,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "validation": trajectories[-1],
            "forget_access": forget.profile(),
            "evaluation_access": validation.profile(),
            "retained_cache_profile": None if preserve is None else preserve.profile(),
            "shared_pilot_summary": None
            if pilot_path is None
            else str((pilot_path / "summary.json").relative_to(ROOT)),
        }
        write_json(run.path / "summary.json", summary)
        print("COMPLETE", run.path, flush=True)
        return run.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--method", choices=BASELINES, default="uniform")
    parser.add_argument("--budget-multiple", type=int, choices=[2, 3, 4], default=3)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--protocol", choices=["shared_pilot", "no_pilot"], default="shared_pilot")
    parser.add_argument("--prepare-pilot", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.gamma < 0:
        parser.error("gamma must be nonnegative")
    if args.prepare_pilot:
        prepare_pilot(config, args.request)
    else:
        run_baseline(
            config, args.request, args.method, args.budget_multiple, args.gamma, args.protocol
        )


if __name__ == "__main__":
    main()
