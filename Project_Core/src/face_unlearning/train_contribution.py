"""Phase5 contribution CLI. Validation only, development cells only, strict access ledgers."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .artifacts import Run, file_sha256, write_json
from .budget import select_retained
from .contribution import (
    SCORED_METHODS,
    ProxyDataset,
    allocation_audit,
    assert_development,
    augment_view,
    forget_objective,
    make_proxy_ledger,
    margin_used,
    mean_preservation_loss,
    priority_weights,
    probe_scores,
    select_anchor_subset,
    select_proxy,
)
from .data_protocol import csv_bytes, derived_seed, read_csv
from .paths import ROOT
from .protected_support import (
    BudgetDataset,
    LuClassPolicy,
    frozen_hash,
    make_ledger,
    select_baseline,
    squared_distances,
    state_hash,
)
from .robust_eval import (
    embed_tensors,
    extended_metrics,
    extended_tensors,
    extra_queries,
    load_extended,
    robust_views,
)
from .train_protected import (
    cache_original_targets,
    context,
    optimizer_for,
    pilot_key,
    prepare_pilot,
)
from .training_backend import synchronize
from .training_data import preprocess_image
from .training_state import capture_rng, config_hash, cpu_tree, restore_rng
from .unlearn_base import read_json, setup_model
from .unlearning_data import (
    CachedDataset,
    augmented_batch,
    composition,
    positive_indices,
    random_indices,
)
from .unlearning_eval import evaluate

BASE_MARGIN = {"kind": "base", "m0": 0.2}


def entry_key(config, entry):
    return config_hash({"config": config, "entry": entry})


def contribution_update(
    model, opt, scaler, images, labels, ids, rule, gamma, loss_kind, config,
    retain_images=None, targets=None, policy=None, retain_identities=None, seed=0, step=0,
):  # fmt: skip
    model.eval()
    opt.zero_grad(set_to_none=True)
    synchronize("cuda")
    start = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config["amp"]):
        forget = forget_objective(model(images), labels, ids, rule)
        if retain_images is None:
            retain = forget.detach() * 0
            weights = None
        elif loss_kind == "mean":
            retain = mean_preservation_loss(model(retain_images), targets)
            weights = None
        else:
            errors = squared_distances(model(retain_images), targets)
            weights = (
                torch.ones_like(errors)
                if policy is None
                else policy.update_and_weights(errors, retain_identities, seed, step)
            )
            retain = (weights * errors).mean()
        loss = forget + gamma * retain
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite contribution objective")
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


def embed_rows(model, dataset, indices, config):
    outputs = []
    with torch.inference_mode():
        for offset in range(0, len(indices), 64):
            batch = indices[offset : offset + 64]
            x = torch.stack([dataset[i][0] for i in batch]).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config["amp"]):
                outputs.append(model(x).float())
    return torch.cat(outputs)


def compute_probe_scores(model, original, pilot, probe_set, probes, labels, frows_set, target, cfg):
    """One charged probe per identity, same frozen head, canonical view, model mode and AMP."""
    index = {r["image_id"]: i for i, r in enumerate(probe_set.rows)}
    identities = sorted(probes)
    order = [index[probes[i]] for i in identities]
    label_tensor = torch.tensor([labels[i] for i in identities], device="cuda")
    head = model.classifier.weight.detach()
    head = head / head.norm(dim=1, keepdim=True)

    def forward():
        z = embed_rows(model, probe_set, order, cfg)
        ce = torch.nn.functional.cross_entropy(
            model.classifier(z, None).float(), label_tensor, reduction="none"
        )
        return z, ce

    probe_set.purpose = "probe_score_before"
    model.load_state_dict(original["model"], strict=True)
    model.eval()
    z_before, ce_before = forward()
    target_z = embed_rows(model, frows_set, list(range(len(frows_set))), cfg).mean(0)
    target_z = target_z / target_z.norm()
    probe_set.purpose = "probe_score_after"
    model.load_state_dict(pilot["model"], strict=True)
    model.eval()
    z_after, ce_after = forward()
    drift = (z_after - z_before).square().sum(1)
    head_target = head[labels[target]]
    return probe_scores(
        dict(zip(identities, ce_before.tolist(), strict=True)),
        dict(zip(identities, ce_after.tolist(), strict=True)),
        dict(zip(identities, drift.tolist(), strict=True)),
        {i: float(head[labels[i]] @ head_target) for i in identities},
        dict(zip(identities, (z_before @ target_z).tolist(), strict=True)),
    )


def resolve_config(config, entry):
    resolved = {**config, **entry.get("overrides", {})}
    resolved["gamma"] = entry["gamma"]
    return resolved


def run_entry(config, entry):
    config = resolve_config(config, entry)
    protocol = entry["protocol"]
    rule = entry.get("margin", BASE_MARGIN)
    anchors = entry.get("anchors", {"source": "none"})
    gamma = entry["gamma"]
    request_id = entry["request_id"]
    evaluate_steps = entry.get("evaluate_steps", config["evaluate_steps"])
    if protocol not in ("shared_pilot", "no_pilot"):
        raise ValueError("Unknown protocol")
    if anchors["source"] == "none" and gamma != 0:
        raise ValueError("Gamma needs anchors")
    phase6 = None
    if entry.get("phase") == 6:  # Phase 6 only; Phase 5 entries take the unchanged path
        import sys

        from . import phase6

        phase6.install(entry, sys.modules[__name__])
    bundle, hashes, request, original, seed, groups, forgotten, frows, rrows, shared = context(
        config, request_id
    )
    if phase6 is not None:
        phase6.firewall(request, config, entry)
    else:
        assert_development(request, config["original_sha256"], entry)
    if config.get("test_allowed"):
        raise ValueError("Phase5 never uses test data")
    pilot_path = prepare_pilot(config, request_id) if protocol == "shared_pilot" else None
    # prepare_pilot and context both reseed; call context last so the process state matches Phase4.
    bundle, hashes, request, original, seed, groups, forgotten, frows, rrows, shared = context(
        config, request_id
    )
    pools = {}
    for row in rrows:
        pools.setdefault(row["identity"], []).append(row["image_id"])
    selection_seed = derived_seed(config["selection_seed"], request_id)
    selector = anchors.get("selector")
    ledger = proxy_ledger = None
    proxy_rows = selection = None
    selected_rows = []
    if anchors["source"] == "retained":
        if selector in SCORED_METHODS:
            budget = anchors["budget_multiple"] * len(pools)
            # Scores are computed below, then select_retained reuses the same probes.
            selection = select_retained(pools, budget, {}, method="uniform", seed=selection_seed)
        elif "budget" in anchors:
            selection = select_anchor_subset(rrows, anchors["budget"], selection_seed, selector)
        else:
            selection = select_baseline(
                rrows, anchors["budget_multiple"], selector, selection_seed
            )
    elif anchors["source"] == "proxy":
        pool = read_csv(ROOT / config["extended_bundle"] / "proxy_pool.csv")
        proxy_order = (
            phase6.proxy_seed(request_id)
            if anchors.get("proxy_draw") == "per_request"
            else derived_seed(45003, "proxy_order")
        )
        proxy_rows = select_proxy(pool, anchors["budget"], proxy_order)
        proxy_ledger = make_proxy_ledger(pool, anchors["budget"])
    elif anchors["source"] != "none":
        raise ValueError("Unknown anchor source")
    name = f"{entry['stage']}_{request_id}_{entry['arm']}_g{gamma}_{protocol}"
    resolved = {
        **config,
        "classification": "contribution_pilot",
        "entry": entry,
        "entry_key": entry_key(config, entry),
        "request": request,
        "pilot_run": None if pilot_path is None else str(pilot_path.relative_to(ROOT)),
        "selection_seed_derived": selection_seed,
        "original_model_config": original["config"],
    }
    with Run(name, resolved, "contribution_pilot") as run:
        write_json(run.path / "resolved_config.json", resolved)
        write_json(
            run.path / "input_hashes.json",
            {
                "entry_key": resolved["entry_key"],
                "original": config["original_sha256"],
                "split": config["split_sha256"],
                "manifest_files": hashes["files"],
                "extended_bundle_sha256": config["extended_bundle_sha256"],
                "seed": seed,
            },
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
        if pilot is not None and pilot["pilot_key"] != pilot_key(config, request_id):
            raise ValueError("Pilot key mismatch")
        start_step = 0 if protocol == "no_pilot" else config["pilot_steps"]

        def restore_start():
            if start_step:
                model.load_state_dict(pilot["model"], strict=True)
                opt.load_state_dict(pilot["optimizer"])
                scaler.load_state_dict(pilot["scaler"])
                restore_rng(pilot["rng"])
                if state_hash(model.state_dict()) != pilot["model_state_sha256"]:
                    raise AssertionError("Pilot restore differs")
            else:
                model.load_state_dict(original["model"], strict=True)

        restore_start()
        forget = CachedDataset(frows, **shared)
        target = min(forgotten)
        preserve = None
        targets = target_provenance = None
        score_table = audit_rows = None
        stage_start = time.perf_counter()
        if anchors["source"] == "retained":
            ledger = make_ledger(rrows, selection["budget"])
            if selector in SCORED_METHODS:
                probe_ids = set(selection["probes"].values())
                probe_rows = sorted(
                    (r for r in rrows if r["image_id"] in probe_ids), key=lambda r: r["image_id"]
                )
                probe_set = BudgetDataset(probe_rows, ledger, **shared)
                scored = compute_probe_scores(
                    model, original, pilot, probe_set, selection["probes"],
                    shared["identity_to_label"], forget, target, config,
                )  # fmt: skip
                score_kind, allocator = SCORED_METHODS[selector]
                values = {i: scored[i][score_kind] for i in scored}
                final = select_retained(
                    pools, selection["budget"], values, method=allocator, seed=selection_seed
                )
                if final["probes"] != selection["probes"]:
                    raise AssertionError("Probe set changed between scoring and allocation")
                effective = dict(values)
                if allocator == "shuffled_damage":
                    keys = sorted(pools, key=str)
                    shuffled = [values[k] for k in keys]
                    random.Random(selection_seed + 1000003).shuffle(shuffled)
                    effective = dict(zip(keys, shuffled, strict=True))
                audit_rows = allocation_audit(
                    pools,
                    final["probes"],
                    priority_weights(effective, pools, allocator),
                    final["selected"],
                    final["budget"],
                )
                score_table = [scored[i] for i in sorted(scored)]
                selection = {**final, "method": selector, "allocation_selector": allocator}
            selected_ids = {i for v in selection["selected"].values() for i in v}
            selected_rows = sorted(
                (r for r in rrows if r["image_id"] in selected_ids), key=lambda r: r["image_id"]
            )
            write_json(run.path / "selection.json", selection)
            (run.path / "selected_train_manifest.csv").write_bytes(
                csv_bytes(selected_rows, list(selected_rows[0]))
            )
            preserve = BudgetDataset(selected_rows, ledger, **shared)
        elif anchors["source"] == "proxy":
            selected_rows = proxy_rows
            write_json(
                run.path / "selection.json",
                {"method": "proxy", "budget": anchors["budget"], "retained_budget": 0},
            )
            (run.path / "selected_proxy_manifest.csv").write_bytes(
                csv_bytes(proxy_rows, list(proxy_rows[0]))
            )
            preserve = ProxyDataset(
                proxy_rows, proxy_ledger, ROOT / config["image_root"], shared["preprocessing"]
            )
        if preserve is not None:
            targets, target_provenance = cache_original_targets(
                model, original, preserve, config["retain_batch_size"], config, run.path
            )
        restore_start()
        switch_seconds = time.perf_counter() - stage_start
        if frozen_hash(model) != initial:
            raise AssertionError("Cache switch changed frozen state")
        validation = CachedDataset(read_csv(bundle / "validation.csv"), **shared)
        baseline = (
            run.path / "validation_000000"
            if pilot_path is None
            else pilot_path / "validation_000000"
        )
        trajectories, updates = [], []
        evaluations = 0.0

        def evaluate_step(step):
            nonlocal evaluations
            directory = run.path / f"validation_{step:06d}"
            result, subset = evaluate(
                model, validation, groups, original["config"], directory, forgotten,
                None if step == 0 else baseline,
            )  # fmt: skip
            views = robust_views(directory, baseline, forgotten, groups)
            evaluations += result["evaluation_seconds"]
            row = {
                "step": step,
                "arm": entry["arm"],
                "gamma": gamma,
                "request_id": request_id,
                **{
                    f"{scope}_{key}": value
                    for scope in ("forgotten", "retained", "all")
                    for key, value in subset[scope].items()
                },
                "centered_forgotten_map": views["centered"]["forgotten"]["map"],
                "centered_forgotten_rank1": views["centered"]["forgotten"]["rank1"],
                "centered_retained_map": views["centered"]["retained"]["map"],
                "centered_forgotten_compactness": views["centered"]["compactness"]["forgotten"],
                "cached_forgotten_map": views["cached_original_gallery"]["forgotten"]["map"],
                "cached_retained_map": views["cached_original_gallery"]["retained"]["map"],
            }
            trajectories.append(row)
            run.metric(step, event="validation", **{k: v for k, v in row.items() if k != "step"})
            print(
                f"VAL {request_id} {entry['arm']} g{gamma} step{step}: "
                f"forgotten={row['forgotten_map']:.6f} retained={row['retained_map']:.6f} "
                f"centered_forgotten={row['centered_forgotten_map']:.6f}",
                flush=True,
            )

        evaluate_step(start_step)
        policy = (
            LuClassPolicy(selection["selected"], config["policy_lr"], config["policy_temperature"])
            if selector == "lu_weighted"
            else None
        )
        sample_seed = derived_seed(config["retained_sampling_seed"], request_id)
        n_forget = len(frows)
        torch.cuda.reset_peak_memory_stats()
        data_seconds = 0.0
        with (run.path / "batches.jsonl").open("x", encoding="utf-8") as batchlog:
            for step in range(start_step + 1, config["total_steps"] + 1):
                synchronize("cuda")
                started = time.perf_counter()
                indices = positive_indices(frows, config["forget_batch_size"], seed, step)
                x, y, ids, views = augmented_batch(forget, indices, seed, step, "cuda")
                if entry.get("forget_aug"):
                    x = torch.stack(
                        [
                            augment_view(v.cpu(), shared["preprocessing"], seed, step, i)
                            for v, i in zip(x, ids, strict=True)
                        ]
                    ).to("cuda")
                retained_x = selected_targets = None
                rids, rviews, ridentities = [], [], []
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
                stats, weights = contribution_update(
                    model, opt, scaler, x, y, ids, rule, gamma, anchors.get("loss", "mse"),
                    config, retained_x, selected_targets, policy, ridentities, seed, step,
                )  # fmt: skip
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
                            "retention_weights": weights,
                            **composition(frows, indices),
                        }
                    )
                    + "\n"
                )
                if step in evaluate_steps or step == config["total_steps"]:
                    if frozen_hash(model) != initial:
                        raise AssertionError("Frozen head or BN buffers modified")
                    evaluate_step(step)
        if frozen_hash(model) != initial:
            raise AssertionError("Frozen parameter hash changed")
        if ledger is not None and len(ledger.seen) != selection["budget"]:
            raise AssertionError("Exact retained budget not consumed")
        if anchors["source"] == "proxy" and len(proxy_ledger.seen) != anchors["budget"]:
            raise AssertionError("Exact proxy budget not consumed")

        # Extended evaluation on validation parts only, at the fixed endpoint.
        started = time.perf_counter()
        extended = load_extended(config)
        cache_dir = ROOT / "Data/cache" / f"phase5_ext_{config['extended_bundle_sha256'][:16]}"
        preprocessing = original["config"]["preprocessing"]
        z_distractor = embed_tensors(
            model,
            extended_tensors(
                extended["val_distractors"], cache_dir / "val_distractors.pt",
                ROOT / config["image_root"], preprocessing,
            ),
            config["amp"],
        )  # fmt: skip
        z_unseen = embed_tensors(
            model,
            extended_tensors(
                extended["val_unseen"], cache_dir / "val_unseen.pt",
                ROOT / config["image_root"], preprocessing,
            ),
            config["amp"],
        )  # fmt: skip
        extra = extra_queries(extended["val_extra"], target, n_forget)
        z_extra = None
        if extra:
            tensors = []
            for row in extra:
                path = ROOT / config["image_root"] / row["relative_path"]
                if file_sha256(path) != row["sha256"]:
                    raise ValueError("Changed extra query image")
                with Image.open(path) as image:
                    tensors.append(preprocess_image(image, preprocessing, False))
            z_extra = embed_tensors(model, torch.stack(tensors), config["amp"])
        with np.load(run.path / f"validation_{config['total_steps']:06d}/embeddings.npz") as values:
            z_base = torch.as_tensor(values["embeddings"])
        ext = extended_metrics(
            z_base, validation.rows, z_distractor, extended["val_distractors"],
            z_unseen, extended["val_unseen"], z_extra, extra, forgotten, groups,
            run.path / "extended_000500",
        )  # fmt: skip
        extended_seconds = time.perf_counter() - started
        sealed = (
            phase6.write_sealed_test(model, config, bundle, shared, target, run.path)
            if entry.get("sealed_test")
            else None
        )

        checkpoint = None
        if entry.get("save_checkpoint"):
            checkpoint = run.path / "checkpoints/final.pt"
            with checkpoint.open("xb") as stream:
                torch.save(
                    {
                        "model": cpu_tree(model.state_dict()),
                        "config": resolved,
                        "step": config["total_steps"],
                        "rng": capture_rng(),
                        "frozen_hash": initial,
                    },
                    stream,
                )
        if ledger is not None or proxy_ledger is not None:
            active = ledger if ledger is not None else proxy_ledger
            write_json(
                run.path / "access_ledger.json",
                {
                    "kind": "retained" if ledger is not None else "proxy",
                    "budget": active.budget,
                    "seen": sorted(active.seen),
                    "events": active.events,
                    "all_reads_guarded_before_verification": True,
                    "evaluation_access_separate": True,
                },
            )
        if score_table is not None:
            (run.path / "tables/probe_scores.csv").write_bytes(
                csv_bytes(score_table, list(score_table[0]))
            )
            (run.path / "tables/allocation_audit.csv").write_bytes(
                csv_bytes(audit_rows, list(audit_rows[0]))
            )
        if anchors["source"] == "retained":
            allocation = [
                {
                    "identity": identity,
                    "group": groups[identity],
                    "eligible_train_images": len(pools[identity]),
                    "selected_images": len(selection["selected"].get(identity, [])),
                }
                for identity in sorted(pools)
            ]
            (run.path / "tables/allocations.csv").write_bytes(
                csv_bytes(allocation, list(allocation[0]))
            )
        (run.path / "tables/trajectory.csv").write_bytes(
            csv_bytes(trajectories, list(trajectories[0]))
        )
        (run.path / "tables/updates.csv").write_bytes(csv_bytes(updates, list(updates[0])))
        losses = np.array([u["forget_loss"] for u in updates])
        zero_steps = [u["step"] for u in updates if u["forget_loss"] == 0.0]
        summary = {
            "classification": "contribution_pilot",
            "entry": entry,
            "entry_key": resolved["entry_key"],
            "request_id": request_id,
            "forgotten_identities": sorted(forgotten),
            "n_forget_images": n_forget,
            "margin_used": margin_used(rule, n_forget),
            "retained_access": 0 if ledger is None else len(ledger.seen),
            "proxy_access": 0 if proxy_ledger is None else len(proxy_ledger.seen),
            "forget_access": forget.profile()["decoded_unique_images"],
            "original_sha256": config["original_sha256"],
            "charged_total_updates": config["total_steps"],
            "actual_post_pilot_updates": len(updates),
            "zero_loss_logged_steps": len(zero_steps),
            "first_zero_loss_step": zero_steps[0] if zero_steps else None,
            "last20_forget_loss": float(losses[-20:].mean()),
            "last20_gradient_norm": float(np.mean([u["gradient_norm"] for u in updates[-20:]])),
            "frozen_hash_initial": initial,
            "frozen_hash_final": frozen_hash(model),
            "model_state_sha256": state_hash(model.state_dict()),
            "original_targets": target_provenance,
            "checkpoint": None if checkpoint is None else str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": None if checkpoint is None else file_sha256(checkpoint),
            "training_complete": True,
            "test_used": False,
            "update_seconds": sum(u["update_seconds"] for u in updates),
            "data_seconds": data_seconds,
            "cache_switch_seconds": switch_seconds,
            "evaluation_seconds": evaluations,
            "extended_evaluation_seconds": extended_seconds,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "validation": trajectories[-1],
            "extended": ext,
        }
        if sealed is not None:
            summary.update(sealed, test_metrics_computed=False, phase=6, plan_id=entry.get("plan_id"))
        write_json(run.path / "summary.json", summary)
        print("COMPLETE", run.path, flush=True)
        return run.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--entry", required=True, help="JSON file holding one plan entry")
    args = parser.parse_args()
    run_entry(read_json(args.config), read_json(args.entry))


if __name__ == "__main__":
    main()
