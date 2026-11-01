"""Separate measured GPU/IO component costs on real data; not a research endpoint."""

import time

import torch

from face_unlearning.artifacts import Run, write_json
from face_unlearning.data_protocol import csv_bytes, derived_seed, read_csv
from face_unlearning.paths import CORE, ROOT
from face_unlearning.protected_support import (
    BudgetDataset,
    frozen_hash,
    make_ledger,
    select_baseline,
    squared_distances,
    state_hash,
)
from face_unlearning.train_protected import (
    cache_original_targets,
    context,
    optimizer_for,
    prepare_pilot,
    update,
)
from face_unlearning.training_backend import synchronize
from face_unlearning.training_data import load_batch
from face_unlearning.training_state import capture_rng, cpu_tree, restore_rng
from face_unlearning.unlearn_base import read_json, setup_model
from face_unlearning.unlearning_data import (
    CachedDataset,
    augmented_batch,
    positive_indices,
    random_indices,
)


def main():
    config = read_json(CORE / "configs/protected_main.json")
    request_id = "K1_medium_00"
    pilot_path = prepare_pilot(config, request_id)
    bundle, _, _, original, seed, _, _, frows, rrows, shared = context(config, request_id)
    with Run(
        "real_data_component_profile",
        {"classification": "hardware_profile_only", "config": config, "request": request_id},
        "budget_component_profile",
    ) as run:
        stages = []

        def measure(name, fn):
            synchronize("cuda")
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            result = fn()
            synchronize("cuda")
            stages.append(
                {
                    "stage": name,
                    "seconds": time.perf_counter() - started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
            )
            return result

        selection = measure(
            "metadata_only_selection",
            lambda: select_baseline(
                rrows, 3, "uniform", derived_seed(config["selection_seed"], request_id)
            ),
        )
        ids = {i for values in selection["selected"].values() for i in values}
        selected = sorted((r for r in rrows if r["image_id"] in ids), key=lambda r: r["image_id"])
        ledger = make_ledger(rrows, 297)
        model = measure(
            "construct_single_gpu_model", lambda: setup_model(original, "cuda", "HardDisp")
        )
        opt, scaler = optimizer_for(model, config)
        initial = frozen_hash(model)
        pilot = torch.load(
            pilot_path / "checkpoints/pilot.pt", map_location="cpu", weights_only=False
        )

        def restore():
            model.load_state_dict(pilot["model"], strict=True)
            opt.load_state_dict(pilot["optimizer"])
            scaler.load_state_dict(pilot["scaler"])
            restore_rng(pilot["rng"])
            if state_hash(model.state_dict()) != pilot["model_state_sha256"]:
                raise ValueError("Pilot restore mismatch")

        measure("load_shared_pilot_full_state", restore)

        def save_pilot():
            payload = {
                "model": cpu_tree(model.state_dict()),
                "optimizer": cpu_tree(opt.state_dict()),
                "scaler": cpu_tree(scaler.state_dict()),
                "rng": capture_rng(),
                "step": 20,
            }
            with (run.path / "checkpoints/measured_pilot_save.pt").open("xb") as stream:
                torch.save(payload, stream)

        measure("cpu_copy_and_pilot_checkpoint_save", save_pilot)
        dataset = measure(
            "guarded_selected_file_hash_verification",
            lambda: BudgetDataset(selected, ledger, **shared),
        )
        targets, provenance = measure(
            "original_load_hash_and_two_view_target_cache",
            lambda: cache_original_targets(model, original, dataset, 16, config, run.path),
        )
        measure("restore_pilot_after_cache", restore)
        probes = selection["probes"]
        indices = {r["image_id"]: i for i, r in enumerate(selected)}

        def probe():
            dataset.purpose = "resource_profile_probe"
            with torch.inference_mode():
                for image_id in probes.values():
                    idx = indices[image_id]
                    x = dataset[idx][0].unsqueeze(0).to("cuda")
                    with torch.autocast(
                        device_type="cuda", dtype=torch.float16, enabled=config["amp"]
                    ):
                        error = squared_distances(model(x), targets[idx, 0].unsqueeze(0).to("cuda"))
                    if not torch.isfinite(error).all():
                        raise ValueError("Nonfinite diagnostic")

        measure("one_probe_per_retained_identity", probe)
        forget = CachedDataset(frows, **shared)
        sample_seed = derived_seed(config["retained_sampling_seed"], request_id)

        def optimize():
            dataset.purpose = "resource_profile_update"
            for step in range(21, 31):
                fidx = positive_indices(frows, 32, seed, step)
                x, y, i, _ = augmented_batch(forget, fidx, seed, step, "cuda")
                ridx = random_indices(selected, 16, sample_seed, step)
                rx, _, _, rv = augmented_batch(dataset, ridx, seed, step, "cuda")
                t = targets[
                    torch.tensor(ridx), torch.tensor([int(v.endswith("flip1")) for v in rv])
                ].to("cuda")
                stats, _ = update(model, opt, scaler, x, y, i, {**config, "gamma": 0.1}, rx, t)
                run.metric(step, event="resource_profile_update", **stats)

        measure("ten_protected_forward_backward_updates", optimize)
        validation = CachedDataset(read_csv(bundle / "validation.csv"), **shared)

        def evaluate_only():
            model.eval()
            with torch.inference_mode():
                for start in range(0, len(validation), 16):
                    x, _, _ = load_batch(
                        validation, list(range(start, min(start + 16, len(validation)))), "cuda"
                    )
                    with torch.autocast(
                        device_type="cuda", dtype=torch.float16, enabled=config["amp"]
                    ):
                        z = model(x)
                    if not torch.isfinite(z).all():
                        raise ValueError("Nonfinite evaluation features")

        measure("400_validation_image_inference_no_retrieval_selection", evaluate_only)
        if frozen_hash(model) != initial or len(ledger.seen) != 297:
            raise ValueError("Frozen/budget resource check failed")
        (run.path / "tables/component_profile.csv").write_bytes(csv_bytes(stages, list(stages[0])))
        write_json(
            run.path / "access_ledger.json",
            {"budget": 297, "seen": sorted(ledger.seen), "events": ledger.events},
        )
        summary = {
            "classification": "real_data_hardware_profile_only",
            "not_comparable_research_endpoint": True,
            "stages": stages,
            "original_target_provenance": provenance,
            "actual_retained_union": 297,
            "validation_access": validation.profile(),
            "large_gpu_model_instances": 1,
            "actual_protected_updates": 10,
            "cache_original_restore_verified": True,
            "frozen_state_verified": True,
            "no_test_images": True,
        }
        write_json(run.path / "summary.json", summary)
        write_json(
            ROOT / "Project_Guides/phase04_component_profile.json",
            {"run": str(run.path.relative_to(ROOT)), **summary},
        )
        print("COMPONENT PROFILE", run.path, flush=True)


if __name__ == "__main__":
    main()
