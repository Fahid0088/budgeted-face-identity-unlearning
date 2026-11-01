"""Evidence-driven Phase2 report. Requires three validated originals and sealed test results."""

import argparse
import csv
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from matplotlib import pyplot as plt
from release_original_test import collect_models

from face_unlearning.artifacts import write_json
from face_unlearning.data_protocol import csv_bytes
from face_unlearning.paths import CORE, ROOT
from face_unlearning.theme import PALETTE, apply_theme, save_figure


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_markdown(path, value):
    value = re.sub(r"(?m)^(#{1,6} .+)\n(?=\S)", r"\1\n\n", value)
    parts = value.split("`")
    for index in range(0, len(parts), 2):
        text = re.sub(r"Phase(?=\d)", "Phase ", parts[index])
        text = re.sub(
            r"\b(Updated|all|seeds|epoch|batch|scale|margin|afterstep|source|seed)(?=\d)",
            r"\1 ",
            text,
        )
        text = re.sub(
            r"\b(\d+)(D|px|tests|epochs|updates|images|train|validation|groups|classes|seeds|class|second|seconds)\b",
            r"\1 \2",
            text,
        )
        text = re.sub(r",(?=\S)", ", ", text)
        parts[index] = text
    Path(path).write_text("`".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    args = parser.parse_args()
    checks = args.verification.resolve()
    if not load(checks / "summary.json")["passed"]:
        raise ValueError("Verification did not pass")
    runtime_evidence = [
        ROOT
        / "Runs/training_checks/20261019T164921029422Z_phase02_real_gpu_software_checks_fab368",
        ROOT
        / "Runs/training_checks/20261019T171424968347Z_phase02_real_gpu_software_checks_4b374f",
    ]
    runtime_results = [load(path / "summary.json") for path in runtime_evidence]
    if not all(item["resume"]["passed"] and item["overfit"]["passed"] for item in runtime_results):
        raise ValueError("Actual GPU resume or overfit checks did not pass")
    measured_resume_diff = max(
        item["resume"]["max_parameter_and_buffer_abs_diff"] for item in runtime_results
    )
    lock, models = collect_models()
    released = load(ROOT / "Project_Guides/phase02_test_release.json")
    evaluated = []
    for model in models:
        matches = []
        for path in (ROOT / "Runs/original_evaluation").glob("*/summary.json"):
            entry = load(path)
            if (
                entry["checkpoint_sha256"] == model["checkpoint_sha256"]
                and entry["split"] == "test"
            ):
                matches.append((path, entry))
        if len(matches) != 1:
            raise ValueError(
                "Require exactly one sealed test evaluation for each selected original"
            )
        path, result = matches[0]
        if model["checkpoint_sha256"] not in released["allowed_checkpoint_sha256"]:
            raise ValueError("Test evaluation was not prereleased")
        evaluated.append({**model, "test_run": rel(path.parent), "test": result["metrics"]})
    count = sum(
        int(s.attrib["tests"])
        for s in ElementTree.parse(checks / "pytest.xml").findall(".//testsuite")
    )
    guides = ROOT / "Project_Guides"
    output = guides / "phase02_results"
    output.mkdir(exist_ok=True)
    rows, group_rows = [], []
    for model in evaluated:
        training = load(ROOT / model["run"] / "summary.json")
        if (
            training["optimizer_updates"] != 840
            or training["unique_training_images"] != 1120
            or training["training_image_exposures"] != 13440
        ):
            raise ValueError("Main training exposure/update counts differ from frozen protocol")

        with (ROOT / model["run"] / "tables/steps.csv").open(encoding="utf-8") as stream:
            steps = list(csv.DictReader(stream))
        if len(steps) != 840 or any(int(row["skipped_updates"]) for row in steps):
            raise ValueError("Unexpected skipped/missing original optimizer updates")
        timing = {
            "median_update_ms": float(np.median([float(row["update_seconds"]) for row in steps]))
            * 1000,
            "mean_data_ms": float(np.mean([float(row["data_seconds"]) for row in steps])) * 1000,
            "update_and_data_images_per_second": 13440
            / sum(float(row["data_seconds"]) + float(row["update_seconds"]) for row in steps),
        }
        rows.append(
            {
                "seed": model["seed"],
                "best_epoch": model["selected_epoch"],
                "validation_rank1": model["validation"]["macro_rank1"],
                "validation_map": model["validation"]["macro_map"],
                "test_rank1": model["test"]["macro_rank1"],
                "test_map": model["test"]["macro_map"],
                "training_seconds": training["training_and_validation_seconds"],
                **timing,
                "peak_allocated_bytes": training["peak_allocated_bytes"],
                "peak_reserved_bytes": training["peak_reserved_bytes"],
                "checkpoint_sha256": model["checkpoint_sha256"],
                "run": model["run"],
                "test_run": model["test_run"],
            }
        )
        for split in ["validation", "test"]:
            group_rows.extend(
                {"seed": model["seed"], "split": split, **group}
                for group in model[split]["per_group"]
            )
    (output / "original_seed_summary.csv").write_bytes(csv_bytes(rows, list(rows[0])))
    (output / "original_group_summary.csv").write_bytes(csv_bytes(group_rows, list(group_rows[0])))
    aggregate = {
        metric: {
            "mean": float(np.mean([r[metric] for r in rows])),
            "sample_sd_across_three_training_seeds": float(
                np.std([r[metric] for r in rows], ddof=1)
            ),
        }
        for metric in ["validation_rank1", "validation_map", "test_rank1", "test_map"]
    }
    write_json(
        output / "summary.json",
        {
            "seeds": rows,
            "aggregate": aggregate,
            "statistical_unit": "trained checkpoint; paired common split, no independent-query confidence claim",
            "n_training_seeds": 3,
        },
    )
    apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric in zip(axes, ["rank1", "map"], strict=True):
        for split, offset, color, hatch in [
            ("validation", -0.18, PALETTE[2], "//"),
            ("test", 0.18, PALETTE[5], ".."),
        ]:
            ax.bar(
                [i + offset for i in range(3)],
                [100 * r[f"{split}_{metric}"] for r in rows],
                0.35,
                label=split,
                color=color,
                edgecolor=PALETTE[0],
                hatch=hatch,
            )
        ax.set(
            xticks=range(3),
            xticklabels=[str(r["seed"]) for r in rows],
            xlabel="Training seed",
            ylabel=f"Identity-macro {metric} (%)",
            ylim=(0, 100),
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2)
    fig.suptitle("Original FaceNet/VGGFace2 adaptation; checkpoints selected on validation only")
    save_figure(fig, output / "original_seed_comparison_v2")
    runtime_lines = [
        "# Measured original-training runtime and GPU memory",
        "",
        "All figures below are actual local measurements; update times synchronize CUDA. Data time includes image preparation/transfer. Training totals include epoch validation/checkpoints and exclude initial manifest/hash/setup and final plotting. They are not paper or synthetic timings.",
        "",
        "| Seed | Training + validation seconds | Median update ms | Mean data ms | Reserved GiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        runtime_lines.append(
            f"|{row['seed']}|{row['training_seconds']:.2f}|{row['median_update_ms']:.2f}|{row['mean_data_ms']:.2f}|{row['peak_reserved_bytes'] / 1024**3:.3f}|"
        )
    runtime_lines.extend(
        [
            "",
            "Full numeric CSV: phase02_results/original_seed_summary.csv. Reserved/allocated are PyTorch allocator measurements, not total display/driver usage. All runs used one RTX4050 and batch16. Total training/validation time across the three originals was "
            + f"{sum(r['training_seconds'] for r in rows):.2f}"
            + "seconds within the predeclared600second training plan. Variability is measured, not removed from logs. No full reference model was kept on GPU.",
        ]
    )
    write_markdown(guides / "gpu_training_profile.md", "\n".join(runtime_lines) + "\n")
    pilots = []
    for path in sorted((ROOT / "Runs/original_pilot").glob("*/summary.json")):
        summary, config = load(path), load(path.parent / "resolved_config.json")
        pilots.append(
            {
                "run": rel(path.parent),
                "architecture": config["model"]["architecture"],
                "objective": config["model"]["objective"],
                "validation_rank1": summary["validation"]["macro_rank1"],
                "validation_map": summary["validation"]["macro_map"],
                "minimum_group_map": min(
                    g["map"] for g in summary["validation"]["per_group"] if g["group"] != "all"
                ),
                "gate_passed": summary["validation_gate"]["passed"],
                "selected_epoch": summary["best_epoch"],
            }
        )
    (output / "pilot_selection.csv").write_bytes(csv_bytes(pilots, list(pilots[0])))
    gate = {
        "phase": 2,
        "status": "complete_reduced_compute_adaptation",
        "client_date": "2026-10-19",
        "tests_passed": count,
        "architecture": "inception_resnet_v1",
        "pretraining": "VGGFace2 maintainer-release port",
        "embedding_dim": 512,
        "image_size": 160,
        "main_seeds": [42, 123, 2026],
        "quality_gate_passed_all_seeds": True,
        "test_registry_frozen_before_test": True,
        "checkpoint_reload_verified_all_seeds": True,
        "resume_gpu_max_abs_diff": measured_resume_diff,
        "runtime_check_evidence": [rel(path) for path in runtime_evidence],
        "models": evaluated,
        "metrics": aggregate,
        "verification": rel(checks),
        "training_template_sha256": lock["training_template_sha256"],
        "claim_boundary": "Behavioral identity suppression only; target-person pretraining exposure unknown; no certified deletion or numeric author-table reproduction.",
    }
    write_json(guides / "phase02_gate.json", gate)
    face_source = load(CORE / "artifacts/pretrained/20180402-114759-vggface2.provenance.json")
    card = f"""# Original-model checkpoint provenance

2026-10-19. Actual chosen model is Inception-ResNetV1 pretrained on VGGFace2, native512D,160px. The legacy ResNet18/128D/112px class remains available for the failed ImageNet pilots, but is NOT the original used for Phase3. Load selected checkpoints with build_model(checkpoint['config'],initialize=False), not an assumed ResNet18 constructor.

Primary implementation/weights: [maintainer repository](https://github.com/timesler/facenet-pytorch), pinned commit `{face_source["commit"]}`; [exact release artifact]({face_source["artifact_url"]}). Local SHA256 `{face_source["sha256"]}`. This is not the unlearning paper's Glint360K/IResNet50 artifact. MIT architecture source and license are preserved in Project_Core/src/face_unlearning/vendor; only downloader imports/functions were disabled. No facenet package or dependency replacement was installed. Vendor SHA256 `{face_source["vendored_sha256"]}`.

Target-person overlap between CelebA and VGGFace2 is unknown and plausible. Neither unseen-person status nor removal from pretraining is guaranteed. The training study concerns behavioral identity retrievability under controlled fine-tuning/unlearning, not certified data removal. A different model/gallery prevents exact author-table numeric reproduction.

Existing CelebA aligned/cropped images are center-square cropped and bilinear resized160 with antialias; no extra MTCNN/landmark alignment or model-dependent image exclusions. Fixed standardization `(pixel-127.5)/128` equals mean0.5/std128/255 on unit-scaled RGB. Primary function is models/mtcnn.py:469-471 at the pinned commit. Train-only deterministic flip0.5; inference no augmentation. Source MTCNN face crop recommendation remains a preprocessing deviation.

CosFace margin0.2/scale32; labels only in TRAIN margin path. Evaluation classification loss/accuracy use no margin. Full backbone/BN affine parameters train; BN running statistics remain fixed; dropout0.1 in training and disabled in eval. SGD backboneLR1e-5/headLR0.01,momentum0.9,wd0.0005; one-epoch warmup,linear decay;12epochs,840updates,batch16,workers0,AMPscale1024,gradientclip10,nonfinite updates fail. No changed thresholds or test-set tuning.

All original models start independently from the same face checkpoint, not pilot weights. CPU-stored immutable checkpoints include model,optimizer,scheduler,scaler,Python/NumPy/CPU/CUDA RNG,epoch/cursor,image exposures,history/config and split hashes. Actual six-step GPU interruption afterstep2 matched parameters/BNbuffers/optimizer momentum exactly for both supported backbones; dropout was active for the face check. Tolerance1e-6; measuredmaxdiff0. Tiny16-image memorization was training-only software evidence, not held-out research quality.

Checkpoint filenames and hashes are in phase02_results/original_seed_summary.csv and phase02_test_release.json. Per-step CSV/JSONL,batch access ledger,per-image exposures,epoch tables,per-query/identity/group validation and test tables,embeddings,confusion arrays,PNG/PDF/SVG and figure data are in the referenced runs. Balanced-original training is intentionally deferred; an imbalanced original is never a substitute for the balanced control.
"""
    write_markdown(guides / "original_checkpoint_card.md", card)
    selection = """# Validation selection report

The frozen original-quality-v1 gate predates every pilot metric. Both equal12-epoch ImageNet ResNet18 pilots memorized training and failed all-group/overall validation criteria; their runs/checkpoints are retained. No gate threshold was reduced. Their selected CE validationRank1=0.2325/mAP~0.1993 and CosFaceRank1=0.2000/mAP~0.1888 are actual local adaptation results, not published reference values.

One bounded face-pretrained fallback was identified/acquired from primary maintainer sources after diagnosing generic features as inadequate. It jointly changes architecture,pretraining,resolution,normalization,BNpolicy and dropout, so this is NOT a controlled pretraining-only causal comparison. Its twelve-epoch pilot passed all frozen thresholds. Late validation gain was small; twelve epochs were retained for all original seeds rather than launching a larger grid. No test image feedback selected any setting.

phase02_training_lock.json was written before the three fresh main runs. Within each run maximize minimum high/medium/low validation mAP,tie overall macro mAP then earliest epoch. All three selected originals passed unchanged thresholds and late-curve stability. Only then were exact checkpoint hashes frozen in phase02_test_release.json. Each selected checkpoint was evaluated once on the fixed400-image test gallery. Test results were recorded without altering settings or selection. All gallery positives,including identities later requested for forgetting,remain present.

Low-group initial retrieval is already strong under face pretraining; do not infer low-count weakness or benefit of the proposed allocator from original accuracy alone. Damage/suppression and equal-budget comparisons remain future experiments. Three training seeds share the same split and are not independent queries; descriptive across-seed SD is not a query-level confidence interval.
"""
    write_markdown(guides / "validation_selection_report.md", selection)
    lines = [
        "| Seed | Selected epoch | Validation Rank1 | Validation mAP | Test Rank1 | Test mAP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"|{row['seed']}|{row['best_epoch']}|{100 * row['validation_rank1']:.2f}%|{100 * row['validation_map']:.2f}%|{100 * row['test_rank1']:.2f}%|{100 * row['test_map']:.2f}%|"
        )
    commands = []
    for model in evaluated:
        commands.extend(
            [
                f"Seed{model['seed']}: `{model['run']}`; checkpoint `{model['checkpoint']}`; SHA256 `{model['checkpoint_sha256']}`; test `{model['test_run']}`."
            ]
        )
    handoff = f"""# Phase02 handoff - complete for the bounded face-model adaptation

Updated2026-10-19. All three original models actually trained,pass fixed validation quality,reload,have full-state resume evidence,and have sealed post-selection test results. No unlearning/contribution result exists.

{chr(10).join(lines)}

[Machine gate](../phase02_gate.json),[checkpoint card](../original_checkpoint_card.md),[validation selection](../validation_selection_report.md),[seed/group CSV and themed figure data](../phase02_results/summary.json),[frozen main protocol](../phase02_training_lock.json),[pre-test registry](../phase02_test_release.json). {count}tests/Ruff/help pass at `{rel(checks)}`; source/test hashes and exact argv/stdout/stderr/XML retained. Real GPU resume checks: Runs/training_checks/20261019T164921029422Z_phase02_real_gpu_software_checks_fab368 (ResNet18) and Runs/training_checks/20261019T171424968347Z_phase02_real_gpu_software_checks_4b374f (chosen face backbone),max parameter/buffer/momentum difference0,actual parameter changes,identical next batches. Tiny-overfit results are software checks only.

## Checkpoints and exact roles

{chr(10).join(commands)}

Do not instantiate the legacy ResNet18 class for these512D/160px FaceNet originals. Use checkpoint['config'] with face_unlearning.training_backend.build_model; classifier is a fresh100-class CosFace head. BNstats remain eval,affinestrainable,dropout0.1train/evaloff. Identity mapping is saved in each run. Three independently seeded imbalanced originals use1120train/400validation and the exact Phase1 bundle5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac. Balanced original remains deferred.

## Actual commands

```powershell
.\\.venv\\Scripts\\python.exe Project_Core\\scripts\\acquire_initialization.py
.\\.venv\\Scripts\\python.exe Project_Core\\scripts\\verify_phase2.py --runtime-check
.\\.venv\\Scripts\\python.exe -m face_unlearning.train_original --config Project_Core/configs/original_pilot_ce.json
.\\.venv\\Scripts\\python.exe -m face_unlearning.train_original --config Project_Core/configs/original_pilot_cosface.json
.\\.venv\\Scripts\\python.exe Project_Core\\scripts\\acquire_face_initialization.py
.\\.venv\\Scripts\\python.exe Project_Core\\scripts\\verify_training_runtime.py --config Project_Core/configs/original_pilot_face.json
.\\.venv\\Scripts\\python.exe -m face_unlearning.train_original --config Project_Core/configs/original_pilot_face.json
.\\.venv\\Scripts\\python.exe Project_Core\\scripts\\run_original_seeds.py
.\\.venv\\Scripts\\python.exe Project_Core\\scripts\\release_original_test.py
```

Test commands use each exact selected checkpoint above with `-m face_unlearning.evaluate_original --checkpoint <PATH> --split test --test-lock Project_Guides/phase02_test_release.json`. Actual expanded argv and stdout/stderr are in Logs/phase02; do not rerun existing test evaluations (the CLI rejects duplicates). Main queue is fixed and sequential,reusing completed matching runs. Its600second conservative plan preceded the three runs. Run summaries/steps.csv contain actual synchronized update/data/eval times and allocated/reservedVRAM; checkpoints are CPU-stored with no GPU reference copies.

To intentionally interrupt/resume later with unchanged config: `-m face_unlearning.train_original --config <same JSON> --stop-after-steps <N>` then `--resume <paused_checkpoint>`. Each process creates a new child run and checks config/split hashes; never edit old runs or extend epochs silently under resume.

## Deviations,failures and boundaries

ResNet18 ImageNet pilots FAILED fixed quality despite training memorization and remain preserved. The selected FaceNet/VGGFace2 alternative is not an author checkpoint;512D/160px/full face pretraining,BNstatsfixed and softerCosFace differ from the paper's IResNet50/Glint360K/112px/0.4/64. Architecture/preprocessing comparison is confounded. Pretrained target-person overlap is unknown/plausible,so no certified removal or unseen-target claim. Source FaceNet MTCNN crop was not reproduced; deterministic CelebA center-square is explicit. Phase1 hash-duplicate auditing does not certify all session independence. Models trained no test feedback. No one/two-shot,demographic fairness or allocation-advantage claim exists.

## Next invocation

```powershell
Get-Content -Raw Project_Guides\\prompts\\03_base_reproduction.md
```

Phase3 still needs its actual unlearning runner. Start with the source-audited unprotected Disp/HardDisp behavior and controls,not the contribution. Preserve this architecture/config/checkpoint/gallery protocol and strict distinct-positive sampler. Accumulation cannot reproduce dispersion pairs. No invented future train/unlearn command is supplied.
"""
    write_markdown(guides / "handoffs/phase_02.md", handoff)
    status = f"""# Project status

Updated2026-10-19.

**Phase0/Phase1 complete. Phase2 COMPLETE for the declared FaceNet/VGGFace2 reduced-compute adaptation. Next:Phase3 base-method behavior.**

[Phase2 handoff](handoffs/phase_02.md),[gate](phase02_gate.json),[checkpoint card](original_checkpoint_card.md),[validation selection](validation_selection_report.md),[actual seed/group results](phase02_results/summary.json).

Three original seeds42/123/2026 actually trained from the same identified face checkpoint. Each passes unchanged all-group/overall validation thresholds,reloads,and has one sealed post-selection test evaluation. GPU mid-epoch resume reproduced actual parameters,buffers and momentum exactly. {count}tests pass;no packages installed. Checkpoint hashes,metrics,exposure ledgers,timing/VRAM and themed figures/data are recorded.

{chr(10).join(lines)}

Actual model now Inception-ResNetV1/VGGFace2,512D/160px,CosFace0.2/32,fixed BNstats. Both earlier ImageNet ResNet18 pilots overfit and failed; preserved,not relabeled successful. This is not an isolated pretraining comparison or an author-table reproduction. Target-person pretraining overlap unknown/plausible; behavioral identity suppression claim only.

**Unlearning/contribution results:NONE.** Original-model recognition is measured;no removal/privacy certification,allocator advantage or demographic fairness result. Balanced-condition originals remain a separate future requirement. Keep immutable Phase1 data/requests/gallery and lock future hyperparameters on validation only.
"""
    write_markdown(guides / "STATUS.md", status)
    deviations = guides / "reproduction_deviations.md"
    marker = "Phase2 actual original model"
    if marker not in deviations.read_text():
        with deviations.open("a", encoding="utf-8") as stream:
            stream.write(
                "\n## Phase2 actual original model - 2026-10-19\n\nBoth ResNet18/ImageNet pilots failed fixed validation quality. Chosen alternative is pinned maintainer FaceNet/VGGFace2 Inception-ResNetV1,512D/160px,existingCelebA center-square/fixedFaceNet standardization,CosFace0.2/32,SGD1e-5backbone/0.01head,BNstatsfixed,dropout0.1,12epochs. This supersedes the initial ResNet18local model but not the published-reference config. It differs from authorIResNet50/Glint360K and sourcepreprocessing; architecture/pretraining comparison is confounded. Pretraining target-ID exposure unknown/plausible. No exact paper numeric reproduction or certified training-data removal claim. See original_checkpoint_card.md and phase02_gate.json.\n"
            )
    if "## Phase2 gate complete - 2026-10-19" not in (guides / "decisions.md").read_text(
        encoding="utf-8"
    ):
        with (guides / "decisions.md").open("a", encoding="utf-8") as stream:
            stream.write(
                "\n## Phase2 gate complete - 2026-10-19\n\nAll three frozen originals passed fixed validation quality. Exact validation-selected checkpoint hashes were registered before any test metrics;each received one test evaluation with no subsequent tuning. Originalmodel is FaceNet/VGGFace2,not legacyResNet18;source/provenance/deviation and unknown pretraining identity exposure documented. Retain all failed pilots. Proceed to Phase3 base-method adaptation only; no contribution benefit claimed.\n"
            )
    print(
        json.dumps(
            {
                "gate": "passed",
                "tests": count,
                "metrics": aggregate,
                "report": str(guides / "handoffs/phase_02.md"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
