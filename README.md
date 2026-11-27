# Efficient Face Identity Unlearning with Limited Retained Data

When a face model is told to forget one person, retrieval for everyone else gets worse, and repairing it needs access to their training images. This project asks:

> At equal unique retained-training-image access and comparable identity suppression, does a short damage probe plus inverse-count allocation improve retained face retrieval, especially for identities with four training images?

## Status

The original question (damage-guided allocation) was tested and **failed** in Phase 5 and again on unseen data in Phase 6. The study then tested a narrower question: how few repair images face-retrieval unlearning needs.

| Phase | Work | State |
|---|---|---|
| 0–1 | Environment, source audit, CelebA data protocol, retrieval metrics | Complete |
| 2 | Original FaceNet model, 3 training seeds | Complete |
| 3 | Disp and HardDisp versus Gradient Ascent and Random Labeling | Complete as a reduced-compute adaptation, not a numeric reproduction of the source paper |
| 4 | Retention baselines under exact image budgets | Complete, validation only, one original seed |
| 5 | Four hypotheses on development data; method frozen | Complete: H_B and H_C pass, H_A and H_D fail |
| 6 | Confirmation on 51 unseen target cells, 6 original models, sealed test | Complete: 924 runs, 53.8 GPU hours |
| 7 | Pre-registered statistics, sensitivity analyses, figures | Complete |
| 8 | Manuscript and reproducibility package | In progress |

## Confirmatory results (Phases 6–7, sealed test, read once)

One target identity on one original model is the unit. Bounds are one-sided 95% bootstrap bounds over 51 target cells.

| Claim | Result |
|---|---|
| 25 real or 25 proxy anchor images raise retained mAP over no repair | **Supported**: +0.037 (bound +0.034, n = 40) and +0.036 (bound +0.033, n = 43), in every stratum |
| 25 real anchors are non-inferior to 297 uniformly allocated ones (margin 0.01, two thirds matched) | **Not supported** pooled: matched 31/51. High-count targets trail by 0.012; medium passes |
| Proxy anchors are non-inferior to real ones and to 297 | **Not supported** pooled (matching); P25 − B25 = −0.0004 where both are feasible |
| Small anchors do not forget worse than 297 | **Supported** (all upper bounds at most +0.021, against a +0.05 margin) |
| Damage-guided allocation beats count-only and shuffled allocation | **Not supported** (upper bounds +0.0012 and +0.0019, against the +0.005 effect) |

Caveats that belong with these numbers:
- Against a cached Original gallery, anchored repair raises the forgotten person's mAP by 0.13.
- Low-count targets forget worse when anchored.
- 100 relearning steps on retained data bring forgotten mAP back to 0.38–0.44.
- Retraining without the target leaves it at 0.914, against 0.917 for the Original. So this is identity suppression, not removal.

Details: [results report](Docs/results_report.md), [publishability assessment](Docs/publishability_assessment.md), [reproducibility](Docs/REPRODUCIBILITY.md), [Phase 6–7 tables and figures](Results/README.md).

## Earlier results (Phases 3–4)

All values are fractions, from real CelebA runs on an RTX 4050 laptop.

**Phase 3, test set, mean across 3 forget requests on seed 42.** These are descriptive numbers from one original model, not a robustness claim.

| Method | Forgotten mAP | Forgotten Rank-1 | Retained mAP |
|---|---:|---:|---:|
| Original | 0.7465 | 0.9167 | 0.9022 |
| Gradient Ascent | 0.4568 | 0.5833 | 0.5131 |
| Random Labeling | 0.5184 | 0.6667 | 0.8241 |
| Disp | 0.3037 | 0.4167 | 0.8491 |
| HardDisp | 0.3034 | 0.4167 | 0.8401 |

**Phase 4, validation only.** Adding a retained-embedding loss to HardDisp raises retained mAP above no-repair, by 0.019 to 0.040 across the three budget 3R requests. The four baseline policies differ from each other by at most 0.0031 within a request and budget. For the four-image target, forgotten Rank-1 stays at 1.0, so that suppression is incomplete.

Details: [Phase 3 report](Docs/base_reproduction_report.md), [Phase 4 report](Docs/budgeted_baselines_report.md), [all result tables and figures](Results/README.md).

## Limits on what these results mean

- The endpoint is behavioral identity retrievability. It is not certified removal of training data, a privacy guarantee or a demographic fairness result.
- Overlap between CelebA and the VGGFace2 pretraining identities is unknown.
- The source paper's checkpoints and manifests could not be identified, so its tables are not numerically reproduced. See [deviations](Docs/reproduction_deviations.md).

## Repository layout

| Path | Contents |
|---|---|
| `Project_Core/` | Source, configs, scripts and tests |
| `Docs/` | Study design, protocols, deviations and phase reports |
| `Results/` | Result tables and figures copied from the local runs |
| `Project_Guides/` | Only the lock and gate JSON files that the code reads |

Not in this repository: CelebA images and manifests, pretrained weights, checkpoints and full run folders. Some documents mention local records such as handoffs, `Runs/` or `Logs/`, which also stay local.

## Setup

Requires Windows PowerShell, Python 3.12 and an NVIDIA GPU. Results were measured with torch 2.9.1 and torchvision 0.24.1 (CUDA 12.8).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Project_Core/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install --no-deps -e Project_Core
.\.venv\Scripts\python.exe -m pytest Project_Core/tests -q
```

The tests use synthetic fixtures, so they check the software and say nothing about face unlearning.

## Rebuilding the data and original models

1. Accept the terms on the [official CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), then save `img_align_celeba.zip` and `identity_CelebA.txt` in `Data/raw/`. The agreement restricts use to noncommercial research and limits redistribution, so these files are not shared here.
2. Run:

```powershell
.\.venv\Scripts\python.exe Project_Core\scripts\ingest_celeba_download.py
.\.venv\Scripts\python.exe -m face_unlearning.prepare_data prepare
.\.venv\Scripts\python.exe Project_Core\scripts\acquire_face_initialization.py
.\.venv\Scripts\python.exe Project_Core\scripts\run_original_seeds.py
```

Compare the prepared bundle with [`Results/data_bundle/hashes.json`](Results/data_bundle/hashes.json).

The Phase 3 and 4 runners check for the exact original checkpoints by SHA256, and those checkpoints are not published. GPU training may not reproduce the same bytes, so a rebuild on another machine may need its own checkpoint registration. That full rebuild has not been tested from this repository.

## Credits

- Base method: Zakharov et al., *Face Identity Unlearning for Retrieval via Embedding Dispersion*, WACV Workshops 2026.
- Adapted class weighting: Lu et al., *Machine Unlearning via Adaptive Gradient Reweighting and Multi-stage Objective Optimization*, CVPR 2026.
- FaceNet architecture: [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch), MIT license, kept in `Project_Core/src/face_unlearning/vendor/`.

No license has been chosen for the rest of this repository yet, so all rights are reserved.
