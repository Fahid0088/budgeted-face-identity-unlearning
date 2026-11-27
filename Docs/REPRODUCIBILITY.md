# Reproducibility package (Phases 5–8)

Checked 2026-11-20 on Windows 11, an RTX 4050 laptop GPU (6 GB), Python 3.12, torch 2.9.1 + CUDA 12.8.

## What a fresh clone can and cannot rebuild

| Item | From a fresh clone | Why |
|---|---|---|
| Unit tests (retrieval metrics, losses, splits, budgets, Phase 6 plans, Phase 7 statistics) | **Yes** | Synthetic fixtures |
| Synthetic GPU quickstart | **Yes** | `face_unlearning.smoke`; not a research result |
| Paper tables and figures (Phase 7 and the paper versions) | **Yes, from `Results/phase7/`** | The exported tables hold every value the figures plot |
| Phase 7 statistics (`analyze_phase7.py`) | No | Needs the local Phase 6 runs, the seal and the plan lock |
| Phase 6 grid, selection, release and attacks | No | Needs CelebA, the 6 trained originals and about 54 GPU hours. The checkpoints are not published, and the runners check them by SHA-256 |
| CelebA images and manifests | No | The CelebA agreement limits redistribution. Download them yourself (README, "Rebuilding the data") |

## Fresh-clone check

The local repository was cloned, and the files pending commit were copied in. The project's existing virtual environment was used with `PYTHONPATH` set to the clone's `Project_Core/src`, because disk space did not allow a second PyTorch install. A full `pip install` from `requirements-lock.txt` on a clean machine was **not** tested here.

| Check | Command | Result |
|---|---|---|
| Unit tests | `python -m pytest Project_Core/tests -q` | **Pass**: 140 passed |
| Synthetic quickstart | `python -m face_unlearning.smoke --device cuda` | **Pass**: 3 steps, 9 unique retained images, peak reserved 0.21 GiB |
| Environment diagnostics | `python -m face_unlearning.diagnostics` | **Pass**: CUDA operation on the RTX 4050 |
| Paper tables from exported evidence | `python Project_Core/scripts/phase8_paper_tables.py --analysis Results/phase7 --out <dir>` | **Pass**: all 6 tables identical to the paper copies (excluding the source comment line) |
| Paper figures from exported evidence | `python Project_Core/scripts/phase8_paper_figures.py --analysis Results/phase7` | **Pass**: all 12 figure-data CSVs byte-identical to the local paper run |
| Full Phase 7 analysis | `python Project_Core/scripts/analyze_phase7.py` | **Expected stop**: the plan lock and the Phase 6 runs are local-only |

## Commands, in order (local machine with data and runs)

```powershell
$env:PYTHONPATH = "Project_Core/src"
# Phase 6 (about 54 GPU hours; resumable; refuses changed inputs)
powershell -ExecutionPolicy Bypass -File Project_Core\scripts\run_phase6_all.ps1
.\.venv\Scripts\python.exe Project_Core/scripts/select_phase6.py --seal
.\.venv\Scripts\python.exe Project_Core/scripts/phase6_attacks.py rerun
.\.venv\Scripts\python.exe Project_Core/scripts/release_phase6_test.py --release
.\.venv\Scripts\python.exe Project_Core/scripts/analyze_phase6.py --release <release dir>
.\.venv\Scripts\python.exe Project_Core/scripts/phase6_attacks.py attack --split validation
.\.venv\Scripts\python.exe Project_Core/scripts/phase6_attacks.py attack --split test
# Phase 7 (CPU, about 3 minutes)
.\.venv\Scripts\python.exe -X utf8 Project_Core/scripts/analyze_phase7.py
.\.venv\Scripts\python.exe -X utf8 Project_Core/scripts/phase7_figures.py --analysis <analysis run>
# Phase 8
.\.venv\Scripts\python.exe -X utf8 Project_Core/scripts/phase8_literature.py
.\.venv\Scripts\python.exe -X utf8 Project_Core/scripts/phase8_paper_tables.py --analysis <analysis run> --out <dir>
.\.venv\Scripts\python.exe -X utf8 Project_Core/scripts/phase8_paper_figures.py --analysis <analysis run>
.\.venv\Scripts\python.exe -X utf8 Project_Core/scripts/phase8_export.py --dry-run
```

**A real pilot.** `run_phase6_plan.py --plan <plan> --only-cells <cell> --only-arms no_repair --limit 1` runs one Phase 6 grid entry, in about 1–2 minutes. It needs the prepared CelebA bundle and the original checkpoint. The Phase 6 plans list CelebA identity numbers, so they stay local; `make_phase6_design.py` regenerates them.

## Artifact schema (per run, `Runs/<kind>/<UTC>_<label>_<id>/`)

| File | Contents |
|---|---|
| `metadata.json` | Status, timing, config |
| `environment.json`, `pip-freeze.txt` | Environment snapshot |
| `source_hashes.json` | Source hashes |
| `console.log` | Console output |
| `summary.json` | Endpoint metrics, budgets, peak VRAM, entry key |
| `tables/` | Trajectory, updates and allocations |
| `validation_<step>/` | `per_query.csv`, `per_identity.csv`, `per_group.csv`, embeddings |
| `sealed_test/` | Embeddings written during the run, read only after the seal |

Phase 7 analysis runs add `tables/*.csv`, `stats/*.json` and `figure_index.json`, which records the source-table hashes.

## Compute and data card

| Item | Value |
|---|---|
| Hardware | 1× RTX 4050 laptop GPU (6 GB); peak reserved VRAM 0.91 GiB |
| Phase 6 compute | 53.8 GPU hours: 924 grid runs, 51 retrains, 26 attack reruns; median 148 s per no-repair run and 207 s per B25 run |
| Access budgets per run | B25 = 25 retained images; P25 = 0 retained + 25 proxy images; B3R = 297 retained; forget = the target's 4, 8 or 16 images |
| Validation use | gamma selection only, then sealed; test read once (Phase 6 release) |
| Data | CelebA (noncommercial research licence, no redistribution); 100 identities; images kept local |
| Pretraining exposure | FaceNet pretrained on VGGFace2; overlap with CelebA identities unknown |
| Model card | [original_checkpoint_card.md](original_checkpoint_card.md) |
| Dataset card | [dataset_card.md](dataset_card.md) |
| Limits | Identity suppression, not certified removal; count groups are not demographic groups; lowest count tested is 4 images |

## Lineage

Each step below records the input files it read, by their SHA-256 hashes:
1. Phase 6 runs, then the run manifest (`Project_Guides/phase06_run_manifest.json`, local).
2. The Phase 7 analysis (`stats/inputs.json`: 21/21 manifest hashes match).
3. The figure index (`figure_index.json`).
4. The export (`Results/export_manifest_phase8.json`).
