# Results

Copies of measured evidence from the local run folders. Values are unchanged. Nothing here comes from synthetic checks.

| Folder | Source run | Data split |
|---|---|---|
| `phase2/` | `Runs/original_model`, `Runs/original_evaluation` | Validation selection, one test release per seed |
| `phase3/` | `Runs/base_analysis/20261020T111545284662Z_phase03_analysis_5b2fdc` | Fixed-endpoint test results and validation trajectories |
| `phase4/tables/` | `Runs/budget_analysis/20261023T150939381041Z_phase04_final_f2873e` | Validation only |
| `phase4/figures/`, `phase4/figure_data/` | `Runs/budget_figures/20261023T151239585750Z_phase04_figures_0ae3d1` | Validation only |
| `phase4/tables/component_profile.csv` | `Runs/budget_component_profile/20261023T150657386933Z_real_data_component_profile_613470` | Hardware profile, no research endpoint |
| `phase6/` | `Runs/phase6_test_release/20261119T175658440747Z_release`, `Runs/contribution_analysis/phase06_validation_endpoints.csv`, `Runs/phase6_attacks/*` | Sealed test, read once; validation endpoints; attacks |
| `phase7/tables/`, `phase7/stats/` | `Runs/phase7_analysis/20261120T103601468441Z_phase7_analysis_d3c6f6` | Statistics over the Phase 6 artifacts (test and validation, labelled per table) |
| `phase7/figures/` | `Runs/phase7_analysis/20261120T115627262701Z_phase7_figures_ba5729` | Figures with figure-data CSVs |
| `export_manifest_phase8.json` | SHA-256 of every Phase 6-7 copy and its source | |
| `data_bundle/` | Protocol and file hashes of manifest bundle `5579340b...f5d0dcac` | No image or identity rows |

Left out on purpose: CelebA images, manifests, tables that list identity numbers, checkpoints and full run folders.
