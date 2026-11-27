# Codebook for the Phase 6–7 result tables

All metrics are fractions from 0 to 1. Higher retained values are better; lower forgotten values are better. No table holds images, CelebA identity numbers or personal data.

## Keys

| Column | Meaning |
|---|---|
| `cell` | One target identity on one original model, for example `P6_high_s123_02`. The parts are stratum, original model (s42, s123, s2026, rot1, rot2, balanced) and request index. `K1_*_02_s42` cells come from the original request registry. |
| `stratum` | The target's training-image count group: high = 16, medium = 8, low = 4 images. On the balanced split every identity has 8 images. |
| `model`, `split` | Original model; `original`, `rot1`, `rot2` or `balanced` split |
| `arm` | The method in that row (see the list below this table) |
| `gamma` | Weight of the anchor term (0 for no repair). Chosen on validation from {0.01, 0.1, 1}. |
| `status` | `ok`/`selected`; `reference` (no repair); `no feasible candidate` (no gamma passed the validation feasibility rule; never imputed) |
| `run` | Path of the local run folder (not in this repository) |

The `arm` values are:
- `Original`;
- `no_repair` (the base: HardDisp forgetting only);
- `real_B25` (25 retained anchor images);
- `proxy_P25` (25 images of people outside the training set);
- `uniform_B3R` (297 retained images);
- `lu_weighted_B3R` (Lu-inspired weighting, an adaptation);
- `uniform_B3R_no_pilot`;
- `damage_count_B3R`, `count_only_B3R`, `shuffled_damage_B3R` (H_D comparators);
- `retrain` (retrained without the target).

## Metric names (`Results/phase6/test_endpoints.csv`, `Results/phase7/tables/master_test.csv`)

The pattern is `test_<view>_<subset>_<metric>`.

| Part | Values |
|---|---|
| view | `raw` (base gallery); `centered` (gallery mean removed); `cached_original_gallery` (queries from the updated model against the stored Original gallery); `ext_raw` and `ext_centered` (extended queries and the 2000-image distractor gallery) |
| subset | `forgotten` (the target); `retained` (the other 99 identities, macro average); `retained_high`, `retained_medium`, `retained_low` (retained count groups); `unseen` (800 images of identities outside training) |
| metric | `map` (macro mean average precision), `rank1`, `compactness` |

`*_minus_original` and `*_minus_no_repair` are paired differences within the same cell.

## Statistics tables (`Results/phase7/tables/`)

| Table | Contents |
|---|---|
| `claims_sensitivity.csv` | Per claim and scope: the frozen mean, bound and verdict; matching counts; two-stage bootstrap bound; sign-flip p; seed-sweep pass share; Holm level and verdict; margin ±0.001 |
| `paired_test.csv` | Per-cell paired differences for each frozen claim, with the forgetting-match flag |
| `exploratory_contrasts.csv` | Mean and two-sided 95% bootstrap CI for 10 contrasts × 12 metrics × 4 scopes |
| `per_group_test.csv` | Mean, SD and change from Original per arm, metric and stratum |
| `test_tolerance_check.csv` | Whether each selected endpoint still meets the feasibility tolerances on test |
| `validation_*` | Validation-only re-selection, near ties and validation-tier contrasts |
| Mechanism tables | `zero_loss_by_n`, `trajectories_selected_validation`, `covered_uncovered_validation`, `shared_shift_test`, `count_groups_test`, `allocations_by_group` |
| `attacks_*` | Attack tables |
| `compute_*` | Compute tables |

## Seeds

| Use | Seed |
|---|---|
| Frozen bootstrap | 60606 |
| Two-stage bootstrap | 70707 |
| Sign-flip | 70708 |
| Exploratory CIs | 70709, 70710 |
| Figure CIs | 80808 |
| Attacks | 66006 |
