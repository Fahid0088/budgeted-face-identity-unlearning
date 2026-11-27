> Exported copy. Links to `Runs/`, `Logs/` and `Project_Guides/` point to local research records that are not in this repository.

# Results report (Phase 7)

Date 2026-11-20. FaceNet with a CosFace head on 100 CelebA identities, one target identity per request (K=1). All numbers are machine-read from:
- Analysis run: [`Runs/phase7_analysis/20261120T103601468441Z_phase7_analysis_d3c6f6`](../Runs/phase7_analysis/20261120T103601468441Z_phase7_analysis_d3c6f6), tables and stats.
- Figure run: [`Runs/phase7_analysis/20261120T115627262701Z_phase7_figures_ba5729`](../Runs/phase7_analysis/20261120T115627262701Z_phase7_figures_ba5729).

Both are computed from the read-only Phase 6 artifacts. The plan is [phase07_analysis_plan.json](phase07_analysis_plan.json); its timing is disclosed in deviation 1 of [phase07_deviations.md](phase07_deviations.md).

**Evidence tiers.** Primary: 51 cells on the sealed test, read once. Comparator: 12 cells, H_D only. Development: Phase 5, validation only. Secondary: none run.

**Unit.** One target identity on one original model. Retained mAP is macro over the other 99 identities. "Bound" is the frozen one-sided 95% percentile bootstrap over cells (seed 60606, 10,000 resamples). Intervals marked [ , ] are two-sided 95% bootstrap intervals over cells and are exploratory.

## Input checks

- All 21 Phase 6 manifest inputs match their hashes.
- Reconciliation passes: 51 cells and 444 release rows (3 × 51 references plus 238 selected plus 53 with no feasible gamma); 924 of 924 grid runs.
- Recomputing the frozen claims from `test_endpoints.csv` reproduces `claims.json` exactly.
- Re-running the frozen validation selection gives the sealed choice in all 291 cell-arms.

## Primary endpoints

Fixed-sequence gatekeeping, pooled: **E1 confirmed, E2 fails, so E3 is not confirmatory.** E3 also fails its own frozen rule.

| Endpoint | Frozen claim | Pooled mean, bound, n | Frozen verdict | Hierarchical bound | Sign-flip p | High / Medium / Low |
|---|---|---|---|---|---|---|
| E1 | C1 real B25 − no repair (bound ≥ +0.01) | +0.0373, +0.0340, 40 | pass | +0.0321 | < 0.001 | pass / pass / pass |
| E1 | C1 proxy P25 − no repair | +0.0361, +0.0328, 43 | pass | +0.0318 | < 0.001 | pass / pass / pass |
| E2 | C2 real B25 − uniform B3R (bound > −0.01; matched ≥ 2/3) | −0.0067, −0.00996, 38 | **fail**: matched 31/51 | −0.0102 | 0.059 | fail / pass / fail |
| E2 | C4 real B25, extended forgotten, raw / centered (bound ≤ +0.05) | −0.0098 / −0.0084; bounds −0.0025 / +0.0003 | pass | +0.0005 / +0.0014 | < 0.001 | pass in all |
| E3 | C3 proxy P25 − real B25 | −0.0004, −0.0031, 40 | **fail**: matched 32/51 | −0.0043 | < 0.001 | pass / pass / fail |
| E3 | C3 proxy P25 − uniform B3R | −0.0065, −0.0089, 40 | **fail**: matched 30/51 | −0.0092 | 0.010 | fail / pass / fail |
| E3 | C4 proxy P25, raw / centered | −0.0128 / −0.0165; bounds −0.0045 / −0.0074 | pass | +0.0001 / −0.0049 | < 0.001 | pass in all |

**Per stratum.** The frozen spec lets a claim cover the strata that pass. With Holm over the three strata as a sensitivity, every frozen stratum-level pass survives; in particular the medium stratum keeps E1, E2 and E3. Medium C2 has a bound of −0.0097 at the Holm level and C3 vs real B25 has a hierarchical bound of −0.0099. Both pass, but only narrowly.

**How fragile each verdict is** (`claims_sensitivity.csv`, figure `p7_claim_sensitivity`):

- **C2 pooled** fails on matching under every variant. Its bound criterion is also a near tie.
  - The frozen bound passes by 0.00004.
  - The bound passes for 35 of 50 bootstrap seeds.
  - It fails under the hierarchical bootstrap (−0.0102) and the sign-flip test (p = 0.059).
  - It fails on primary-cell validation (−0.0107) and on validation pooled with the six development requests (−0.01003).
- **The matching failures differ by stratum.**
  - Among available pairs, matching holds for 31 of 38 (C2), 32 of 40 (C3 vs real B25) and 30 of 40 (C3 vs uniform B3R).
  - If the missing cells were counted as matched, all three would pass. The pooled fails are therefore driven by missing cells, mostly in the low stratum.
  - Low is not only missing cells: only 1 of 5 available C2 pairs, 3 of 7 C3-vs-real pairs and 1 of 6 C3-vs-uniform pairs are matched there.
- **High-stratum C2 and C3 vs uniform B3R fail robustly**: means −0.0121 and −0.0122, and no seed passes. Small anchors keep about 0.012 less retained mAP than uniform B3R on high-count targets.

## The repair gain in every view (E1, exploratory views)

Real B25 minus no repair, pooled. Proxy P25 is similar in every row; its values are in `exploratory_contrasts.csv`.

| View | Retained mAP change | Forgotten mAP change (positive = forgets less) |
|---|---|---|
| Raw, base gallery | +0.037 [+0.033, +0.042] | +0.013 [−0.020, +0.049] (4 queries) |
| Gallery-centered | +0.027 [+0.023, +0.030] | −0.100 [−0.143, −0.056] |
| Distractor gallery / extended queries, raw | +0.045 [+0.040, +0.050] | +0.010 [−0.004, +0.026] |
| Extended, centered | +0.034 [+0.029, +0.039] | −0.070 [−0.097, −0.044] |
| Unseen identities (utility) | +0.028 [+0.025, +0.031] | n/a |
| Cached Original gallery | +0.104 [+0.093, +0.115] | **+0.133 [+0.094, +0.178]** |

Reading this under the rule that a retention win with materially higher forgotten retrieval is not a win:

- **High and medium targets: a clean win in raw and centered views.**
  - Extended raw forgotten change: −0.007 [−0.022, +0.008] (high) and −0.005 [−0.021, +0.009] (medium).
  - Centered forgetting improves by 0.08–0.10.
- **Low targets: not a clean win.**
  - The 7 low cells with a feasible gamma show +0.086 [+0.049, +0.124] extended raw forgotten mAP for real B25, and +0.065 for proxy P25 over 9 cells.
  - On 4-query test mAP, 6 of the 7 real-B25 low endpoints fail the frozen feasibility tolerance against no repair.
  - **The low-stratum C1 pass is a retention gain bought with weaker forgetting.**
- **Cached Original gallery: not a win in any stratum.**
  - Anchors pull embeddings back toward the Original space, so queries from the updated model match the stored old gallery for the target again: forgotten +0.07 (high), +0.12 (medium), +0.33 (low).
  - A deployment that keeps an old gallery should not use anchored repair as the suppression mechanism.

## Achieved test forgetting at the validation operating points

The frozen feasibility rule was re-checked on test: forgotten mAP, Rank-1 and compactness against the same cell's no repair (`test_tolerance_check.csv`). The table counts selected endpoints that fail it.

| Arm | Fail on test | Where |
|---|---|---|
| real B25 | 6 / 40 | all low (6 of 7) |
| proxy P25 | 7 / 43 | 5 low, 2 medium |
| uniform B3R | 10 / 40 | 1 high, 5 medium, 4 low |
| LU-weighted B3R | 8 / 40 | 1 high, 2 medium, 5 low |
| uniform B3R, no pilot | 8 / 42 | 3 medium, 5 low |

Most failures are on 4-query forgotten mAP, where one rank swap moves mAP by about 0.03. Validation-chosen operating points transfer well for high targets and poorly for low targets.

Validation selection itself is stable to near ties: only 3 of 197 cell-arms with two or more feasible gammas have a runner-up within 0.001. It is not stable to the forgetting metric, though. The declared extended-query rule changes 71 of 291 selections and the centered rule changes 48. Under the extended rule, the validation C2 bound moves to −0.0112, which fails.

## Hypotheses and controls

| Question | Evidence | Verdict |
|---|---|---|
| H_A count-aware margin | Phase 5 only (development) | Failed; excluded |
| H_B saturation below 2R | B25 vs B3R on test: −0.002 in medium; −0.012 in high | Holds for medium targets only; not for high; untestable for low (feasibility) |
| H_C proxy anchors | C1 passes for P25; P25 − B25 = −0.0004 pooled; per-cell gains track each other (`p7_proxy_vs_real`) | Proxy anchors match real anchors where both are feasible, with zero retained images. Not data-free, since other people's faces are used. |
| H_D damage allocation | 11 comparator pairs: damage-count − count-only −0.0010 (bound −0.0039); − shuffled +0.0004 (bound −0.0009); − uniform +0.0006 | Fail again. Allocations differ (low-count identities get 3.4 to 4.0 images against 2.6 for high), but outcomes do not. |
| LU-inspired weighting (adaptation) | − uniform B3R −0.0021 [−0.0045, +0.0001] | No gain |
| Pilot | no-pilot − shared-pilot uniform B3R: retained +0.0004 [−0.0015, +0.0026]; extended forgotten −0.0019 | The pilot adds nothing measurable |
| Retraining without the target | − Original: forgotten −0.0025 [−0.0055, −0.0002]; retained +0.0003 | Retraining barely moves the target (0.914 vs 0.917). Retrievability comes from the pretrained model, so suppression here is not removal. |

## Mechanisms (exploratory, no causal claims beyond the controlled contrasts)

- **Zero loss follows the bound.**
  - All 276 runs with n = 4 hit zero HardDisp loss, on 89% of post-pilot updates on average. None of the 648 runs with n = 8 or 16 did.
  - This is exactly what the m ≤ 1/(n−1) attainability bound predicts at m = 0.2.
  - Low-count forgetting stays weak in absolute terms. No-repair extended forgotten mAP is 0.208 for low targets, 0.077 for high and 0.159 for medium. The Original values are 0.903, 0.818 and 0.847, in the same order.
- **Suppression generalizes to held-out images.** Extended-query forgotten mAP falls from 0.856 (Original) to 0.148 (no repair) pooled, so the effect is not confined to the four standard queries.
- **Repair works through a shared shift.**
  - Forgetting without repair moves the retained identities' test centroids a lot: cosine 0.80 to the Original, mean displacement 0.53. 71% of that displacement is one common vector.
  - Real B25 cuts the displacement to 0.20 (cosine 0.965), and the common share to 0.39. Proxy P25 and uniform B3R behave the same way (0.22 and 0.17).
  - On validation, identities without an anchor recover +0.0345 against +0.0394 for anchored ones. The difference is +0.0049 [−0.0003, +0.0106] over 40 cells.
  - Most of the repair therefore reaches identities that were never anchored, which is why allocation (H_D) has little to act on.
- **Damage follows people more than counts** (count-rotation figure; 2 to 4 cells per non-original split, so this is descriptive).
  - On the balanced split, every identity has 8 images but keeps its original group label. The original medium group is still the most damaged by no repair (−0.090, against −0.068 and −0.071).
  - On the original split the medium group is also the most damaged (−0.065, against −0.052 for high and low).
  - On rot1 and rot2 the ordering changes with the people assigned to each group.
- **Attacks** (9 pre-fixed cells, test):
  - Prototype target top-1: Original 1.00; no repair 0.03; real B25 0.19; proxy P25 0.14.
  - Linear-probe target accuracy: 0.64 / 0.39 / 0.00 / 0.03, in the same order.
  - Forgotten mAP after 100 relearning steps on retained data: 0.93 / 0.61 / 0.38 / 0.44.
  - Anchors make suppression more stable against the probe and against relearning, but the target is never removed.
- **Compute.**
  - Median wall time per run: 148 s (no repair) and 207–219 s (anchored and B3R arms).
  - Peak reserved VRAM is at most 0.91 GiB.
  - Maximum access per run: 25 retained (real B25), 25 proxy (P25), 297 retained (B3R arms), exactly as budgeted.

## Null results, interval widths and detectable effects

- C2 and C3 fail on the matching rule, not because a deficit was shown. Their failure does not show non-equivalence in the medium stratum, and a medium pass does not show equivalence beyond its margin.
Detectable effect means one-sided α = 0.05 and power 0.8 at the observed paired SD (planning formula in the frozen spec; post hoc).

- **Pooled**: C2 and C3 resolve 0.004–0.005 retained mAP, finer than the 0.01 margin.
- **High**: paired SDs are 0.004–0.007 (detectable 0.002–0.004). The 0.012 deficit against uniform B3R is well resolved.
- **Medium**: paired SDs are larger than planned, 0.0165 for C2 and C3 vs real B25, against 0.0095 in Phase 5. The detectable effect, 0.011, is about the size of the margin. The medium passes therefore rest on means near zero (−0.0018, −0.0013) more than on tight intervals.
- **Low**: only 5 to 9 pairs exist, so no stratum-level non-inferiority statement is possible either way.
- **H_D**: 11 pairs. The one-sided 95% upper bounds of damage-count minus count-only (+0.0012) and minus shuffled (+0.0019) exclude the saved +0.005 effect.

## Published reference panel

`tables/reference_panel_published.csv` holds Zakharov et al. (WACVW 2026) table values. They are a published reference only: a different forget-set size, retain benchmark and protocol. They are not compared with the local numbers.
