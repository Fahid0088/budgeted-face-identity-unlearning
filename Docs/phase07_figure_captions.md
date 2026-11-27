> Exported copy. Links to `Runs/`, `Logs/` and `Project_Guides/` point to local research records that are not in this repository.

# Phase 7 figure captions

Generated from `Runs/phase7_analysis/20261120T115627262701Z_phase7_figures_ba5729/figure_index.json` (analysis run `Runs/phase7_analysis/20261120T103601468441Z_phase7_analysis_d3c6f6`). Each figure is in `Runs/phase7_analysis/20261120T115627262701Z_phase7_figures_ba5729/plots/` as PNG (300 dpi), PDF and SVG, with its plotted values in `<name>_data.csv`.

**Figure 1, `p7_zero_loss_and_trajectories`.** (a) Share of post-pilot updates with zero HardDisp loss for every Phase 6 grid run, by target image count; zero loss is attainable only when m <= 1/(n-1). (b-d) Mean validation forgotten mAP over update steps for the selected endpoint of each arm, by target stratum. Validation only. Source tables: zero_loss_by_n.csv, trajectories_selected_validation.csv.

**Figure 2, `p7_budget_saturation`.** Test retained macro mAP for no repair, 25 proxy anchors, 25 real anchors and uniform B3R (297 images), by target stratum, on the base gallery and with distractors. Points are means over cells where the arm had a feasible gamma (missing cells not imputed); bars are 95% bootstrap intervals over cells. Dotted: Original. No intermediate budgets were run in Phase 6 (budget ladder cut before outcomes). Source tables: master_test.csv.

**Figure 3, `p7_forgetting_retention`.** Mean forgetting-retention path on validation for the selected endpoint of each arm (steps 20 to 500) and the mean sealed-test endpoint, in raw and gallery-centered views, by target stratum. Lower-right is better. Source tables: trajectories_selected_validation.csv, master_test.csv.

**Figure 4, `p7_covered_uncovered`.** Mean per-identity validation mAP change from the same cell's no-repair run, averaged within cell, for retained identities that had an anchor image and those that did not. Bars: mean over cells with 95% bootstrap interval; dots: cells. Validation only; exploratory. Source tables: covered_uncovered_validation.csv.

**Figure 5, `p7_paired_differences`.** Paired test retained-mAP differences per primary cell for the frozen contrasts, by target stratum. Hollow markers: pair fails the frozen forgetting match. Dashed: frozen margin. Cells without a feasible gamma for either arm are absent (not imputed) and count as unmatched in C2 and C3. Source tables: paired_test.csv.

**Figure 6, `p7_count_rotation`.** Test retained mAP change from Original by retained-identity count group, on the original split, the two count-rotated splits and the balanced split. The groups in rot1 and rot2 contain different people at the same counts. Few cells on the rotated and balanced splits (2-4); descriptive. Source tables: count_groups_test.csv.

**Figure 7, `p7_proxy_vs_real`.** Per-cell test retained-mAP gain over no repair for proxy anchors (zero retained images) against real anchors of equal count, for cells where both had a feasible gamma. Source tables: paired_test.csv.

**Figure 8, `p7_allocations`.** Mean retained training images allocated per identity at B=3R=297, by count group and allocator, for the validation-selected endpoints. Allocation is decided before any outcome. Source tables: allocations_by_group.csv.

**Figure 9, `p7_attacks`.** Attack results, mean over the nine pre-fixed attack cells (real B25 missing on one: no feasible gamma). Prototype: nearest-prototype identification with five forget images (after Ha et al.). Probe: logistic regression on training embeddings (after the Illusion of Unlearning paper). Relearning: SGD on retained images only. Declared adaptations in phase6_attacks.py. Source tables: attacks_by_method.csv.

**Figure 10, `p7_runtime_vram`.** Per-run wall time (box: quartiles; whiskers 1.5 IQR) and maximum peak reserved VRAM by arm over the 924 Phase 6 grid runs; the run spanning the laptop sleep and the run without a ledger row are excluded from wall time (deviations 16 and 17). Source tables: compute_by_run.csv.

**Figure 11, `p7_claim_sensitivity`.** Frozen one-sided 95% bootstrap bounds for C2 and C3 with the Phase 7 sensitivity analyses: two-stage bootstrap over original models then cells, and the spread of the frozen bound over 50 bootstrap seeds. The matching condition (at least two thirds of all cells matched, missing = unmatched) is printed. Source tables: claims_sensitivity.csv.

**Figure 12, `p7_shared_shift`.** For retained identities on the base test set: mean cosine between each identity's Original and updated centroid, mean centroid displacement, and the share of displacement explained by one common vector (1 = all identities moved together). Means over cells with 95% bootstrap intervals. Exploratory. Source tables: shared_shift_test.csv.
