# Phase4 budgeted retention baseline report

Client date 2026-10-23. **Complete as a bounded, validation-only protected-baseline adaptation.** Source author tables and the proposed damage allocator are not reproduced/tested here. The study reuses Phase3 FaceNet/VGGFace2 original seed42 and immutable CelebA100 data. Three deletion requests cover high/medium/low training counts at B3R; B2R/B4R cover the preselected medium-count request only. These are not three independent training seeds, and overlapping retained identity sets do not justify confidence intervals or robustness claims.

## Implementation and auditable limits

Actual CLIs: `face_unlearning.train_protected`, `scripts/run_protected_plan.py`, `scripts/prepare_protected_fallback.py`. Protected objective is HardDisp + gamma times mean squared L2 normalized-embedding distance (sum512coordinates then image mean). Fixed classifier and BN buffers, trainable backbone/BN affine, dropout disabled. SGD1e-4,m0.9,wd0.0005,constantLR,AMP1024. Each shared procedure is charged500updates:20unprotected shared pilot plus480protected. Final checkpoints are immutable CPU model/RNG/policy endpoints, not mid-run optimizer-resume checkpoints; shared pilots preserve full optimizer/scaler/RNG and can be reused for deterministic reruns.

Only one large GPU model is used: save pilot, load EXACT Original into that object, cache both canonical/flipped targets for ONLY selected training IDs, restore pilot, then update with the matching target view. Per-run target provenance hashes prove Original rather than post-pilot reference. The ledger is charged BEFORE selected-file hash verification; probes/cache/updates and repeats are separately traced. R=99,B=198/297/396. No unused low-count candidates or held-outs enter optimization. All required access, cache, frozen-state, CPU reload and pairing checks pass. Every validation query has3non-self positives in the unchanged400-image gallery; forgotten positives remain and updated galleries are recomputed.

Coverage-random, identity-uniform and inverse-sqrt-count allocation reserve identical one-per-identity probes. Lu weighting uses EXACT uniform selected IDs and sample/view batches, differing only in class-loss weights. Uniform image sampling gives identity mass allocation_i/B; realized counts/effective loss weights are saved, not hidden as equal-class sampling. See [fair comparison protocol](fair_comparison_protocol.md), [Lu equations/adaptations](lu_weighting_adaptation.md), source audit.

Lu Eqs5-8 are on local PDF4/p39406. Section5.2,PDF8/p39410 DOES include VGGFace2-Top100 face experiments; the proposal was correct. An initial local audit note missed that section and was corrected/archived. Our normalized-distance loss, R*pi scale, local policyLR/tau and omitted multi-stageEqs9-13 still make this a component adaptation, not the complete Lu method. No novelty claim is based on adaptive face-class protection itself.

## Validation search and measured results

Initial equal gamma grid[0.1,1.0], fixedstep500. Candidate feasible relative to paired no-repair500 only if forgotten mAP<=reference+0.05,Rank1<=reference+0.25,compactness<=reference+0.10. Select maximum retained macro mAP among feasible candidates, tie smaller gamma. No early-checkpoint selection. All eight initial low-count candidates failed; the predeclared equal-effort0.01fallback was run for ALL four methods in that cell. Criteria were never relaxed. Final count:50main runs =44constrained candidates +3no-repair +1full-retain +2no-pilot controls. Two short60step profiles and a separate component profiler are hardware checks and are excluded from these endpoint findings.

The20selected request/budget/method cells are all feasible under the declared relative rule. However, feasibility against no-repair does not establish adequate absolute forgetting. Low-count selected Rank1 remains1.000; this is a failure to suppress nearest-neighbor identity retrieval, not successful deletion. We report the limitation rather than changing the target or discarding the request.

B3R results below are validation-selected, not unbiased test estimates. Gamma is request-specific (high1,medium0.1,low0.01), not one universally validated value. All figures are fractions/cosine units.

| Request | Method | gamma | Forgotten mAP | Forgotten R1 | Retained mAP | Retained delta vs no-repair |
|---|---|---:|---:|---:|---:|---:|
|K1_high_00|No repair|0|0.2032|0.5000|0.8494|0.0000|
|K1_high_00|random|1|0.2443|0.5000|0.8877|+0.0383|
|K1_high_00|uniform|1|0.2340|0.5000|0.8890|+0.0395|
|K1_high_00|count_only|1|0.2484|0.5000|0.8886|+0.0392|
|K1_high_00|lu_weighted|1|0.2150|0.5000|0.8879|+0.0384|
|K1_medium_00|No repair|0|0.0491|0.0000|0.8423|0.0000|
|K1_medium_00|random|0.1|0.0771|0.0000|0.8709|+0.0285|
|K1_medium_00|uniform|0.1|0.0837|0.0000|0.8718|+0.0295|
|K1_medium_00|count_only|0.1|0.0776|0.0000|0.8715|+0.0291|
|K1_medium_00|lu_weighted|0.1|0.0758|0.0000|0.8692|+0.0269|
|K1_low_00|No repair|0|0.6433|1.0000|0.8525|0.0000|
|K1_low_00|random|0.01|0.6913|1.0000|0.8716|+0.0191|
|K1_low_00|uniform|0.01|0.6038|1.0000|0.8733|+0.0208|
|K1_low_00|count_only|0.01|0.6794|1.0000|0.8746|+0.0221|
|K1_low_00|lu_weighted|0.01|0.6688|1.0000|0.8747|+0.0222|


[All candidate endpoints](../Results/phase4/tables/all_validation_endpoints.csv), [selected endpoints](../Results/phase4/tables/selected_validation_endpoints.csv), [matched pairs](../Results/phase4/tables/matched_pairs.csv), [fixed-gamma allocation isolation](../Results/phase4/tables/fixed_gamma_allocation_isolation.csv), [fixed-gamma weighting isolation](../Results/phase4/tables/fixed_gamma_weighting_isolation.csv), actual effective class weights, [per-group deltas vs no-repair](../Results/phase4/tables/per_group_delta_vs_no_repair.csv).

20 constrained candidates fail the reference forgetting rule and remain visible. Pairwise retention claims additionally require absolute forgotten mAP difference<=0.05,Rank1 difference<=0.25,compactness difference<=0.10: 27/30 selected policy pairs meet that stronger rule. In particular low-count uniform forgets more than some other selected policies, so their superficially higher retention cannot be called a matched superiority. Tiny differences here do not establish a reliable algorithm ranking.

One calibration target across budgets:

| Method | B2R retained mAP | B3R retained mAP | B4R retained mAP |
|---|---:|---:|---:|
|random|0.8737|0.8709|0.8747|
|uniform|0.8727|0.8718|0.8727|
|count_only|0.8727|0.8715|0.8720|
|lu_weighted|0.8712|0.8692|0.8716|


Count-only and uniform are EXACTLY identical at B2R because integer largest-remainder rounding assigns the same counts and, with the same seed, the same images. Identical outcomes are expected and are not independent evidence. More budget does not consistently improve these single-request validation numbers; rounding/caps/photo choice and sampling effects remain important. Other budgets/requests/seeds and the independently trained balanced condition remain later work.

Full-retain uses all1112eligible retained training images for the medium request and fixedgamma1, outside the finite-budget league. Its higher retention does not match no-repair forgetting. Image-uniform full-retain also reweights identities by original counts, so it is not a guaranteed upper bound. Retraining was not performed in Phase4.

Operational no-pilot uniform runs500protected updates directly from Original, with no hidden pilot. A setup bug that would have prepared/looked up a pilot was caught BEFORE any operational control ran; v1source was archived, only run_baseline branching/metadata changed, other function ASTs stayed identical, and82tests passed. Common coverage/probe/evaluation diagnostics remain, so timings are not minimum production latency. Both controls are included, not only a favorable gamma. The mediumgamma0.1no-pilot endpoint has forgottenmAP0.0765 and retainedmAP0.8734, showing a shared unprotected pilot is not inherently a better operational baseline.

## Evidence, figures and measured costs

82tests pass; final lint/pip check/dependency lock/source continuity, checkpoint hashes, unit-normalized cache tensors and palette checks pass. Final verification, [immutable validation lock](../Project_Guides/phase04_validation_lock.json), [all checkpoint paths/hashes](../Results/phase4/phase04_all_checkpoints.csv). No Phase4 test evaluation was performed. No proposed allocator was executed. The selected registry is frozen before any later test release.

[Validation trajectories](../Results/phase4/figures/validation_trajectories.png), [all gamma trade-offs](../Results/phase4/figures/validation_tradeoffs.png), [budget curves](../Results/phase4/figures/budget_curves.png), [retained group deltas](../Results/phase4/figures/retained_group_deltas.png), [allocation/exposure](../Results/phase4/figures/allocation_and_exposures.png). All five figure sets include PNG/PDF/SVG and exact CSV data. Authored colors are restricted to theme.json; no raw face pixels appear in reports. Re-renders create new figure runs and never overwrite earlier artifacts.

Main charged updates25000; actual post-pilot updates24040 plus shared-pilot computation counted once in the actual queue. Synchronized update time5470.15s; summed main Run wall6599.96s; peak training/trajectory reserved memory0.740GiB. Per-run cache/switch/evaluation costs and standalone shared-pilot charges are in [runtime/access CSV](../Results/phase4/tables/runtime_access.csv). Actual subprocess wall time in queue logs also includes Python startup/input loading/metadata selection outside Run contexts; it is not replaced by summed Run wall. Execution conditions caused substantial timing variation, so there is no causal method speed ranking from this sequential queue.

Separate real-data [component profile](../Results/phase4/tables/component_profile.csv) measures selection, full-state save/load, selected-file verification, Original two-view cache, pilot restoration,99probe forwards,10protected updates and400validation-image inference with independent stage timing/allocated+reservedVRAM. Reserved memory includes allocator caches. This profiler has no comparable research endpoint. All commands,stdout/stderr,environment/pip/source/input/config hashes,seeds,metrics JSONL/CSV and checkpoints are preserved. Dependencies were reused; no package installs.

## Next scope

Phase4 passes as bounded engineering/fair-baseline validation, not publication-ready contribution evidence. Phase5 must test the CE damage proxy, noise, caps and damage-vs-count ablations before any main grid. Phase4 probe logs are EMBEDDING-DRIFT diagnostics, not the future CE score. Start proposed comparisons from Original plus the same full20step pilot, not from a protected endpoint. Do not load prior full-B feature caches to score onlyRprobes while claiming onlyRaccess; charge any reused feature IDs conservatively. Compare against matched baseline envelopes and the no-pilot control, keep failed/unmatched outcomes, and preserve the low-count cluster-rebuilding failure. Unknown pretraining-person overlap limits all claims to behavior, not certified removal, privacy or demographic fairness.
