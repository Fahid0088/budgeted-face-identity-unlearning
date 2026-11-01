# Phase 3 base reproduction report

Client date 2026-10-20. **Complete as a bounded mechanistic base_adaptation with investigated fidelity limits.** This is not author-table numeric reproduction. Original/no-op, GA, RL, Disp and HardDisp ran on real CelebA. Three fixed K1 targets cover high/medium/low counts, from one original training seed 42. No contribution experiments were run.

## Measured fixed test endpoints

Fractions or cosine units, descriptive means across three different target identities with four test queries each. Retained query sets overlap heavily. These are not three training seeds or a robustness/uncertainty claim. Every declared endpoint is reported, not a favorable trajectory selection.

| Method | Forgotten mAP | Forgotten R1 | Head accuracy | Compactness | Retained mAP | Retained delta |
|---|---:|---:|---:|---:|---:|---:|
|Original|0.7465|0.9167|1.0000|0.5665|0.9022|+0.0000|
|GA|0.4568|0.5833|0.0000|0.9593|0.5131|-0.3891|
|RL|0.5184|0.6667|0.0000|0.6166|0.8241|-0.0781|
|Disp|0.3037|0.4167|0.0000|0.1338|0.8491|-0.0531|
|HardDisp|0.3034|0.4167|0.0000|0.1600|0.8401|-0.0621|


[Per-request test results](../Results/phase3/tables/test_endpoints.csv), [count-group deltas](../Results/phase3/tables/test_group_deltas.csv), [all validation trajectories](../Results/phase3/tables/validation_trajectories.csv), [optimization traces](../Results/phase3/tables/optimization_trajectories.csv), [resource profiles](../Results/phase3/tables/runtime_and_access.csv). Figures: [validation](../Results/phase3/figures/validation_trajectories.png), [test endpoints](../Results/phase3/figures/fixed_test_endpoints.png), [training losses](../Results/phase3/figures/optimization_losses.png). Each has PNG/PDF/SVG and exact CSV data; authored colors follow the nine-color theme. No raw face pixels appear in reports.

## Mechanism and discrepancies

All four adapted methods reach zero forgotten trained-head accuracy, but retrieval can persist. Low-count RL retains validation mAP1.000 and test mAP0.849/Rank1=1.000. Mean forgotten test compactness is0.566 Original,0.617 RL,0.134 Disp,0.160 HardDisp. This supports classification failure being distinct from cluster disruption.

For the low-count target, Disp/HardDisp last20 mean training loss is0, while validation mAP remains0.526/0.640 and test mAP0.678/0.695. HardDisp test Rank1 remains1.000. Zero training objective is not successful held-out forgetting. Four-image training and person-specific generalization are plausible contributors, not established causes. Count and identity are confounded in these three requests; balanced controls and more targets/seeds are required before a count-causal claim.

GA causes broad collateral damage: retained test mAP averages0.513 versus Original0.902, and forgotten compactness rises to0.959. Pilot GA25 between-identity validation cosine rises0.00023 to0.88771, centered variance falls0.99255 to0.11157. Main high-target GA50 reaches between-ID cosine0.97621 and variance0.02366. These support global directional collapse rather than selective dispersion. [Geometry diagnostics](../Results/phase3/tables/validation_geometry_diagnostics.csv) cover all requests. No smaller LR or favorable earlier checkpoint was substituted. Exact causal attribution among backbone/pretraining/margin/batch/head/BN differences remains unresolved; the source supplement also documents model-breaking baseline settings.

Disp/HardDisp mean mAP differs by only0.00023; this sample does not justify a reliable superiority claim. Retained mAP declines5.31/6.21 percentage points, which is material. No claim of negligible damage, allocator benefit or complete suppression follows.

## Source and implementation fidelity

Authoritative local proceedings SHA25689b562ee22ced8de46b3bc8a16c8c96e46b36135dd6be50b03b9473417910712: PDF4/Eqs5-8 (p1280),PDF5/S5.2-5.3 (p1281),PDF6/S5.5 (p1282). Supplement SHA2564a36be7ec8ce0b109a5cc9b50a1046edc841edb629e48bf7f8ad46644e496190,PDF1-2 selected gray rows. [Primary CVF page](https://openaccess.thecvf.com/content/WACV2026W/LENS-2026/html/Zakharov_Face_Identity_Unlearning_for_Retrieval_via_Embedding_Dispersion_WACVW_2026_paper.html), full prior audit, [current matrix](source_to_implementation.csv). Published-only numbers remain separate. Scoped Phase0 searches did not identify exact author unlearning code/checkpoints/manifests; this is not proof none exists today. No assumption that6GB cannot fit IResNet50 replaced an identified-artifact feasibility test.

Eq5: L2-normalized embeddings, distinct same-ID positives, no self/repeated-original pairing, positive hinge mean per valid anchor followed by valid-anchor mean. Eq6 uses maximum positive cosine. Singleton-only batches yield differentiable zero. Hand-derived gradients and independent NumPy calculus pass. AMP forward uses FP32 pair reduction. No retained embedding MSE in this phase.

GA minimizes negative CosFace Eq8: lr1e-5,50updates. RL Eq7 minimizes uniform-all100-label CosFace plus true retained-label CosFace at weight1: lr1e-4,25updates. Random labels may equal the true label. Disp/HardDisp: lr1e-4,m.2,1000updates,retain0. SGD m.9/wd.0005 inherit shared-optimizer wording; constant LR is an explicit assumption because a separate unlearning schedule is unspecified. No clipping; every update checks finite gradients/scaler. Equal search effort here means one source-derived config each and no hyperparameter/trajectory selection, not validation-optimal baselines.

Actual original is FaceNet Inception-ResNetV1/VGGFace2,512D/160px,existing CelebA alignment then center-square bilinear resize,(pixel-127.5)/128,CosFace0.2/32. Author uses IResNet50/Glint360K512D/CosFace0.4/64 and unknown exact preprocessing. Full backbone/BN affine trainable; running buffers fixed/dropout disabled; classifier frozen for dispersion and updated for GA/RL. Precise author BN/head/dropout code is unavailable, so these are declared adaptations.

Positive batch cap32; actual K1 sizes16/8/4 produce240/56/12 directed pairs. One flip view per distinct original per step; repeated steps do not create new unique images. Source sampler composition is unspecified and uses10target requests. Accumulation is not used. For n same-ID unit vectors, mean hinge >=max(0,m-1/(n-1)); bounds0.13333/0.05714 for n16/8 agree with measured last20 Disp losses0.13408/0.05744. This theoretical bound, derived from squared sum norm and hinge convexity, is explicitly separate from measurement in [training audit](../Results/phase3/phase03_training_vs_validation.csv). Four-image objective can reach0; nonzero high/medium loss is not itself failed optimization.

Validation/test each have fixed400-image leave-one-out galleries with3non-self positives; forgotten positives stay. Every updated checkpoint recomputes the full gallery. Source CFP/IJB-B/external retention differs. Local classification is trained CosFace-head accuracy with no inference margin, **not** author Table2 centroid accuracy, whose construction is under-specified. Eq10 defines compactness, not that classifier.

## Verification, costs and access

73 tests pass, and tested scientific source/test hashes remain unchanged. All15main runs and15 sealed test entries completed; identical original checkpoint and initial embeddings, paired image IDs/flips at shared steps, immutable split/request hashes, CPU checkpoint reload maxdiff0, fixed BN buffers/frozen heads verified. Test registry frozen before updated-model test; every endpoint included. Only original test embeddings reuse the sealed Phase2seed42 evaluation. No test tuning.

Independent NumPy AP/ranking agrees on exact four-thread FP32 cosine scores. Separately recomputed NumPy cosine/normalization changes near ties in collapsed GA by <1e-6: high-GA max individual AP difference0.000573, aggregate -9.02e-7; medium-GA max individual difference0.000513. Rank1 agrees; no rank inversions beyond measured numerical tie error. Saved research metrics were not rewritten. Default14-thread audit mismatch and case-sensitive SVG hex-check false positive were investigated, with failed software attempts preserved.

Final checks confirm source continuity, dependency lock, pip check, CLI help, palette and artifact hashes. No libraries installed. Commands/argv/stdout/stderr/config/environment/source/input hashes, seeds, optimizer/scaler/RNG/sampler checkpoints, JSONL/CSV and image/view traces are in runs and queue logs.

6225 main updates; synchronized optimization 500.89s, data/cache transfer 9.60s, validation 54.59s, summed run wall 613.33s; peak reserved 0.928GiB. Measured on RTX4050Laptop6GB after pilot, within main budget of1500s. Cache/evaluation profiles are separate; no full reference GPU model is retained.

[Access audit](../Results/phase3/phase03_training_access.csv) distinguishes byte verification, decoded optimization images and repeated views. Disp/HardDisp/GA read no retained training images. RL verifies all1104/1112/1116retained files, then lazily decodes the sampled subset for800views. Strict union-of-any-retained-byte-access must charge the entire verified pool, not only decoded images. RL is an unrestricted source baseline, outside a future finite-budget league. Phase4 must select rows before pixel hashing/cache; metadata-manifest reads and held-out evaluations are separate. Raw faces remain local.

Next: Phase4 budgeted baseline engineering, with validation-only matched-forgetting criteria and enforced access ledger before a measured pilot. HardDisp is prespecified, not selected as a proven winner. Other K1 requests,K5,seeds123/2026 and balanced-original condition remain later work. Unknown pretraining-person overlap limits claims to behavioral suppression, not certified removal/privacy/demographic fairness. No contribution grid has run.
