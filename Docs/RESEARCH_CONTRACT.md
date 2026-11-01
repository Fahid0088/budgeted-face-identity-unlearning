# Research contract v0.1
## Question and claim boundary
Question: at equal unique retained-training-image access and comparable identity suppression, does a short damage probe plus inverse-count allocation improve retained face retrieval, especially for identities with four training images?

The endpoint is behavioral face identity retrievability. A model retrained without an identity can still match it by generalization; suppression below retraining is not evidence of certified removal. Do not claim privacy certification, regulatory compliance, demographic fairness, or protection of one/two-image identities that were not tested.

## Two experiment tracks
A. Base method: source-audited Disp and HardDisp without retained embedding loss, plus Original, Gradient Ascent and Random Labeling controls. Preserve the paper's objectives and report every compute/data/architecture deviation. Numeric reproduction requires genuinely comparable source protocols.
B. Contribution: same original model, forget requests, update counts and losses across retained-data allocation policies; study allocation under explicit budgets. Adding a preservation loss changes track A and must be labeled accordingly.

## Fixed initial study design
100 identities, each with >=24 unique eligible photographs. Random identity assignment: 50 high (16 training images), 30 medium (8), 20 low (4). Hold out 4 validation and 4 test photographs per identity. Training=1120; validation=400; test=400. Balanced control=8 training images per identity, identical validation/test images; low group needs four additional training candidates. Groups and candidate lists are fixed in manifests. Balanced training is a distinct controlled training condition.

Delete K=1 main; K=5 secondary; R=100-K; B=2R,3R,4R. One training probe per retained identity is included in B. Remaining E=B-R slots use w_i=(max(0,loss_after-loss_before)+epsilon)/n_i**0.5. DIVIDE by sqrt(n_i); the multiplying wording in proposal p.9 is an error. Cap at n_i-1 extra slots, deterministic largest remainder, redistribute saturation. Random extra images within identities, no replacement. Log requested/actual allocations.

Pilot=20 updates, full contribution run=500 including pilot. Record actual behavior and validate these choices before freezing the protocol; these values are hypotheses, not proven optimal. Epsilon, retention gamma and tolerances are chosen with validation only and recorded with equal search budgets.

## Budget and comparator rules
Count the union of all retained training image IDs accessed for scoring, original-target caching, selection and updates. Reuse does not increase B; it still increases compute. Evaluation image accesses are separate, never used as retained optimization samples. Maintain both access and exposure counts.

Comparators: coverage-matched random, identity-uniform, count-only, damage-only, damage+count, shuffled damage, adapted class weighting, dispersion without repair. Original and retraining are reference controls. Full-retain protection is a diagnostic reference outside the constrained-budget league. Optional global random has a separate coverage protocol.

All selection-isolation comparisons share losses/optimizer/update sampling unless the comparison explicitly studies loss weighting. Distinguish sampling effects from weighting effects: uniform image sampling from different allocations implicitly changes identity exposure. Freeze the classifier during contribution unlearning; record BN/dropout policy and frozen parameter hashes.

## Evaluation and locking
Evaluation uses deterministic image transforms, immutable held-out query/gallery manifests and self-exclusion. Forgotten identities retain positive gallery matches. Compute all embeddings with the stated checkpoint; cached old-gallery evaluation is a separate deployment scenario. Report macro identity-level retrieval and per-count-group changes from Original, as well as absolute scores.

Compare forgetting-retention curves with fixed validation-defined tolerances. Never choose checkpoints, hyperparameters, plot subsets or deletion requests based on test outcomes. Run matched requests across methods, several requests per training-count stratum, and distinguish split/training/request/selection seeds. Preserve failed runs and deviations. Statistical resampling respects checkpoint and request dependence; queries from one request are not independent repetitions.

Record decisions in `decisions.md` before the main grid. If a hypothesis fails, report the failure and a bounded explanation. Publication suitability depends on actual evidence.
