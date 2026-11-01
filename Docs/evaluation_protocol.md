# Fixed data and retrieval protocol

Protocol celeba100-v1; reduced-compute adaptation, not the paper's numeric gallery/model protocol. Real evidence is linked in phase01_gate.json.

## Seeds, candidates and groups

Canonical config: Project_Core/configs/data_protocol.json. Selection42003 uses identity_selection and candidates:identity namespaces; split 42001 uses group_assignment and partition:identity; request 42002 uses K:group plus repetition/block offset. Derive integer seeds with SHA256(seed:namespace). Training seeds remain42, 123, 2026. The earlier draft split 42 changed before any real data/model result to distinguish numeric seed roles; study.yaml agrees. Later unlearning selection needs independent recorded namespaces/seeds.

Select100 identities with>=24 independent eligible components each. Pick24images per identity and permute into16training candidates, 4 validation, 4 test. Independently random group assignment gives50high*16, 30medium*8, 20low*4 actual training images=1120. Balanced8per identity=800. Both conditions use the identical400validation and 400 test images/groups/gallery order. High balanced training is nested in imbalanced; low imbalanced is nested in balanced. Unused low-count candidates are never additional retained training samples. Balanced8 is a separately trained condition.

Immutable bundles under Data/manifests/celeba100_<SHA256>/ contain candidates.csv, groups.csv, train_imbalanced.csv, train_balanced.csv, validation.csv, test.csv, validation_queries.csv, validation_gallery.csv, test_queries.csv, test_gallery.csv, requests.json, protocol.json, hashes.json. Candidate fields include IDs, group, relative path, content/pixel/perceptual hashes, cluster, dimensions, index, role. Full byte hashes bind file lists and source label/provenance/config/inventory hashes. Manifest bytes exclude timestamps. Reuse byte-identical bundles; changed existing bytes fail without overwrite. A full cached repeat verifies the same bundle, not merely an in-memory second serialization.

## Deletion registry

Nine primaryK1 and nine secondaryK5 requests:3 for each high/medium/low stratum at eachK. EachK5 request takes all 5 targets from one stratum. WithinK/stratum, shuffle IDs once and slice disjoint K-sized blocks. Records carry seed, namespace, repetition, split hash, forgotten IDs, retained complement and forgotten training counts for both conditions; join groups.csv for retained counts. AcrossK/checkpoints targets may overlap. Reuse matched requests across methods; do not select photogenic/easy targets. Shared-checkpoint requests are not independent model replicates. OptionalK10 needs a separately declared registry.

## Query/gallery

Validation independently uses its400held-outs as queries and gallery; test independently uses its400held-outs. No validation/test/training component overlap. Query and gallery lists are identical within a split. Exclude canonical image ID self:3positives and 396negatives perquery, 399 eligible entries.

Evaluate all 400 queries against the SAME full400gallery for every method; forgotten positive gallery identities remain present. Aggregate forgotten/retained query subsets afterward. Both query and gallery embeddings use the evaluated checkpoint and deterministic transforms. Cached Original galleries are a separate deployment experiment. Phase 2 locks preprocessing; no training augmentation during evaluation.

Validate unique IDs, consistent overlapping-ID labels, matching dimensions, finite nonzero embeddings and positive counts. IDs/labels are canonical strings. Reject no-positive queries; never drop them or invent AP. Duplicate content is removed by manifests; metric code excludes image ID only. Validator independently recomputes near-copy neighbors rather than trusting cluster annotations.

## Metrics and leakage boundary

L2-normalize float32 embeddings. Exact cosine=normalized dot product; sort descending with stable ties following immutable gallery order. Rank1=first eligible relevance indicator. AP=mean precision at every relevant rank, denominator ALL eligible positives; no truncation/interpolation. Report query means but primary macroRank1/mAP average withinidentity then equally acrossidentities.

Similarity uses CPU row chunks(default128), not a large full GPU matrix. Compactness=identity-macro mean normalized cosine across unordered distinct pairs; singleton identities skipped, all-singleton input rejected. Equivalent sum-vector calculation avoids pair-matrix allocation.

Paired group_deltas requires matching Original/current identities and query counts. Report Original, absolute current, and signed current-minus-Original values for all/forgotten/retained scopes and countgroups. Negative retained delta is collateral decline. Empty groups omitted, not zero-filled. Behavioral suppression does not certify training-data removal, privacy or demographic fairness.

Tests include hand AP0.5, 29/36, stable-tie7/12; independent float64 NumPy rankings plus scikit-learn AP; chunk invariance; macro weighting; self/overlap/duplicate/no-positive cases; explicit compactness pairs; paired group deltas and invalid-data rejection. These are software fixtures, not face research findings.

Never use test feedback to select identities, requests, exclusions, hyperparameters, checkpoints, tolerances or plot subsets. Freeze validation-selected choices before test. Resampling respects shared checkpoints and paired requests;400 queries are not400independent experiments. Hash-neighbor auditing does not certify all semantic photo-session independence.

## Commands

Use the exact completed commands and immutable bundle in handoffs/phase_01.md. CLI supports inspect/inventory/prepare/validate and --help. Default source scope is the explicitly selected flat image root; nested extraction copies are reported. Keep raw faces local and never edit published bundles.
