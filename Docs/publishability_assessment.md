> Exported copy. Links to `Runs/`, `Logs/` and `Project_Guides/` point to local research records that are not in this repository.

# Publishability assessment (Phase 7)

Date 2026-11-20. Based on [results_report.md](results_report.md) and [claims_to_evidence.csv](claims_to_evidence.csv).

## What can honestly be claimed

1. **Retained-image repair after embedding-dispersion unlearning works with very few anchors** (confirmed, E1).
   - 25 anchor images restore about +0.037 retained mAP over no repair, on unseen targets, models and splits, in every stratum.
   - The result holds under the hierarchical bootstrap and the sign-flip test, and in centered, distractor and unseen-identity views.
   - It recovers about two thirds of the 0.057 lost by forgetting.
2. **Proxy anchors from people outside the training set do as well as real ones** where both are feasible (P25 − B25 = −0.0004 pooled), with zero retained training images. This is an exploratory finding: E3 sits behind a closed gate and fails its matching rule. It is also not data-free.
3. **For medium-count targets, 25 anchors are non-inferior to 297 uniformly allocated anchors** at the 0.01 margin, under the frozen rule and under Holm across strata. This is the stratum-level pass the frozen spec allows. The medium interval is wide (detectable effect about 0.011).
4. **Negative results that stand on their own:**
   - Small anchors trail uniform B3R by about 0.012 on high-count targets.
   - Damage-guided allocation adds nothing (upper bounds +0.0012 and +0.0019 against the saved +0.005 effect).
   - The pilot adds nothing.
   - Retraining without the target barely changes its retrievability, so the benchmark measures suppression, not removal.
5. **Mechanism, descriptive**:
   - Forgetting moves all retained identities along a largely common direction.
   - Anchors remove most of that shift, including for identities that were never anchored.
   - Zero HardDisp loss occurs exactly where the m ≤ 1/(n−1) bound allows (all n = 4 runs, no n ≥ 8 runs).

## How strong

- **Moderate for E1.** There are 40–43 targets on 6 original models of one architecture and one dataset, at K = 1. Between-model variance is poorly estimated with six models.
- **Weak for anything about B25 matching B3R overall.** The pre-registered pooled claim failed, and its bound criterion is a near tie that flips under the hierarchical bootstrap and for 15 of 50 bootstrap seeds.
- **No evidence on low-count targets.** Only 5–9 cells are feasible. Where they are feasible, anchored arms forget clearly worse on test than no repair (+0.086 extended raw forgotten mAP for B25), so even the low-stratum C1 pass is a retention gain bought with weaker forgetting.

## What a reviewer will attack first

1. **The cached-gallery view.** With an Original gallery kept in deployment, anchored repair makes the target more retrievable again (+0.13 forgotten mAP; +0.33 for low targets). The method suppresses only when the gallery is re-embedded. This must sit in the main results, not a footnote.
2. **"Suppression, not removal."** Retraining without the target leaves it at 0.914 against 0.917, so the "forgetting" is driven by fine-tuning against a pretrained model that already knows the face. Relearning 100 steps on retained data alone brings forgotten mAP back to 0.38–0.44. A privacy framing would not survive review.
3. **Feasibility-driven missingness.** 53 of 291 cell-arms have no feasible gamma, concentrated in the low stratum. The 4-query feasibility check is noisy: 56–86% of low endpoints that passed on validation fail it on test (B25 6/7, P25 5/9, uniform B3R 4/6). A reviewer will ask why the selection rule was not built on extended queries. The declared extended-query rule changes 71 of 291 selections and, on validation, flips C2 to fail.
4. **Analysis plan timing.** The Phase 7 plan came after the Phase 6 release. The primary verdicts are the frozen ones, and all additions are labelled sensitivity (deviation 1), but this must be stated up front.
5. **Scope.**
   - One architecture (FaceNet with CosFace), one dataset (100 CelebA identities), K = 1, one proxy draw per target.
   - No budget ladder, K5 or K10 bridge.
   - Nothing comparable to the base paper's forget-set sizes. The published Zakharov et al. values are a reference panel only.
6. **Novelty of proxy anchors.** OrthoGrad and similar retain-free methods are close; Phase 8 must read them from the primary text before claiming novelty.

## Venue fit

A workshop paper or short paper framed as a careful negative-plus-positive study, along the lines of "few anchors repair most collateral damage, but suppression is shallow and gallery-dependent", is supportable. A main-track claim of efficient face unlearning with limited retained data is not, unless the work adds:
- a second architecture or dataset;
- larger forget sets;
- a selection rule that is stable for low-count targets.
