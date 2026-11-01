# Lu-inspired weighting source trace

Client date 2026-10-23. Primary artifact: local CVPR2026 PDF, SHA256 `e12b7fad202ed8993f07b112248e8d74e0300c2427b7b8729ccea14313a5a986` (11 PDF pages). Relevant text/equations inspected on PDF3-5, proceedings39405-39407. CORRECTION: Lu also includes a face-unlearning application in Section5.2, PDF8/p39410, using10 highly-confusable VGGFace2-Top100 identities. The proposal's statement about face experiments is correct. The earlier note overlooked the applications section; it is preserved in source_snapshots for audit. No numeric experiment or implementation setting changed.

| Component | Primary equation/page | Implemented adaptation |
|---|---|---|
| Class protection | Eq5,PDF4/p39406: min over model, max simplex retain-class policy, image-mean weighted retained loss | Replace supervised classification loss with squared distance between current/original normalized embeddings on selected retained faces |
| Policy | Eq6,same page: softmax((alpha+Gumbel)/tau) | Same stochastic Gumbel-Softmax; tau1 is a local fixed choice, not attributed to the paper |
| Attacker | Eq7,same page: alpha ascent on retain loss | Compute gradient using detached current batch embedding errors; policySGD ascentLR0.1; no extra images or global retained scoring |
| Defender | Eq8,same page: stop-gradient policy for retained model gradient | Updated policy is detached before multiplying retained embedding errors |
| Scale | Source policy sums1 acrossR | Multiply weights byR so the uniform policy has weight1; a declared scale change that keeps gamma comparable across uniform/Lu |
| Forget objective | Original method has its own objectives | Replace with HardDisp Eq6, fixed500totalupdates; this is not Lu's original complete method |
| Gradient orchestration | Lu Eqs9-13,PDF4-5: rectification, smoothing and dynamic objective combination | Omitted; use the same SGD and fixed gamma grid as allocation baselines |

Loss: mean_i ||normalize(z_i)-normalize(z0_i)||², with sum across512coordinates, then image mean. Lu uses mean_i [R*pi_class(i)*distance_i]. Static z0 is generated from the ORIGINAL checkpoint with the same canonical/flipped input view used by the update. Temperature, policyLR, normalization and embedding objective are adaptations.

Isolation: `lu_weighted` calls the identity-uniform selector with the identical seed, selected ID set, ordering, retained sampler and gamma candidates. Only the loss policy changes. Every image used for policy updates is already in B. No additional validation or full-pool image access is used to train the policy. Image-uniform sampling has identity probability allocation_i/B; no implicit identity weighting is hidden or corrected away. Actual weights and exposures are logged.

This comparator tests a Lu-inspired class-weighting mechanism within the face-retrieval preservation loss and fixed access budget. It cannot support a claim of faithful Lu reproduction or outperforming Lu's complete method.
