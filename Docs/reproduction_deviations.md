# Current reproduction classification and deviations

Current classification: **base_adaptation: mechanistic reproduction with investigated fidelity limits**. Real Phase2 training and Phase3 base runs are complete within their declared scope. No author numeric reproduction or contribution result. See [report](base_reproduction_report.md), [matrix](source_to_implementation.csv), [original provenance](original_checkpoint_card.md) and earlier deviations.

| Factor | Author protocol | Actual measured adaptation |
|---|---|---|
| Backbone/pretraining | IResNet50/Glint360K | Inception-ResNetV1/VGGFace2 |
| Embedding/input |512D; exact crop/norm unknown |512D/160px;center-square;fixed FaceNet standardization |
| Original objective |CosFace0.4/64 |CosFace0.2/32 |
| Original training |10epochs,SGD.001,batch128 |12epochs,backbone1e-5/head.01,batch16 |
| Requests |10targets,3forget sets |3K1targets across counts;one original seed42 |
| Dispersion batch |32CelebA |cap32;actual16/8/4 distinct originals |
| Dispersion |1000steps,lr1e-4,margin.2,retain0 |same equations/length/LR/margin/no retain |
| GA/RL |50/25updates,1e-5/1e-4,RLretain1 |source endpoints;GA global damage investigated |
| BN/head/dropout |exact code unavailable |BNbuffersfixed,affinetrainable,dropoutoff;Dispheadfixed,GA/RLupdated |
| Gallery |CFP/optionalIJB-B;external retention |400held-out LOO;forgotten positives stay |
| Classification |centroid protocol unclear |trained-head accuracy;no inference margin |
| Retained access |Disp0;RLprotection |Disp/Hard/GA0;RL hashes full retained pool;finite budgets later |

No hardware-capacity assumption replaced an identified-source feasibility test. Pretraining-person overlap remains unknown/plausible; claims concern behavioral suppression, not certified deletion. No accumulation/repeated views are counted as new distinct positives. Low-count training loss0 did not ensure held-out forgetting. Three targets confound identity and count; other requests/seeds/K5/balanced-original controls remain later requirements. No universal superiority or demographic fairness claim.
