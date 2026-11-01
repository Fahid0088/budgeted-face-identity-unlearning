# Core implementation
`src/face_unlearning` is installed editable in the project-local .venv.

Implemented: manifest-backed data preparation; exact chunked retrieval/compactness metrics; source-formula Disp/HardDisp losses; retained embedding loss; capped allocation/selectors and access ledger; FaceNet Inception-ResNetV1 and legacy ResNet18 encoders with CosFace head; original-model training; Phase3 base-method and Phase4 protected-baseline runners; deterministic seeding; per-run provenance/failure logging; locked plotting theme; CUDA diagnostics and a clearly labeled synthetic integration check.

`configs/`: data protocol, training and unlearning plans, separate published-reference settings, and the single authoritative palette.
`scripts/`: acquisition, run queues, analysis, plotting and persisted verification.
`tests/`: hand-computed scientific fixtures, retrieval, loss, split, budget and artifact/theme checks.

Not implemented yet: the Phase5 damage probe, the damage-guided allocation experiment, the paired main grid and its statistical analysis. `budget.py` holds the allocation rule only; no result for it exists.
