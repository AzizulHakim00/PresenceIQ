# Final-stage reproducibility

| Stage | Python | Single-cell notebook | Status |
|---|---|---|---|
| E1 | [Source](E1/PresenceIQ_FINAL_E1.py) | [CPU](E1/PresenceIQ_FINAL_E1_CPU.ipynb) | Statistical consolidation complete |
| E2 | [Source](E2/PresenceIQ_FINAL_E2_FIXED.py) | [CPU](E2/PresenceIQ_FINAL_E2_FIXED_CPU.ipynb) | Fixed dataset audit complete |
| E2R | [Source](E2R/PresenceIQ_FINAL_E2R.py) | [CPU](E2R/PresenceIQ_FINAL_E2R_CPU.ipynb) | Reconciliation complete |
| E3A | [Public source](E3A/PresenceIQ_FINAL_E3A_PUBLIC.py) | [GPU](E3A/PresenceIQ_FINAL_E3A_PUBLIC.ipynb) | SCUT count-only transfer complete |
| E3B | [Public source](E3B/PresenceIQ_FINAL_E3B_PUBLIC.py) | [GPU/CPU](E3B/PresenceIQ_FINAL_E3B_PUBLIC.ipynb) | Restricted tracking transfer complete |
| E4 | [Source](E4/PresenceIQ_FINAL_E4.py) | [CPU](E4/PresenceIQ_FINAL_E4_CPU.ipynb) | Numerical/track count complete; private visual review pending |
| E5 | [Source](E5/PresenceIQ_FINAL_E5.py) | [T4](E5/PresenceIQ_FINAL_E5_GPU.ipynb) | Actual online timing complete |
| E6 | [Fixed source](E6/PresenceIQ_FINAL_E6_FIXED.py) | [CPU](E6/PresenceIQ_FINAL_E6_CPU_FIXED.ipynb) | Final audit complete |
| Publication | [Source](publication/PresenceIQ_PUBLICATION_CURVES.py) | [CPU](publication/PresenceIQ_PUBLICATION_CURVES_CPU.ipynb) | Figure generation complete |

All notebooks are single-cell with empty outputs. E1, E2, E2R, E4, E5, E6 and publication pairs are the exact original final versions. E3A and E3B public variants externalize the original compressed per-sample evaluation plans; all numerical code and original plan hash checks are preserved. The public variants passed syntax checks and their source/notebook hashes were verified, but were not rerun on GPU or independently tested with authorized dataset files.

## Private inputs (E3A/E3B)

The original private scripts contain compressed base64 plan constants. Researchers with authorized access to the original scripts can extract these into private files without executing the source using [extract_private_plan.py](extract_private_plan.py). Do not commit or redistribute the plan files. Supply the files directly in the configured `input_dir` (default /content). The original runners verify the decompressed plan's SHA-256, and the data/model hashes remain unchanged. Access to the original data, weights, fixture and audit archives is also needed.

- E3A: original `PresenceIQ_FINAL_E3A_STARTUP_FIXED.py`; constant `PLAN_B64`; file `PresenceIQ_FINAL_E3A_private_plan.b64`.
- E3B: original `PresenceIQ_FINAL_E3B.py`; constant `PACKED_PLAN`; file `PresenceIQ_FINAL_E3B_private_plan.b64`.

Authorization flags reflect the original scripts, not a grant of permission. Set them according to actual terms before running, use only authorized offline academic processing, and never publish private data, imagery, individual trajectories or model weights without permission. No additional experiment or retraining was performed during repository synchronization.

[Original source fingerprints](../results/FINAL/source_sha256.csv) · [Final E6 results](../results/FINAL/E6/) · [Manuscript figures and curves](../../manuscript/README.md).
