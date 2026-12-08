# PresenceIQ — Colab research source archive

Versioned research code, separate from the Docker application in the repository root. This archive preserves the actual source of the three supplied Colab notebooks: 54 code cells, one exact duplicate, 53 distinct historical source/notebook pairs. Three subsequent standalone V13.5B/C1/C2 pairs are preserved byte-for-byte, for 56 total pairs. The original notebooks contained historical execution outputs; those outputs are not published here. Each replacement notebook has one code cell, the original source text, no outputs and no execution count. The paired Python file is the same source. No algorithm was rewritten in this archive.

## Start here

| Stage | Source | Role |
| --- | --- | --- |
| Dataset download, audit, training | [legacy/](legacy/) | Historical V4–V11.4.1 experiments and helper cells |
| Original validation | [V12.3–V13](v13/V12_3_V13_Original.ipynb) | Original one-cell experiment |
| Precision isolation | [V13.1](v13/V13_1.ipynb), [V13.2](v13/V13_2.ipynb) | Detector versus tracker precision |
| Offline reconstruction and sensitivity | [V13.2C R3](v13/V13_2C_R3.ipynb), [V13.2D](v13/V13_2D.ipynb), [V13.2E](v13/V13_2E.ipynb) | Replay gates and interventions |
| Dataset integrity | [V13.3A](v13/V13_3A.ipynb), [V13.3B R2](v13/V13_3B_R2.ipynb) | Labels, alignment, leakage candidates |
| Paired detection and calibration | [V13.3C test resume](v13/V13_3C_TEST_RESUME.ipynb), [V13.3C2](v13/V13_3C2.ipynb) | Frozen paired precision and offline calibration |
| Annotation | [V13.3D1](v13/V13_3D1.ipynb) | W01 annotation preparation |
| Tracking comparison | [V13.3D2 R2](v13/V13_3D2_R2.ipynb) | CPU/GPU comparison, candidate labels |
| Mechanism experiments | [V13.3D3](v13/V13_3D3.ipynb), [V13.3D4](v13/V13_3D4.ipynb) | Counterfactual replay and conventional baselines |
| PATU V1 | [V13.4 PATU](v13/V13_4_PATU.ipynb) | Prototype and stress tests; negative results retained |
| Annotation expansion | [V13.5A](v13/V13_5A.ipynb) | W02 automatic repair remains provisional |
| Training provenance | [V13.5B](v13/V13_5B_Provenance_Audit.ipynb) | Current dataset and historical records consistent |
| Numerical decision stability | [V13.5C1](v13/V13_5C1_Decision_Stability.ipynb) | Completed; negative score-only result |
| **Current: factorial decomposition** | [V13.5C2](v13/V13_5C2_Factorial_Decomposition.ipynb) | CPU replay of saved C1 outputs; not yet executed |

[Open current V13.5C2 in Colab](https://colab.research.google.com/github/AzizulHakim00/PresenceIQ/blob/main/colab_source_code/v13/V13_5C2_Factorial_Decomposition.ipynb). CPU runtime; upload the exact `PresenceIQ_V13_5C1_COMPLETE.zip`.

## Running the notebooks

1. Open the appropriate individual notebook in Google Colab. Read its editable settings and input requirements first.
2. Acquire the original licensed dataset and required weights/checkpoints through their authorized channels. Older cells may depend on files produced by earlier stages. Some legacy helper cells intentionally perform a narrow operation and are not complete pipelines.
3. Select CPU for offline replay and annotation preparation; GPU for the specified detector inference/training stages. Mount Drive when the code requires it. Do not run every historical revision sequentially: superseded cells are retained for provenance.
4. Upload the exact required private experiment archive(s) and optional compatible checkpoint, and preserve the generated outputs locally or in authorized private storage.
5. W02 automatic alignment is available in private storage. It is not ground truth; independent visual verification remains required. Do not use whole-frame copying as verification.

V13.5A reuses portions of the D1 implementation; its inherited header is preserved rather than silently corrected. It defaults to W02 preparation. Archive filenames in source are intentional and may require choosing the matching local file.

## Research record

- [Source manifest](source_manifest.json): exact Git object hashes and original notebook/cell positions.
- [Annotation records](annotations/README.md): W01 candidate JSON, W02 status, dataset credit and privacy boundaries.
- [Annotation audit summary](annotations/audit_summary.json) and [window plan](annotations/window_plan.csv).
- [Experiment archive fingerprints](experiment_archives.json): local artifacts required for reproduction; no result ZIPs or checkpoints are redistributed here.
- [Verified evidence and next milestone](results/README.md).
- [Research status and limitations](RESEARCH_STATUS.md).
- Run `python colab_source_code/validate_archive.py` from the repository root to check hashes, syntax, notebook/source equality and W01 review structure. This is a static audit, not a fresh Colab execution.

## Scope and safety

Research on anonymous window-local person trajectories and aggregate counts only. No named identity association or automated attendance decisions. Classroom images, video, consent documents, model weights and private checkpoints are not committed. Notebook execution can read/write configured local or Drive paths; review settings before running. Dataset license and code license are separate; the root project has not yet selected a software license.

[Latest V13.5 results and pending C2 instructions](results/V13_5_README.md). The three new source pairs are listed in the updated source manifest.
