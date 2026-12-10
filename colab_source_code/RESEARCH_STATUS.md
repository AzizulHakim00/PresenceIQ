# Research status

Development evidence. See the [checked results, archive fingerprints, and next milestone](results/README.md).

| Phase | Status | Key observation |
|---|---|---|
| V13.3A/B | Audited | Dataset/annotation alignment; near-duplicate candidates are not proof of leakage |
| V13.3C/C2 | Completed | Paired precision detection and calibration; confidence is a strong comparator |
| V13.3D1 | Candidate reviewed | W01, 100 frames, 2,322 boxes; second review pending |
| V13.3D2 R2 | Completed | 6 configurations; FP32 tracker MAE 1.88, FP16 1.19 on W01 |
| V13.3D3 | Completed | 36 counterfactual replays; confidence substitution reproduces 68 of the 69 unmatched-prediction difference |
| V13.3D4 | Completed | 114 evaluations; new-track threshold 0.35 MAE 0.49 with 8 FN; joint high/new 0.35 MAE 0.01 with 15 FN; count cancellation matters |
| V13.4 PATU V1 | Completed, negative clean ablation | 50 evaluations; P3 clean FP32/FP16 MAE 1.12/1.11, same as matched fixed 0.30 control; robust under selected synthetic perturbations but inferior to strong tuned B1 |
| V13.5A | Provisional repair | W02 original 100/100 marked reviewed but one copied layout; automatic alignment 2,254 boxes, 0/100 independently verified after repair |
| V13.5B | Completed | 4,081 current dataset records consistent; historical membership supported, not proven |
| V13.5C1 | Completed, negative score-only result | 20 evaluations on W02; all 12 score-only interventions preserve FP16 geometry/trajectory partition; B1 best numerical agreement |
| V13.5C2 | Completed | 32 factorial jobs; membership and geometry dominate W02 numerical instability |
| V13.5C3 | Completed | 40 mechanism localization jobs; ordering alone unchanged |
| V13.5C4 | Completed | 136 jobs; V2 trades unmatched reduction for ID disagreement |
| V13.5C5 | Completed | 188 jobs; V2.1 not consistently better than conventional controls |
| V13.6A | Completed | 560 frozen-policy replays, 800 paired frames, 4 additional groups; mixed results |
| V13.6B1 | Completed, limited | 16 exact image matches, 378 reference boxes; no trajectory GT |
| V13.6B2 | Preparation complete (reported) | 8 private tasks, human review pending |
| V13.7A MOT17 | Current, not executed | Permission checkpoint; 182 planned comparisons, 700 frames |

Numbers summarize the historical development evaluations; they are not new training or TrackEval runs during this repository organization. The model-assisted candidate annotations and repeated correlated frames limit the inference. No universal superiority of FP16 or PATU is established. Keep the three unknown visibility entries; do not coerce them into a class. Use group-separated development/validation/held-out temporal windows. W01/W02 are both video 001. Validation video 012; held-out temporal videos 006, 013, 017. Earlier image-level evaluation used these latter videos, so independent temporal evaluation is not fully unseen data. No named identity, face recognition or automatic attendance decisions.

[Latest V13.5–V13.7 update and run instructions](results/V13_6_7_README.md). W02 automatic alignment is not ground truth. FP32 is a reference comparator, not truth.


## FINAL-E1–E5 update (2026-12-10)

[Final evidence index, limitations, E5 metrics and verification](results/FINAL/README.md). E1–E3B complete; E4 numerical/tracker analysis complete, private visual review pending; E5 timing complete with no average speedup. E6 consolidation and manuscript next. Historical MOT17 permission checkpoint was not executed. This section supersedes the earlier 'current' phase label above.


## FINAL-E6 and publication curves (2026-12-10)

E6 reproduced (37 checks, 15 result tables); publication extension complete (22 figures, 11 CSV files including index/audit). See [manuscript evidence](../manuscript/README.md) and [final-stage source](final/README.md). E4 private visual review and independent temporal ground truth remain pending; no further GPU experiment planned.

All nine final-stage source/notebook pairs (E1, E2, E2R, E3A, E3B, E4, E5, E6 and publication) are now indexed under [final/](final/README.md). E3A/E3B are privacy-safe public variants requiring the original authorized plan files; other pairs match the original final code. The main and supplementary figure folders are complete, with 28 figure groups including E6 supporting evidence.
