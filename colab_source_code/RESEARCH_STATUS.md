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
| V13.5C2 | Current, source ready | 32 planned factorial CPU replays; 12 reconstruction gates; results pending |
| PATU V2 / independent evaluation | Pending | Freeze policy and compare on additional video groups |

Numbers summarize the historical development evaluations; they are not new training or TrackEval runs during this repository organization. The model-assisted candidate annotations and repeated correlated frames limit the inference. No universal superiority of FP16 or PATU is established. Keep the three unknown visibility entries; do not coerce them into a class. Use group-separated development/validation/held-out temporal windows. W01/W02 are both video 001. Validation video 012; held-out temporal videos 006, 013, 017. Earlier image-level evaluation used these latter videos, so independent temporal evaluation is not fully unseen data. No named identity, face recognition or automatic attendance decisions.

[Latest V13.5 update and run instructions](results/V13_5_README.md). W02 automatic alignment is not ground truth. FP32 is a reference comparator, not truth.
