# Verified development evidence

These tables summarize tracking on the 100-frame W01 candidate-development window. Anonymous tracks are evaluated against model-assisted, human-reviewed candidate annotations. W01 still needs an independent second review. Archive integrity was independently checked, and no tracking or training run was repeated for this sync.

| Stage | Evidence | Interpretation |
| --- | --- | --- |
| V13.3D3 | [36 counterfactual replays](V13_3D3/counterfactual_summary.csv), [precision comparison](V13_3D3/cross_precision_summary.csv) | All three replay gates passed. CPU and GPU FP32 matched here. FP16 ByteTrack had 127 false positives versus 196 for FP32, with eight false negatives in each. Confidence substitution accounted for 68 of the 69 false-positive difference in the follow-on intervention. |
| V13.3D4 | [114 completed evaluations](V13_3D4/completion.json), [mechanism results](V13_3D4/mechanism_results.csv), [conventional baselines](V13_3D4/conventional_baselines.csv) | B1's new-track threshold 0.35 reached count MAE 0.49 with eight misses. B2's joint high/new threshold 0.35 brought MAE to 0.01 but increased misses to 15. Counts can agree when extra and missed tracks offset each other. |
| V13.4 PATU | [50 completed evaluations](V13_4_PATU/completion.json), [head-to-head comparisons](V13_4_PATU/baseline_comparisons.csv), [score-stress results](V13_4_PATU/stress_sensitivity.csv) | P3 matched the fixed 0.30 B5 control at clean FP32/FP16 count MAE 1.12/1.11. B1 achieved 0.49 in both. Synthetic score perturbations give a sensitivity check. They do not establish deployment or hardware robustness. |
| V13.5A W02 | [Annotation instructions](../annotations/README.md#001_w02) | Original package contained 2,601 proposals. W02 was subsequently automatically repaired; no independent ground truth. W01 and W02 share video 001 and belong to development. |

[Uploaded archive inventory](UPLOADED_ARCHIVES.csv) records the SHA-256 and integrity checks for all four ZIPs. All 1,667 manifest-listed files passed. [Evidence provenance](EVIDENCE_PROVENANCE.csv) maps the exported tables to original member hashes. Keep the W02 HTML package, classroom frames, frame-level tracks and binary artifacts in private storage.

## Next milestone

1. Run V13.5C2 with the exact C1 archive on CPU; see [latest V13.5 results and instructions](V13_5_README.md). Design PATU V2 only after evaluating the factorial results.
2. Independently second-review both W01 and W02. Audit missing frames, invalid boxes, duplicate IDs within a frame, inconsistent track IDs and unknown visibility before upgrading the candidate labels.
3. Use video 012 for validation. Freeze the B0/B1/B2/B5 controls, the PATU candidate and the evaluation endpoints before testing temporal groups 006, 013 and 017. Report FP/FN, HOTA, IDF1, count MAE and real inference latency. Treat windows within a video as correlated. Earlier image-level experiments used some held-out video sources, so document data overlap when reporting temporal generalization.

## Historical research archive (V7.1–V11.4)

[Historical evidence and archive audit](historical/README.md) covers 14 supplied ZIPs (13 unique). It reconciles the core/overlap tracklet counts and preserves the provisional status of the old 50-frame W1 evaluation. W1 is distinct from the V13 W01 window; the newer results above remain unchanged.

## V13.5B–C2 update

[New evidence and next milestone](V13_5_README.md): provenance audit passed, score-only correction had no effect on W02 trajectories, and the C2 factorial source is ready but not yet executed. [New archive inventory](V13_5_ARCHIVES.csv).
