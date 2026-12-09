# Research update: V13.5C2 through V13.7A

## Status as of 2026-12-09

| Phase | Status | Evidence |
|---|---|---|
| V13.5C2 | Complete | [32 factorial jobs](V13_5C2/selected_job_metrics.csv); confidence alone unchanged; membership/order greatly reduces unmatched observations, geometry resolves ID-partition errors, combined geometry and membership matches FP32. |
| V13.5C3 | Complete | [40 mechanism-localization jobs](V13_5C3/selected_job_metrics.csv); ordering alone unchanged; donor additions and source drops have different effects. Sparse geometry corrections are conditional on full membership correction, not a deployable selective verification result. |
| V13.5C4 | Complete | [136 jobs; 8 gates](V13_5C4/status.json); [macro means](V13_5C4/macro_means.csv). At 20% PATU V2 reduces mean unmatched from 37 to 22, but raises ID-partition disagreement from 4.5 to 10. |
| V13.5C5 | Complete | [188 jobs; 20 gates](V13_5C5/status.json); [macro means](V13_5C5/macro_means.csv). At 20% V2.1 has 35 unmatched and 4.5 ID disagreements; initialization-aware periodic 17.25 and 4.0. No consistent algorithm superiority. |
| V13.6A | Complete | [560 cross-video jobs](V13_6A/status.json); 20 historical gates; [macro means](V13_6A/macro_means.csv), [video-level primary means](V13_6A/video_baseline_primary_means.csv), [audit summary](V13_6A/independent_audit_summary.json). |
| V13.6B1 | Complete, limited subset | [Raw detector summary](V13_6B1/raw_summary.csv), [primary tracker summary](V13_6B1/tracker_primary_summary.csv): 16 exact JPEG matches, 378 person boxes, four windows, three groups; no trajectory labels. |
| V13.6B2 | Preparation only | [Status](V13_6B2/status.json); user log reports eight private tasks, 800 frames; 0 submitted reviewed frames. No temporal accuracy scores. |
| V13.7A | Source ready; not executed | [Status](V13_7A/status.json), [protocol](V13_7A/protocol.json), [instructions](V13_7A/README.txt). User reached permission gate; no MOT17 download or inference reported. |

## Interpretation

C2–C5 used video 001 for development only. C6A added 800 frames across videos 006, 012, 013 and 017 (four groups, eight windows; B0/B1). Video 012 was additional development and the others had been used in detector evaluation. At the primary 20% budget, mean unmatched/ID-partition disagreement: FP16 2.8125/6.5625; V2 2.75/6.5625; V2.1 2.4375/6.625; initialization-aware random 1.70833/4.29167. The latter's apparent advantage is concentrated in a particular schedule and sequence. At the secondary 30% budget, V2 achieves 1.1875/6.5625. The global ID agreement measure is a custom numerical reference metric, not official IDF1 or HOTA. No actual speedup measured. Correlated replays are not independent samples.

B1 exact-image accuracy is descriptive only: FP16 F1 0.917826, count MAE 2.3125; FP32 F1 0.914141, MAE 2.375. Tuned B1 FP16 count MAE 1.5625 vs B0 2.125, with 19 vs 17 false negatives. Both PATU methods tie B1 FP16 on these 16 images at 20%. Existing image labels do not have persistent trajectory IDs. Do not infer HOTA, IDF1 or MOTA from them. W01/W02 candidate reviews are not independently established ground truth.

## Reproduction and provenance

[Archive fingerprints](V13_5C2_TO_V13_6B_ARCHIVES.csv): 2,746 manifest-listed member hashes rechecked against eight private archives for this sync. The C2/C3 CSVs are selected metric columns from all saved jobs, the C4/C5/6A CSVs are derived means (random repetitions averaged within window/baseline/method/budget before averaging groups). C5 ABSTAIN has a maximum, not fixed realized, budget and must be interpreted separately. Tables are transcribed from inspected archive calculations with up to nine significant digits; not byte-identical copies of full original result tables. B1 tracker primary summary uses deduplicated labels, pure baselines and 20% conditions; random seeds averaged after scoring. B1 [original reproduction source](V13_6B1/reproduce_b1.py) is preserved exactly (SHA-256 fc6ebf66b82bf777c4bc956e9b0c31e1138823a3e926925a09bac4784f548024); the evidence ZIP and private source inputs remain in authorized storage. Inputs are previous C6A COMPLETE and RAW archives and PresenceIQ_V13_3B_checkpoint (2).zip (SHA-256 9d5335b7882e0e4f8d9a5470a53515dbc0f2a5d334d41cbe3ffde279935d9f9c). B1 reproduction previously verified all six tables. Original C3 and C4 standalone notebook/source files were not available in the current attachment inventory; results and hashes are retained, and the later C5/C6A implementations preserve the relevant frozen policy code. No substitute is labeled as an original notebook.

The exact four newer source/notebook pairs and five protocol/instruction files are preserved by Git blob SHA-1. No classroom imagery, individual bounding boxes, frame-level trajectories, binary checkpoints, private fixture ZIPs, weights, or dataset archives added. Preserve these in authorized private storage. No new inference or native tracking run during repository sync.

## Next action

Open [V13.7A in Colab](https://colab.research.google.com/github/AzizulHakim00/PresenceIQ/blob/main/colab_source_code/v13/V13_7A_MOT17_Frozen.ipynb). Review the official MOT17 terms; only if permitted set accept_dataset_terms=True. T4 GPU COLLECT, then CPU REPLAY. The planned 700-frame sampled benchmark covers seven labeled training sequences, with 182 comparisons and 20 historical gates. This is not a full MOT17 leaderboard submission. Use the exact private V13.6A development fixture when requested. Classroom temporal review remains deferred, not completed. External accuracy, actual efficiency measurement, grouped statistics, application validation and manuscript are pending.

All eight published CSVs were also regenerated from local verified archives and their Git blob fingerprints matched the committed bytes. [Aggregate export utility](export_v13_5c2_to_6b.py) implements the same grouping and export operations, with optional published-table verification. The utility is newly authored for the archive; its underlying export calculations were exercised locally. Run B1 reproduction only in private storage (it writes frame-level evidence).
