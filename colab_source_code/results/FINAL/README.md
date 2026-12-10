# PresenceIQ final evidence (2026-12-10)

Offline anonymous occupancy and precision-aware tracking research; no named attendance, biometric identification, deployment or energy claim. The final experiments retain negative findings. The prior V13 history remains unchanged. MOT17 was not executed; final external validation instead uses SCUT-HEAD and a restricted IndoorCrowd subset.

| Stage | Status | Evidence |
|---|---|---|
| E1 | Complete | Four recording-group statistical consolidation, 124 paired comparisons, 496 leave-one-group-out records; no consistent PATU superiority |
| E2/E2R | Complete | 4,405 SCUT image/annotation pairs, 1,305 IndoorCrowd rows; official split reconciliation |
| E3A | Complete | 1,000 SCUT entries, 990 strict, 2,000 paired precision calls; poor head-count transfer |
| E3B | Complete | 500 unique frame pairs, two primary 100-frame windows, eight diagnostic 50-frame windows (overlap), 260 jobs |
| E4 | Numerical and tracker-count complete | 468 table records; private visual audit 0/28, not performed |
| E5 | Complete | T4, 96 jobs, 9,600 timed frame evaluations, 11,040 timed inference calls; no average speedup |
| E6 | Pending | Final evidence consolidation, manuscript-ready tables and audit |
| Manuscript | Pending | Restricted empirical study, not a deployment-ready attendance system |

## Principal findings

E1: Four groups, 800 paired frames in the earlier frozen replay; FP16 unmatched mean 2.8125 versus V2 2.75 and V2.1 2.4375 at 20%; initialization-aware random 1.70833. Group concentration and repeated frames constrain inference. W02 candidate labels are not independent ground truth.

E3A: SCUT A (499 strict entries) FP32/FP16 count MAE 29.3246/29.3367; B (491) 10.3951/10.4175. Head annotations are not full-body detection targets. FP32/FP16 counts differ by at most one on 989/990 strict entries. All 1,000 entries are sensitivity analysis; one repeated B image and annotation discrepancies are documented.

E3B: 1,305 available release rows versus 2,552 reported; 1,149 clean rows, 12 recordings. Frozen restricted 500 unique frame subset, 3,150 box observations. At 0.25 confidence and IoU 0.50, FP32 detector TP/FP/FN 383/527/2767, MAE 4.480; FP16 384/535/2766, MAE 4.462. Primary FP32 HOTA/IDF1 8.971%/8.831%, FP16 9.047%/8.768%, PATU V2 9.052%/8.747%. No universal superiority. Frame rate unresolved, clean-window selection and small recording population limit inference; report primary and diagnostic populations separately. Review archive permits consistency checks, not independent HOTA reconstruction.

E4: FP32 small (<0.5% image area) 0/1697 matches; medium 152/1146; large 231/307. Eight orientation hypotheses did not restore matches in ACS_EC or R_Central; root cause remains unconfirmed without visual review. All 52 primary tracking jobs undercounted every frame; 98.29% severe undercounting across 5,200 repeated frame evaluations. No threshold tuning on external test data.

E5: [Measured macro metrics](E5_macro_metrics.csv). All 20 reported reconstruction gates passed; all 32 configurations have stable reported output and schedule hashes across three repetitions. 2,640 FP32 and 8,400 FP16 timed calls. 12 matched blocks, 72 method/block rows, six macro rows. FP32 fastest on average; mixed modes slower, and pure FP16 saves allocator memory but not time in this workload. Mean block ratio is distinct from the ratio of macro mean latencies. P95 is mean of block/job percentiles, not pooled p95. Synchronized sequential batch-1 timing excludes decoding, storage I/O, model load and warm-up. Two windows of one AIRC recording, one T4 session; no energy, camera throughput, universal hardware performance, or ground-truth accuracy claim.

## Reproducibility and data boundaries

[Archive fingerprints](archive_sha256.csv), [source fingerprints](source_sha256.csv), [E5 audit script](verify_e5.py). Original experiment runners and archives are retained privately; this public update contains aggregate results, fingerprints and an offline verification script, not source archives with embedded private frame plans, raw images, annotations, track IDs or model weights. Dataset terms must permit any local use or redistribution. No inference is rerun by the audit script. E6 and the private visual audit remain open; do not repeat completed experiments simply to obtain favorable metrics.


## Completed E6 and publication extension

The earlier pending E6 status is superseded by the [complete E6 results](E6/). The original user-run E6 archive SHA-256 is `cd521f9c867e51f9297789cf63a9c707c29fbe166e2d764c1dc9399ea19a2fc5`. The 37 audit checks, all 15 numerical tables, six figures and the claim register are retained. The [publication evidence](../../../manuscript/README.md) includes the 22 additional figures and curve tables. Pending E4 human visual review and independent temporal ground truth remain limitations.
