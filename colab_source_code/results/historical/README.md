# Historical research evidence — V7.1 to V11.4

This directory records the 14 newly supplied historical ZIPs (13 unique archives). All passed ZIP CRC checks. One V11.3 upload is byte-identical to the other. Across unique archives there are 774 file members, including 645 classroom image/video members. Only aggregate data and provenance are published here; original ZIPs, individual tracks, raw imagery, CVAT XML and review crops remain in private storage. The tables are normalized transcriptions of archived values, not byte-identical exports. The SHA-256 values refer to original inputs or original archive members.

## Research progression

| Version | Evidence | Interpretation |
|---|---|---|
| V7.1 | 89,821 class-0 boxes; 29,263 class-1 boxes | Historical numeric class geometry; semantic names were provisional. |
| V11 | 120 sampled frames, 2,627 person detections, three windows | Visual evidence, not verified occupancy or attendance. |
| V11.1 | 31 temporary tracks, eight review tracks, two fragmentation candidates | CSV quality checks passed; no confirmed identity continuity. |
| V11.2–V11.2.5 | 32 review frames; 69 crops; 37 expanded crops; 38 corrected crops | Review materials and hypotheses only; no confirmed ID merge. |
| V11.3 | 15/15 chunks; 10,921 core frames; 275,300 core detections | Complete sampled run of one video, not all 17 videos. |
| V11.3.1 | Five six-second clips; 250 samples; 6,333 prediction rows | Prepared benchmark, not five completed manual annotation sets. |
| W1 CVAT / V11.3.2 | 50 frames, 23 tracks, 1,150 boxes | Interpolated export; 19 static single-keyframe tracks and four overlap events need review. |
| V11.4 | HOTA 56.524%, IDF1 68.275%, MOTA 33.304% | **PROVISIONAL_QA_NOT_CLEARED**; never use as final benchmark. |

## Reconcile V11.3 counts

The full CSV has 303,894 detection rows and 12,069 frame rows including overlaps. Filtering is_core=1 gives 275,300 detections and 10,921 core frame rows. The all-tracklets CSV has 1,017 rows; 46 have zero core detections, leaving 971 core-observed tracklets. This explains the 1,017 versus 971 counts in historical reports. These IDs are chunk-local, not unique people. Full-video sampling uses stride 3 (~8.33 FPS) rather than all 25 FPS. The five-window counts are in [V11_3/five_window_summary.csv](V11_3/five_window_summary.csv).

## W1 benchmark status

The old W1 CVAT clip (source frames 3201–3348, 50 samples) is distinct from the newer V13 001_W01 (source frames 10821–11118, 100 samples). Do not combine the annotations, metrics or anonymous IDs. Both supplied W1 XML copies match the SHA-256 in the V11.4 evaluation summary; the V11.3.1 frame manifest and prediction CSV also match. The XML contains 23 person tracks and 1,150 box records. This verifies input provenance, not correctness of human labels. QA approval is PENDING; confirm IDs 16/17 in frames 11–14 and manually review the 19 static tracks before any final claim. See [V11_4/metric_summary.csv](V11_4/metric_summary.csv) and [W1/qa_provenance.json](W1/qa_provenance.json).

## Reproducibility

- [Archive inventory](archive_inventory.csv): filename, byte size, SHA-256, member counts, duplicate status and CRC checks.
- [Stage findings](stage_findings.json): structured summaries of each archive.
- [Original member hashes](source_member_hashes.csv): links to the actual archived source names.
- [Legacy notebooks](../../legacy/): source implementations for these historical experiments.
- [Dataset attribution and privacy boundaries](../../annotations/README.md): AIRC-SMARTCLASS, anonymous local tracks, no named identities or automatic attendance decisions.

No inference, training, CVAT visual re-review or TrackEval rerun was performed during this archival audit. The current research task remains V13.5A W02 annotation.
