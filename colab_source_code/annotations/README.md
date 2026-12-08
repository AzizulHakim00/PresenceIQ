# Human-reviewed candidate annotations

## 001_W01

[Original complete review JSON](001_W01/PresenceIQ_001_W01_complete_candidate_1-100.json) — byte-identical to the supplied file. This is a model-assisted, human-reviewed candidate annotation set, not independent final ground truth. All 100 frames have review checks and matching revisions; 2,322 boxes, 24 anonymous window-local IDs, no duplicate IDs within frames and no invalid geometry. Visibility: 1,400 heavily occluded (0.25), 704 partial (0.5), 215 mostly visible (0.75), 3 unknown (null). The unknowns are ID 49 in frames 79–81, retained deliberately. No named identity or attendance decisions. Historical reviewer codes are preserved; 42 distinct codes do not imply 42 different people. Independent second review, visual QA and annotation accuracy validation remain pending.

The exact source package has 103 verified manifest-listed files. It is not published because it contains classroom imagery. W01 starts at source frame 10821, ends before 11121, stride 3, 100 samples, 1920×1080, 25 source FPS. The JSON uses 1-based sampled frame indexes and source frame numbers separately.

## 001_W02

The prepared package contains 100 frames and 2,601 unverified model suggestions; all 104 manifest-listed hashes passed. **Zero human-reviewed frames at archive creation.** A subsequent R02 export marked 100/100 reviewed but contained one repeated layout; its 2,300 boxes were not accepted as frame-specific ground truth. Automatic alignment restored 100 distinct layouts, selecting 2,254 proposals and retaining 347 unselected proposals separately. Zero human-verified frames after repair. See [alignment summary](001_W02/alignment_summary.json). Neither the copied nor the repaired W02 file is used for accuracy scoring.  Do not represent proposals as labels. Keep the private package on your computer; export W02 cumulative review JSON separately. W02 uses source frames 21642–21939 with stride 3. Extract the ZIP, open index.html in Chrome or Edge, review all frames, and export a cumulative JSON every ten frames. Use one consistent reviewer code and preserve unknown visibility. [Review and validation milestones](../results/README.md#next-milestone).

## Attribution and permitted scope

Derived research annotations based on: Nguyen Thi, Van Anh; Chu Pham Dinh, Tu; Le Hoang, Son (2026), *AIRC-SMARTCLASS: A Multi-Modal Classroom Dataset for Automatically Controlling Devices in Smart Classroom Part 1*, Mendeley Data, V1, DOI [10.17632/5zp8d2wk7b.1](https://doi.org/10.17632/5zp8d2wk7b.1). Publisher listing: https://data.mendeley.com/datasets/5zp8d2wk7b/1. Source license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: sampled temporal window, new model-assisted person proposals, human corrections, window-local anonymous IDs, and visibility labels. Original dataset authors are not represented as endorsing this derivative. The publisher's copyright license does not waive privacy or consent obligations. Do not redistribute raw imagery here or attempt to identify people. Review JSON contains bounding boxes, scores, anonymous IDs, and review metadata only.

See [audit summary](audit_summary.json) for fingerprints and [window plan](window_plan.csv) for research partitioning. Held-out temporal windows were previously used for image-level detector evaluation; do not call them fully unseen datasets.
