PresenceIQ V13.7A — Frozen MOT17 external sampled benchmark

PURPOSE
No retraining, no manual annotation, no tuning on MOT17. One central contiguous
100-frame clip per unique labeled MOT17 training sequence (02,04,05,09,10,11,13).
Only FRCNN folder images and GT are used; supplied detector outputs are ignored.
Seven clips = 700 frames, 1400 paired precision outputs, 182 jobs, 20 historical
native gates. Fixed 20% primary budget, both ByteTrack configs, 7 selective methods
(two random controls have seeds 42,43,44). No official test leaderboard claim.

RUN
1. Review dataset license/usage terms at https://motchallenge.net/data/MOT17/ .
   If authorized, set accept_dataset_terms=True. Default False intentionally stops.
2. Open single-cell notebook. Select T4 GPU and stage='COLLECT'.
   It finds the frozen V9 weights in the existing AIRC_SMARTCLASS Drive folder.
   If missing, restore exact original best.pt (SHA in source); no substitutions.
   MOT17 archive location: MyDrive/PresenceIQ/external_datasets/MOT17.zip.
   If absent the notebook attempts official download https://motchallenge.net/data/MOT17.zip
   with curl and persistent .part file. Full dataset is several GB; verify Drive space.
   If host blocks or resume unsupported, manually obtain the official archive and
   put the ZIP (not extracted) at the path. Do not rename unrelated files or use
   unverified mirrors. Dataset bytes are fingerprinted locally, not independently
   authenticated against a publisher checksum. Never share restricted dataset data.
3. Wait for [RAW COMPLETE]. GPU paired outputs saved to Drive every 20 frames.
   Change runtime to CPU and stage='REPLAY'; keep accept_dataset_terms=True.
   Existing V13.6A development fixture is reused from Drive. If missing, upload
   the exact included PresenceIQ_V13_6A_Frozen_Development_Fixture.zip (not raw results).
4. Twenty historical reconstruction gates must pass. TrackEval runs synthetic
   perfect, ID-switch, and distractor gates before evaluating MOT17 predictions.
   All 182 jobs saved individually; rerun on the same environment after disconnect.
   max_new_frames/max_new_jobs optional limits; leave None to finish all.
5. Submit PresenceIQ_V13_7A_COMPLETE.zip for audit (private research use, subject
   to dataset terms). Includes derived detections, GT clip rows, tracks, hashes,
   and aggregate tables, but no images or weights. Do not publish raw GT or tracks
   without permission. Public paper results should use aggregate tables.

EVALUATION
TrackEval 1.1.0 MotChallenge2DBox DO_PREPROC=True, HOTA, DetA, AssA, Identity IDF1,
CLEAR MOTA/IDSW/FP/FN/TP. Count MAE/RMSE both preprocessed (GT-dependent distractor
removal) and unfiltered tracker predictions vs valid pedestrian GT. Separate FP32
numerical reference agreement metrics. Sequence means average random seeds first;
macro means equally weight seven sequences for each method and baseline. Metrics
are proportions (multiply HOTA/IDF1/MOTA by 100 for percent). Not official pooled
MOT17 scores. Fixed native frame-rate argument inherited from prior work; source
FPS recorded, cadence is original consecutive images, unlike AIRC stride 3.

VALIDATION
Local: 64 fixture hashes, 20 schedule reconstructions on recorded features,
182 mock-tracker quota/donor tests, synthetic GT mapping and duplicate rejection,
checkpoint round-trip/tamper rejection, archive hash and notebook source checks.
Pending: actual official data download, native GPU inference, ByteTrack gates,
TrackEval smoke tests and scores in Colab. No claimed external results yet.
Sources: https://motchallenge.net/data/MOT17/ ; https://github.com/JonathonLuiten/TrackEval
