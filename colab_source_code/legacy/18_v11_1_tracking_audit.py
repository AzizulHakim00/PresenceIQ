# =============================================================================
# PRESENCEIQ V11.1 | TRACKING RELIABILITY AUDIT | LOW-RAM / NO GPU
# ONE CELL | READS V10 + V11 CSV/JSON ONLY | NO YOLO | NO VIDEO DECODE
#
# Analyses:
#   1) Corrects review-status semantics (review flag != identity verification).
#   2) Calculates exact sampled-frame observation gaps per temporary track.
#   3) Measures sampled-frame coverage and confidence summaries.
#   4) Measures temporary-ID continuity between adjacent time windows.
#   5) Flags possible ID-fragmentation handoffs using time + bounding-box proximity.
#   6) Flags same-frame overlapping boxes assigned different IDs.
#   7) Compares V10-derived track counts against the earlier V11 summary.
#
# Important:
#   - These are heuristic reliability flags, not proof of identity or ID switches.
#   - ByteTrack IDs are temporary video-local IDs.
#   - No identities are merged automatically.
#   - No attendance / present / absent decision is made.
# =============================================================================

# ------------------------------- USER SETTINGS --------------------------------
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
V10_PARENT = ROOT / "training_runs/v10_yolo11n_bytetrack_demo"
V11_PARENT = ROOT / "training_runs/v11_temporal_presence_demo"

# Audit thresholds. These are configurable engineering review thresholds,
# NOT validated attendance thresholds.
WINDOW_SECONDS = 5.0
LOW_MEAN_CONFIDENCE = 0.35
MAX_GAP_REVIEW_SECONDS = 1.0
MIN_REPEATED_OBSERVATIONS = 5
MIN_REPEATED_SPAN_SECONDS = 1.0
MIN_HANDOFF_BOX_IOU = 0.10
MAX_HANDOFF_CENTER_DISTANCE_DIAGONALS = 0.08
MAX_HANDOFF_PROCESSED_FRAME_GAP = 3
MIN_OVERLAP_IOU_FLAG = 0.50

AUTO_FIND_LATEST_RUN = True
FORCE_REBUILD = False

# ------------------------------- DRIVE / IMPORTS -------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import csv, json, math, zipfile, time, statistics, itertools
from collections import defaultdict
from datetime import datetime, timezone

def log(*args):
    print(*args, flush=True)

def safe_int(v, default=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default

def safe_float(v, default=0.0):
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default

def id_sort_key(value):
    s = str(value)
    return (0, int(s)) if s.isdigit() else (1, s)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)

def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)

def find_latest_v10():
    required = ["v10_tracking_summary.json", "v10_track_detections.csv", "v10_frame_summary.csv"]
    if not V10_PARENT.is_dir():
        return None
    candidates = []
    for folder in V10_PARENT.glob("sample_video_*"):
        if all((folder / name).is_file() for name in required):
            candidates.append(folder)
    if not candidates:
        return None
    candidates.sort(
        key=lambda p: (p / "v10_tracking_summary.json").stat().st_mtime,
        reverse=True
    )
    return candidates[0]

def find_matching_v11(sample_folder_name):
    folder = V11_PARENT / sample_folder_name
    required = ["v11_temporal_evidence_summary.json", "v11_track_temporal_evidence.csv"]
    if all((folder / name).is_file() for name in required):
        return folder
    return None

def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

# ------------------------------- LOCATE INPUTS --------------------------------
V10_DIR = find_latest_v10() if AUTO_FIND_LATEST_RUN else (
    V10_PARENT / "sample_video_00"
)
if V10_DIR is None:
    raise FileNotFoundError(
        "Completed V10 outputs not found. Expected v10_tracking_summary.json, "
        "v10_track_detections.csv and v10_frame_summary.csv under " + str(V10_PARENT)
    )

V11_DIR = find_matching_v11(V10_DIR.name)
v10_summary_path = V10_DIR / "v10_tracking_summary.json"
detections_path = V10_DIR / "v10_track_detections.csv"
frames_path = V10_DIR / "v10_frame_summary.csv"

v10_summary = read_json(v10_summary_path)
v11_track_path = V11_DIR / "v11_track_temporal_evidence.csv" if V11_DIR else None

OUT_DIR = ROOT / "training_runs/v11_1_tracking_reliability_audit" / V10_DIR.name
OUT_DIR.mkdir(parents=True, exist_ok=True)
summary_path = OUT_DIR / "v11_1_tracking_reliability_summary.json"

if summary_path.exists() and not FORCE_REBUILD:
    existing = read_json(summary_path)
    log("=" * 78)
    log("PRESENCEIQ V11.1 | EXISTING AUDIT FOUND")
    log("V10 source:", V10_DIR)
    log("Output:", OUT_DIR)
    log("Temporary tracks:", existing.get("unique_temporary_tracks"))
    log("Handoff candidates:", existing.get("possible_id_fragmentation_candidates"))
    log("Set FORCE_REBUILD=True to rebuild.")
    log("=" * 78)
else:
    started = time.time()
    log("=" * 78)
    log("PRESENCEIQ V11.1 | TRACKING RELIABILITY AUDIT")
    log("V10 source:", V10_DIR)
    log("V11 summary available:", bool(V11_DIR))
    log("Mode: CSV/JSON only | no GPU | no YOLO | no video decoding")
    log("=" * 78)

    source_fps = safe_float(v10_summary.get("source_video_fps"), 0.0)
    video_stride = max(1, safe_int(v10_summary.get("video_stride"), 1))
    sample_interval = video_stride / source_fps if source_fps > 0 else 0.0
    width = safe_int((v10_summary.get("source_video_resolution") or [0, 0])[0])
    height = safe_int((v10_summary.get("source_video_resolution") or [0, 0])[1])
    frame_diagonal = math.hypot(width, height) if width > 0 and height > 0 else 0.0

    # --------------------------- READ FRAME SUMMARY ---------------------------
    frame_rows = []
    for r in read_csv(frames_path):
        frame_rows.append({
            "processed_frame": safe_int(r.get("processed_frame"), -1),
            "source_frame": safe_int(r.get("source_frame"), -1),
            "timestamp_sec": safe_float(r.get("timestamp_sec"), -1),
            "person_detections": safe_int(r.get("person_detections"), 0),
            "tracked_person_ids": safe_int(r.get("tracked_person_ids"), 0),
        })
    frame_rows = [r for r in frame_rows if r["processed_frame"] >= 0 and r["timestamp_sec"] >= 0]
    frame_rows.sort(key=lambda x: x["processed_frame"])
    if not frame_rows:
        raise RuntimeError("V10 frame summary is empty or invalid.")

    # ------------------------- READ DETECTIONS ONCE ---------------------------
    tracks = {}
    frame_tracks = defaultdict(list)
    window_tracks = defaultdict(set)
    window_frame_rows = defaultdict(list)
    detection_rows = 0
    missing_ids = 0
    duplicate_track_frame_rows = 0
    seen_track_frame = set()
    malformed_boxes = 0

    for r in read_csv(detections_path):
        detection_rows += 1
        tid = (r.get("track_id") or "").strip()
        if not tid:
            missing_ids += 1
            continue

        pf = safe_int(r.get("processed_frame"), -1)
        sf = safe_int(r.get("source_frame"), -1)
        ts = safe_float(r.get("timestamp_sec"), -1)
        conf = safe_float(r.get("confidence"), 0)
        cls_id = safe_int(r.get("class_id"), 0)
        box = [
            safe_float(r.get("x1"), float("nan")),
            safe_float(r.get("y1"), float("nan")),
            safe_float(r.get("x2"), float("nan")),
            safe_float(r.get("y2"), float("nan")),
        ]
        box_valid = all(math.isfinite(v) for v in box) and box[2] > box[0] and box[3] > box[1]
        if not box_valid:
            malformed_boxes += 1
            box = None
        if pf < 0 or ts < 0:
            continue

        key = (tid, pf)
        if key in seen_track_frame:
            duplicate_track_frame_rows += 1
        seen_track_frame.add(key)

        if tid not in tracks:
            tracks[tid] = {
                "track_id": tid,
                "class_id": cls_id,
                "class_name": r.get("class_name", "person"),
                "observations": [],
            }

        obs = {
            "track_id": tid,
            "processed_frame": pf,
            "source_frame": sf,
            "timestamp_sec": ts,
            "confidence": conf,
            "box": box,
        }
        tracks[tid]["observations"].append(obs)
        frame_tracks[pf].append(obs)

        win = int(math.floor(max(0.0, ts) / WINDOW_SECONDS))
        window_tracks[win].add(tid)

    for fr in frame_rows:
        win = int(math.floor(max(0.0, fr["timestamp_sec"]) / WINDOW_SECONDS))
        window_frame_rows[win].append(fr)

    if not tracks:
        raise RuntimeError("No tracked detections with valid track IDs were found.")

    # -------------------------- TRACK-LEVEL METRICS ---------------------------
    track_rows = []
    review_rows = []
    track_endpoints = {}

    for tid in sorted(tracks, key=id_sort_key):
        t = tracks[tid]
        obs = sorted(t["observations"], key=lambda x: (x["processed_frame"], x["timestamp_sec"]))
        # One record per sampled frame is expected. Keep unique frames for temporal metrics.
        by_frame = {}
        for o in obs:
            by_frame.setdefault(o["processed_frame"], o)
        unique_obs = [by_frame[k] for k in sorted(by_frame)]
        frames = [o["processed_frame"] for o in unique_obs]
        times = [o["timestamp_sec"] for o in unique_obs]
        confs = [o["confidence"] for o in unique_obs]

        gaps_frames = [max(0, b - a - 1) for a, b in zip(frames[:-1], frames[1:])]
        intervals_sec = [max(0.0, b - a) for a, b in zip(times[:-1], times[1:])]
        max_gap_frames = max(gaps_frames) if gaps_frames else 0
        max_gap_sec = max_gap_frames * sample_interval if sample_interval > 0 else 0.0
        mean_conf = statistics.mean(confs) if confs else 0.0
        median_conf = statistics.median(confs) if confs else 0.0
        first_ts, last_ts = min(times), max(times)
        span = max(0.0, last_ts - first_ts)
        expected_sample_slots = max(1, frames[-1] - frames[0] + 1)
        coverage = len(set(frames)) / expected_sample_slots
        observed_count = len(set(frames))

        if observed_count >= MIN_REPEATED_OBSERVATIONS and span >= MIN_REPEATED_SPAN_SECONDS:
            evidence = "repeated_observation"
        elif observed_count >= 2:
            evidence = "limited_observation"
        else:
            evidence = "single_observation"

        reasons = []
        if evidence != "repeated_observation":
            reasons.append("SHORT_OR_LIMITED_OBSERVATION")
        if mean_conf < LOW_MEAN_CONFIDENCE:
            reasons.append("LOW_MEAN_DETECTION_CONFIDENCE")
        if max_gap_sec > MAX_GAP_REVIEW_SECONDS:
            reasons.append("LARGE_OBSERVATION_GAP")
        if coverage < 0.50 and observed_count >= 5:
            reasons.append("LOW_SAMPLED_FRAME_COVERAGE")
        review_status = "REVIEW_REQUIRED" if reasons else "NO_TEMPORAL_REVIEW_FLAG"

        first_box = unique_obs[0]["box"]
        last_box = unique_obs[-1]["box"]
        track_endpoints[tid] = {
            "first": unique_obs[0],
            "last": unique_obs[-1],
            "first_box": first_box,
            "last_box": last_box,
            "first_frame": frames[0],
            "last_frame": frames[-1],
        }

        track_rows.append({
            "track_id": tid,
            "class_id": t["class_id"],
            "class_name": t["class_name"],
            "first_observed_sec": round(first_ts, 4),
            "last_observed_sec": round(last_ts, 4),
            "observed_span_sec": round(span, 4),
            "unique_observed_sampled_frames": observed_count,
            "detection_rows": len(obs),
            "max_missing_sampled_frames": max_gap_frames,
            "max_missing_gap_sec": round(max_gap_sec, 4),
            "mean_inter_observation_interval_sec": round(statistics.mean(intervals_sec), 4) if intervals_sec else 0.0,
            "mean_detection_confidence": round(mean_conf, 5),
            "median_detection_confidence": round(median_conf, 5),
            "sampled_frame_coverage_ratio": round(coverage, 5),
            "temporal_evidence_level": evidence,
            "temporal_review_status": review_status,
            "review_reason_codes": "|".join(reasons),
            "identity_status": "NOT_VERIFIED",
            "attendance_decision": "NOT_EVALUATED",
        })

        if reasons:
            review_rows.append({
                "track_id": tid,
                "temporal_evidence_level": evidence,
                "temporal_review_status": review_status,
                "review_reason_codes": "|".join(reasons),
                "observed_frames": observed_count,
                "observed_span_sec": round(span, 4),
                "max_missing_sampled_frames": max_gap_frames,
                "max_missing_gap_sec": round(max_gap_sec, 4),
                "mean_detection_confidence": round(mean_conf, 5),
                "sampled_frame_coverage_ratio": round(coverage, 5),
                "reviewer_identity": "",
                "reviewer_decision": "",
                "reviewer_notes": "",
            })

    # ------------------------- TIME-WINDOW CONTINUITY -------------------------
    window_ids = sorted(window_tracks)
    window_rows = []
    for wi in window_ids:
        frs = window_frame_rows.get(wi, [])
        ids = window_tracks.get(wi, set())
        window_rows.append({
            "window_index": wi,
            "window_start_sec": round(wi * WINDOW_SECONDS, 3),
            "window_end_sec": round((wi + 1) * WINDOW_SECONDS, 3),
            "sampled_frames": len(frs),
            "frames_with_person_detections": sum(1 for x in frs if x["person_detections"] > 0),
            "person_detection_rows": sum(x["person_detections"] for x in frs),
            "unique_temporary_track_ids": len(ids),
            "temporary_track_ids": "|".join(sorted(ids, key=id_sort_key)),
        })

    continuity_rows = []
    for prev_i, curr_i in zip(window_ids[:-1], window_ids[1:]):
        prev_ids = window_tracks[prev_i]
        curr_ids = window_tracks[curr_i]
        shared = prev_ids & curr_ids
        new_ids = curr_ids - prev_ids
        disappeared = prev_ids - curr_ids
        union = prev_ids | curr_ids
        jaccard = len(shared) / len(union) if union else 1.0
        retention = len(shared) / len(prev_ids) if prev_ids else 0.0
        continuity_rows.append({
            "previous_window": prev_i,
            "current_window": curr_i,
            "shared_track_ids": len(shared),
            "new_track_ids_in_current_window": len(new_ids),
            "not_observed_in_current_window": len(disappeared),
            "previous_window_track_count": len(prev_ids),
            "current_window_track_count": len(curr_ids),
            "track_id_retention_ratio": round(retention, 5),
            "track_id_jaccard_similarity": round(jaccard, 5),
            "shared_ids": "|".join(sorted(shared, key=id_sort_key)),
            "new_ids": "|".join(sorted(new_ids, key=id_sort_key)),
            "disappeared_ids": "|".join(sorted(disappeared, key=id_sort_key)),
            "interpretation": "Temporary-ID continuity only; not verified person continuity or entry/exit.",
        })

    # ------------------- POSSIBLE ID FRAGMENTATION HANDOFFS -------------------
    # Candidate only: a track ends shortly before another starts, and endpoint
    # boxes are spatially close/overlapping. Never merge IDs automatically.
    fragmentation_rows = []
    tids = sorted(track_endpoints, key=id_sort_key)
    for aid in tids:
        a = track_endpoints[aid]
        for bid in tids:
            if aid == bid:
                continue
            b = track_endpoints[bid]
            frame_gap = b["first_frame"] - a["last_frame"]
            if frame_gap <= 0 or frame_gap > MAX_HANDOFF_PROCESSED_FRAME_GAP:
                continue
            box_a, box_b = a["last_box"], b["first_box"]
            if box_a is None or box_b is None or frame_diagonal <= 0:
                continue
            iou = bbox_iou(box_a, box_b)
            ca, cb = box_center(box_a), box_center(box_b)
            center_dist = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
            norm_dist = center_dist / frame_diagonal
            if iou >= MIN_HANDOFF_BOX_IOU or norm_dist <= MAX_HANDOFF_CENTER_DISTANCE_DIAGONALS:
                fragmentation_rows.append({
                    "earlier_track_id": aid,
                    "later_track_id": bid,
                    "processed_frame_gap": frame_gap,
                    "time_gap_sec": round(
                        max(0.0, b["first"]["timestamp_sec"] - a["last"]["timestamp_sec"]), 4
                    ),
                    "endpoint_bbox_iou": round(iou, 5),
                    "normalized_center_distance": round(norm_dist, 5),
                    "earlier_track_last_sec": round(a["last"]["timestamp_sec"], 4),
                    "later_track_first_sec": round(b["first"]["timestamp_sec"], 4),
                    "candidate_status": "MANUAL_VIDEO_REVIEW_REQUIRED",
                    "interpretation": (
                        "Possible track fragmentation based on temporal proximity and "
                        "endpoint box geometry only; not proof that IDs belong to the same person."
                    ),
                })

    # ---------------------- SAME-FRAME BOX OVERLAP FLAGS ----------------------
    overlap_rows = []
    for pf, obs_list in frame_tracks.items():
        valid = [o for o in obs_list if o["box"] is not None]
        for a, b in itertools.combinations(valid, 2):
            if a["track_id"] == b["track_id"]:
                continue
            iou = bbox_iou(a["box"], b["box"])
            if iou >= MIN_OVERLAP_IOU_FLAG:
                overlap_rows.append({
                    "processed_frame": pf,
                    "timestamp_sec": round(a["timestamp_sec"], 4),
                    "track_id_a": a["track_id"],
                    "track_id_b": b["track_id"],
                    "bbox_iou": round(iou, 5),
                    "flag": "HIGH_OVERLAP_DIFFERENT_TRACK_IDS",
                    "interpretation": (
                        "Potential duplicate/overlapping detections or annotation/tracking issue; "
                        "requires frame review and is not automatically an ID switch."
                    ),
                })

    # --------------------------- V11 CONSISTENCY CHECK -----------------------
    v11_rows = {}
    if v11_track_path and v11_track_path.is_file():
        for r in read_csv(v11_track_path):
            tid = (r.get("track_id") or "").strip()
            if tid:
                v11_rows[tid] = r

    consistency_rows = []
    for row in track_rows:
        tid = row["track_id"]
        old = v11_rows.get(tid)
        if old is None:
            consistency_rows.append({
                "track_id": tid,
                "check": "TRACK_MISSING_FROM_V11_SUMMARY",
                "v10_recomputed_value": row["unique_observed_sampled_frames"],
                "v11_value": "",
                "status": "REVIEW",
            })
            continue
        old_count = safe_int(old.get("observed_frames"), -1)
        new_count = row["unique_observed_sampled_frames"]
        consistency_rows.append({
            "track_id": tid,
            "check": "UNIQUE_OBSERVED_FRAME_COUNT",
            "v10_recomputed_value": new_count,
            "v11_value": old_count,
            "status": "MATCH" if new_count == old_count else "MISMATCH",
        })
    for tid in sorted(set(v11_rows) - set(tracks), key=id_sort_key):
        consistency_rows.append({
            "track_id": tid,
            "check": "TRACK_IN_V11_BUT_NOT_V10_DETECTIONS",
            "v10_recomputed_value": "",
            "v11_value": safe_int(v11_rows[tid].get("observed_frames"), -1),
            "status": "REVIEW",
        })

    # ------------------------------- DATA CHECKS ------------------------------
    quality_checks = [
        {"check": "V10 detection CSV rows", "value": detection_rows, "status": "INFO"},
        {"check": "Rows without track ID", "value": missing_ids, "status": "REVIEW" if missing_ids else "PASS"},
        {"check": "Duplicate track/frame rows", "value": duplicate_track_frame_rows, "status": "REVIEW" if duplicate_track_frame_rows else "PASS"},
        {"check": "Malformed bounding boxes", "value": malformed_boxes, "status": "REVIEW" if malformed_boxes else "PASS"},
        {"check": "V10 frame-summary rows", "value": len(frame_rows), "status": "INFO"},
        {"check": "Unique temporary tracks", "value": len(tracks), "status": "INFO"},
        {"check": "V11 summary available for comparison", "value": bool(V11_DIR), "status": "INFO"},
        {"check": "V11 count mismatches", "value": sum(1 for r in consistency_rows if r["status"] == "MISMATCH"), "status": "REVIEW" if any(r["status"] == "MISMATCH" for r in consistency_rows) else "PASS"},
        {"check": "Possible ID-fragmentation candidates", "value": len(fragmentation_rows), "status": "REVIEW" if fragmentation_rows else "INFO"},
        {"check": "Same-frame high-overlap pairs", "value": len(overlap_rows), "status": "REVIEW" if overlap_rows else "INFO"},
    ]

    # ------------------------------- WRITE FILES -------------------------------
    track_fields = [
        "track_id", "class_id", "class_name", "first_observed_sec",
        "last_observed_sec", "observed_span_sec", "unique_observed_sampled_frames",
        "detection_rows", "max_missing_sampled_frames", "max_missing_gap_sec",
        "mean_inter_observation_interval_sec", "mean_detection_confidence",
        "median_detection_confidence", "sampled_frame_coverage_ratio",
        "temporal_evidence_level", "temporal_review_status", "review_reason_codes",
        "identity_status", "attendance_decision"
    ]
    window_fields = [
        "window_index", "window_start_sec", "window_end_sec", "sampled_frames",
        "frames_with_person_detections", "person_detection_rows",
        "unique_temporary_track_ids", "temporary_track_ids"
    ]
    continuity_fields = [
        "previous_window", "current_window", "shared_track_ids",
        "new_track_ids_in_current_window", "not_observed_in_current_window",
        "previous_window_track_count", "current_window_track_count",
        "track_id_retention_ratio", "track_id_jaccard_similarity",
        "shared_ids", "new_ids", "disappeared_ids", "interpretation"
    ]
    fragmentation_fields = [
        "earlier_track_id", "later_track_id", "processed_frame_gap", "time_gap_sec",
        "endpoint_bbox_iou", "normalized_center_distance",
        "earlier_track_last_sec", "later_track_first_sec", "candidate_status", "interpretation"
    ]
    overlap_fields = [
        "processed_frame", "timestamp_sec", "track_id_a", "track_id_b",
        "bbox_iou", "flag", "interpretation"
    ]
    review_fields = [
        "track_id", "temporal_evidence_level", "temporal_review_status",
        "review_reason_codes", "observed_frames", "observed_span_sec",
        "max_missing_sampled_frames", "max_missing_gap_sec",
        "mean_detection_confidence", "sampled_frame_coverage_ratio",
        "reviewer_identity", "reviewer_decision", "reviewer_notes"
    ]
    continuity_check_fields = ["track_id", "check", "v10_recomputed_value", "v11_value", "status"]
    quality_fields = ["check", "value", "status"]

    outputs = {
        "track_reliability": OUT_DIR / "v11_1_track_reliability.csv",
        "window_summary": OUT_DIR / "v11_1_time_window_summary.csv",
        "window_continuity": OUT_DIR / "v11_1_window_track_continuity.csv",
        "fragmentation": OUT_DIR / "v11_1_possible_id_fragmentation_candidates.csv",
        "overlap": OUT_DIR / "v11_1_same_frame_overlap_flags.csv",
        "review": OUT_DIR / "v11_1_human_review_queue.csv",
        "consistency": OUT_DIR / "v11_1_v10_v11_consistency_checks.csv",
        "quality": OUT_DIR / "v11_1_data_quality_checks.csv",
    }

    write_csv(outputs["track_reliability"], track_fields, track_rows)
    write_csv(outputs["window_summary"], window_fields, window_rows)
    write_csv(outputs["window_continuity"], continuity_fields, continuity_rows)
    write_csv(outputs["fragmentation"], fragmentation_fields, fragmentation_rows)
    write_csv(outputs["overlap"], overlap_fields, overlap_rows)
    write_csv(outputs["review"], review_fields, review_rows)
    write_csv(outputs["consistency"], continuity_check_fields, consistency_rows)
    write_csv(outputs["quality"], quality_fields, quality_checks)

    review_reasons = defaultdict(int)
    for r in review_rows:
        for reason in r["review_reason_codes"].split("|"):
            if reason:
                review_reasons[reason] += 1

    summary = {
        "project": "PresenceIQ",
        "version": "V11.1",
        "status": "tracking_reliability_audit_complete",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "v10_source_folder": str(V10_DIR),
        "v11_comparison_folder": str(V11_DIR) if V11_DIR else None,
        "source_video_member": v10_summary.get("archive_video_member"),
        "source_video_fps": source_fps,
        "video_stride": video_stride,
        "sample_interval_sec": round(sample_interval, 6),
        "source_resolution": [width, height],
        "sampled_frames": len(frame_rows),
        "detection_rows": detection_rows,
        "unique_temporary_tracks": len(track_rows),
        "review_required_tracks": len(review_rows),
        "review_reason_counts": dict(review_reasons),
        "time_windows": len(window_rows),
        "adjacent_window_comparisons": len(continuity_rows),
        "possible_id_fragmentation_candidates": len(fragmentation_rows),
        "same_frame_high_overlap_pairs": len(overlap_rows),
        "v10_v11_consistency_mismatches": sum(1 for r in consistency_rows if r["status"] == "MISMATCH"),
        "data_quality_checks": quality_checks,
        "thresholds": {
            "window_seconds": WINDOW_SECONDS,
            "low_mean_confidence": LOW_MEAN_CONFIDENCE,
            "max_gap_review_seconds": MAX_GAP_REVIEW_SECONDS,
            "min_repeated_observations": MIN_REPEATED_OBSERVATIONS,
            "min_repeated_span_seconds": MIN_REPEATED_SPAN_SECONDS,
            "min_handoff_box_iou": MIN_HANDOFF_BOX_IOU,
            "max_handoff_center_distance_diagonals": MAX_HANDOFF_CENTER_DISTANCE_DIAGONALS,
            "max_handoff_processed_frame_gap": MAX_HANDOFF_PROCESSED_FRAME_GAP,
            "min_overlap_iou_flag": MIN_OVERLAP_IOU_FLAG,
            "note": "Exploratory review thresholds only; not validated identity or attendance thresholds."
        },
        "interpretation_limits": [
            "ByteTrack IDs are temporary and video-local.",
            "Possible fragmentation candidates are geometric/temporal heuristics, not confirmed same-person matches.",
            "Same-frame overlap flags are not proof of ID switches.",
            "CSV-only analysis cannot reliably establish identity switches; video review and appearance evidence are needed.",
            "No automatic ID merging, identity verification, or attendance decision is performed.",
            "The source V10 clip is a short sample and cannot establish full-session attendance."
        ],
        "outputs": {k: str(v) for k, v in outputs.items()},
        "elapsed_seconds": round(time.time() - started, 2),
    }
    write_json_atomic(summary_path, summary)

    package_path = OUT_DIR / "PresenceIQ_V11_1_Tracking_Reliability_Audit.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(summary_path, arcname=summary_path.name)
        for p in outputs.values():
            z.write(p, arcname=p.name)

    log("\n" + "=" * 78)
    log("PRESENCEIQ V11.1 | AUDIT COMPLETE")
    log("Sampled frames:", len(frame_rows))
    log("Unique temporary tracks:", len(track_rows))
    log("Tracks requiring temporal review:", len(review_rows))
    log("Time windows:", len(window_rows))
    log("Adjacent-window comparisons:", len(continuity_rows))
    log("Possible fragmentation candidates:", len(fragmentation_rows))
    log("Same-frame high-overlap pairs:", len(overlap_rows))
    log("V10/V11 count mismatches:", summary["v10_v11_consistency_mismatches"])
    log("Output folder:", OUT_DIR)
    log("Summary JSON:", summary_path)
    log("Results ZIP:", package_path)
    log("No IDs merged. No identity or attendance decision made.")
    log("=" * 78)
