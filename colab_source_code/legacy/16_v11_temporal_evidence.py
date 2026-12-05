# =============================================================================
# PRESENCEIQ V11 | TEMPORAL PRESENCE EVIDENCE ENGINE | LOW-RAM / NO GPU
# ONE CELL | READS V10 CSV OUTPUTS ONLY | NO MODEL INFERENCE | NO TRAINING
#
# Creates:
#   - Track-level temporal observation evidence
#   - Time-window-level person observation summaries
#   - First/last observed event records (NOT physical entry/exit events)
#   - Human-review queue for weak/short observations
#   - JSON summary and ZIP package
#
# IMPORTANT:
#   V10 processed only a short sampled video segment. This V11 script describes
#   observations in that segment. It does NOT identify people, verify identity,
#   infer full-session attendance, or mark anyone present/absent.
# =============================================================================

# ------------------------------- USER SETTINGS --------------------------------
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")

# V10 output folder from the previous successful run.
V10_RUN_DIR = (
    ROOT / "training_runs/v10_yolo11n_bytetrack_demo/sample_video_00"
)

# If the default path is not found, search other sample_video_* folders.
AUTO_FIND_V10_RUN = True

# Temporal aggregation settings.
WINDOW_SECONDS = 5.0

# These are transparent engineering thresholds for observation strength,
# NOT validated attendance thresholds.
REPEATED_MIN_OBSERVED_FRAMES = 5
REPEATED_MIN_OBSERVED_DURATION_SEC = 1.0
LIMITED_MIN_OBSERVED_FRAMES = 2

# Maximum number of examples in the human-review queue.
MAX_REVIEW_ROWS = 5000

# Set True only if you deliberately want to replace existing V11 outputs.
FORCE_REBUILD = False

# ------------------------------- DRIVE / IMPORTS -------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import csv, json, math, zipfile, statistics, time
from collections import defaultdict
from datetime import datetime, timezone

def log(*args):
    print(*args, flush=True)

def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def read_csv_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)

def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def locate_v10_run():
    required = [
        "v10_tracking_summary.json",
        "v10_track_detections.csv",
        "v10_frame_summary.csv",
    ]
    if all((V10_RUN_DIR / name).is_file() for name in required):
        return V10_RUN_DIR

    if AUTO_FIND_V10_RUN:
        parent = ROOT / "training_runs/v10_yolo11n_bytetrack_demo"
        candidates = []
        if parent.is_dir():
            for folder in parent.glob("sample_video_*"):
                if all((folder / name).is_file() for name in required):
                    candidates.append(folder)
        if candidates:
            candidates.sort(
                key=lambda p: (p / "v10_tracking_summary.json").stat().st_mtime,
                reverse=True
            )
            return candidates[0]
    return None

def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def safe_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default

# ------------------------------- LOCATE INPUTS --------------------------------
V10_DIR = locate_v10_run()
if V10_DIR is None:
    raise FileNotFoundError(
        "Could not find completed V10 outputs. Expected files: "
        "v10_tracking_summary.json, v10_track_detections.csv, "
        "v10_frame_summary.csv under " + str(V10_RUN_DIR)
    )

v10_summary_path = V10_DIR / "v10_tracking_summary.json"
detections_path = V10_DIR / "v10_track_detections.csv"
frames_path = V10_DIR / "v10_frame_summary.csv"

v10_summary = json.loads(v10_summary_path.read_text(encoding="utf-8"))
if v10_summary.get("status") != "tracking_demo_complete":
    raise RuntimeError(
        "V10 summary does not indicate a completed run: "
        + str(v10_summary.get("status"))
    )

video_folder_name = V10_DIR.name
OUT_DIR = ROOT / "training_runs/v11_temporal_presence_demo" / video_folder_name
OUT_DIR.mkdir(parents=True, exist_ok=True)

summary_out = OUT_DIR / "v11_temporal_evidence_summary.json"
if summary_out.exists() and not FORCE_REBUILD:
    existing = json.loads(summary_out.read_text(encoding="utf-8"))
    log("=" * 76)
    log("PRESENCEIQ V11 | EXISTING COMPLETED OUTPUT FOUND")
    log("V10 source:", V10_DIR)
    log("V11 output:", OUT_DIR)
    log("Unique temporary tracks:", existing.get("unique_temporary_tracks"))
    log("Time windows:", existing.get("time_windows"))
    log("Set FORCE_REBUILD=True to deliberately rebuild.")
    log("=" * 76)
else:
    log("=" * 76)
    log("PRESENCEIQ V11 | TEMPORAL PRESENCE EVIDENCE ENGINE")
    log("V10 input:", V10_DIR)
    log("V11 output:", OUT_DIR)
    log("Mode: CSV/JSON processing only — no YOLO, no GPU, no video decoding")
    log("=" * 76)

    started = time.time()

    # Read frame summaries. This is a small CSV, not image/video data.
    frame_rows = []
    for row in read_csv_rows(frames_path):
        frame_rows.append({
            "processed_frame": safe_int(row.get("processed_frame")),
            "source_frame": safe_int(row.get("source_frame")),
            "timestamp_sec": safe_float(row.get("timestamp_sec")),
            "person_detections": safe_int(row.get("person_detections")),
            "tracked_person_ids": safe_int(row.get("tracked_person_ids")),
        })

    if not frame_rows:
        raise RuntimeError("V10 frame summary is empty.")

    frame_rows.sort(key=lambda x: x["processed_frame"])
    frame_lookup = {r["processed_frame"]: r for r in frame_rows}

    # Build time windows from sampled frames, including windows with zero detections.
    window_frames = defaultdict(list)
    for fr in frame_rows:
        win = int(math.floor(max(0.0, fr["timestamp_sec"]) / WINDOW_SECONDS))
        window_frames[win].append(fr)

    # Aggregate track observations in one streaming CSV pass.
    track_data = {}
    window_track_data = defaultdict(lambda: defaultdict(lambda: {
        "observed_frames": set(),
        "confidences": [],
        "detection_count": 0,
        "first_seen_sec": None,
        "last_seen_sec": None,
    }))

    detection_row_count = 0
    missing_track_id_rows = 0
    for row in read_csv_rows(detections_path):
        detection_row_count += 1
        raw_tid = (row.get("track_id") or "").strip()
        if not raw_tid:
            missing_track_id_rows += 1
            continue

        tid = raw_tid
        processed_frame = safe_int(row.get("processed_frame"), -1)
        timestamp = safe_float(row.get("timestamp_sec"), -1.0)
        confidence = safe_float(row.get("confidence"), 0.0)
        if processed_frame < 0 or timestamp < 0:
            continue

        if tid not in track_data:
            track_data[tid] = {
                "track_id": tid,
                "class_id": safe_int(row.get("class_id"), 0),
                "class_name": row.get("class_name", "person"),
                "observed_frames": set(),
                "timestamps": [],
                "confidences": [],
                "source_frames": [],
                "boxes": 0,
            }

        td = track_data[tid]
        td["observed_frames"].add(processed_frame)
        td["timestamps"].append(timestamp)
        td["confidences"].append(confidence)
        td["source_frames"].append(safe_int(row.get("source_frame"), -1))
        td["boxes"] += 1

        win = int(math.floor(max(0.0, timestamp) / WINDOW_SECONDS))
        wd = window_track_data[win][tid]
        wd["observed_frames"].add(processed_frame)
        wd["confidences"].append(confidence)
        wd["detection_count"] += 1
        wd["first_seen_sec"] = timestamp if wd["first_seen_sec"] is None else min(wd["first_seen_sec"], timestamp)
        wd["last_seen_sec"] = timestamp if wd["last_seen_sec"] is None else max(wd["last_seen_sec"], timestamp)

    # ------------------------- TRACK-LEVEL EVIDENCE -------------------------
    track_rows = []
    event_rows = []
    review_rows = []

    for tid, td in sorted(track_data.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0]):
        frames = sorted(td["observed_frames"])
        times = sorted(td["timestamps"])
        confs = td["confidences"]
        if not frames or not times:
            continue

        first_frame, last_frame = frames[0], frames[-1]
        first_time, last_time = min(times), max(times)
        observed_duration = max(0.0, last_time - first_time)
        gaps = [max(0, b - a - 1) for a, b in zip(frames[:-1], frames[1:])]
        max_gap = max(gaps) if gaps else 0
        mean_conf = statistics.mean(confs) if confs else 0.0
        median_conf = statistics.median(confs) if confs else 0.0
        observed_count = len(frames)

        if (
            observed_count >= REPEATED_MIN_OBSERVED_FRAMES
            and observed_duration >= REPEATED_MIN_OBSERVED_DURATION_SEC
        ):
            evidence_level = "repeated_observation"
        elif observed_count >= LIMITED_MIN_OBSERVED_FRAMES:
            evidence_level = "limited_observation"
        else:
            evidence_level = "single_observation"

        track_rows.append({
            "track_id": tid,
            "class_id": td["class_id"],
            "class_name": td["class_name"],
            "first_observed_sec": round(first_time, 3),
            "last_observed_sec": round(last_time, 3),
            "observed_duration_sec": round(observed_duration, 3),
            "first_processed_frame": first_frame,
            "last_processed_frame": last_frame,
            "observed_frames": observed_count,
            "detection_rows": td["boxes"],
            "max_gap_in_sampled_frames": max_gap,
            "mean_detection_confidence": round(mean_conf, 4),
            "median_detection_confidence": round(median_conf, 4),
            "temporal_evidence_level": evidence_level,
            "identity_verified": False,
            "attendance_decision": "NOT_EVALUATED",
            "review_status": "REVIEW_REQUIRED",
            "interpretation": (
                "Repeated/limited/single visual observations only; "
                "not verified identity, continuous presence, or attendance."
            ),
        })

        # First/last observed events are not physical entry/exit events.
        event_rows.append({
            "track_id": tid,
            "event_type": "first_observed",
            "timestamp_sec": round(first_time, 3),
            "processed_frame": first_frame,
            "interpretation": "First sampled frame in which this temporary track was observed; not confirmed physical entry.",
        })
        event_rows.append({
            "track_id": tid,
            "event_type": "last_observed",
            "timestamp_sec": round(last_time, 3),
            "processed_frame": last_frame,
            "interpretation": "Last sampled frame in which this temporary track was observed; not confirmed physical exit.",
        })

        if evidence_level != "repeated_observation" or max_gap >= 10:
            review_rows.append({
                "track_id": tid,
                "temporal_evidence_level": evidence_level,
                "observed_frames": observed_count,
                "observed_duration_sec": round(observed_duration, 3),
                "max_gap_in_sampled_frames": max_gap,
                "mean_detection_confidence": round(mean_conf, 4),
                "review_status": "REVIEW_REQUIRED",
                "reviewer_identity": "",
                "reviewer_decision": "",
                "reviewer_notes": "",
            })

    # -------------------------- WINDOW-LEVEL EVIDENCE -----------------------
    window_rows = []
    for win in sorted(window_frames):
        frames_in_window = window_frames[win]
        window_start = win * WINDOW_SECONDS
        window_end = window_start + WINDOW_SECONDS
        actual_start = min(r["timestamp_sec"] for r in frames_in_window)
        actual_end = max(r["timestamp_sec"] for r in frames_in_window)
        sampled_frames = len(frames_in_window)

        tracks_here = window_track_data.get(win, {})
        observed_track_ids = sorted(tracks_here.keys(), key=lambda x: int(x) if x.isdigit() else x)
        detections = sum(r["person_detections"] for r in frames_in_window)
        tracked_frame_counts = sum(r["tracked_person_ids"] for r in frames_in_window)

        window_rows.append({
            "window_index": win,
            "nominal_window_start_sec": round(window_start, 3),
            "nominal_window_end_sec": round(window_end, 3),
            "first_sampled_timestamp_sec": round(actual_start, 3),
            "last_sampled_timestamp_sec": round(actual_end, 3),
            "sampled_frames_in_window": sampled_frames,
            "frames_with_person_detections": sum(1 for r in frames_in_window if r["person_detections"] > 0),
            "total_person_detections": detections,
            "sum_tracked_person_ids_across_frames": tracked_frame_counts,
            "unique_temporary_track_ids_observed": len(observed_track_ids),
            "temporary_track_ids": "|".join(observed_track_ids),
            "interpretation": "Window-level visual observations only; not a verified headcount or attendance result.",
        })

    # ------------------------------ OUTPUTS ---------------------------------
    track_fields = [
        "track_id", "class_id", "class_name",
        "first_observed_sec", "last_observed_sec", "observed_duration_sec",
        "first_processed_frame", "last_processed_frame", "observed_frames",
        "detection_rows", "max_gap_in_sampled_frames",
        "mean_detection_confidence", "median_detection_confidence",
        "temporal_evidence_level", "identity_verified",
        "attendance_decision", "review_status", "interpretation"
    ]
    window_fields = [
        "window_index", "nominal_window_start_sec", "nominal_window_end_sec",
        "first_sampled_timestamp_sec", "last_sampled_timestamp_sec",
        "sampled_frames_in_window", "frames_with_person_detections",
        "total_person_detections", "sum_tracked_person_ids_across_frames",
        "unique_temporary_track_ids_observed", "temporary_track_ids", "interpretation"
    ]
    event_fields = ["track_id", "event_type", "timestamp_sec", "processed_frame", "interpretation"]
    review_fields = [
        "track_id", "temporal_evidence_level", "observed_frames",
        "observed_duration_sec", "max_gap_in_sampled_frames",
        "mean_detection_confidence", "review_status",
        "reviewer_identity", "reviewer_decision", "reviewer_notes"
    ]

    track_csv = OUT_DIR / "v11_track_temporal_evidence.csv"
    window_csv = OUT_DIR / "v11_time_window_evidence.csv"
    events_csv = OUT_DIR / "v11_first_last_observation_events.csv"
    review_csv = OUT_DIR / "v11_human_review_queue.csv"

    write_csv(track_csv, track_fields, track_rows)
    write_csv(window_csv, window_fields, window_rows)
    write_csv(events_csv, event_fields, event_rows)
    write_csv(review_csv, review_fields, review_rows[:MAX_REVIEW_ROWS])

    evidence_counts = defaultdict(int)
    for row in track_rows:
        evidence_counts[row["temporal_evidence_level"]] += 1

    total_sampled_frames = len(frame_rows)
    frames_with_person = sum(1 for r in frame_rows if r["person_detections"] > 0)
    source_seconds = safe_float(v10_summary.get("approx_source_seconds_covered"), 0.0)

    summary = {
        "project": "PresenceIQ",
        "version": "V11",
        "status": "temporal_evidence_processing_complete",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_v10_run": str(V10_DIR),
        "source_video_member": v10_summary.get("archive_video_member"),
        "source_video_fps": v10_summary.get("source_video_fps"),
        "source_video_stride": v10_summary.get("video_stride"),
        "source_segment_approx_seconds": source_seconds,
        "sampled_frames": total_sampled_frames,
        "frames_with_person_detections": frames_with_person,
        "detection_csv_rows": detection_row_count,
        "detections_without_track_id": missing_track_id_rows,
        "unique_temporary_tracks": len(track_rows),
        "time_windows": len(window_rows),
        "window_seconds": WINDOW_SECONDS,
        "temporal_evidence_counts": dict(evidence_counts),
        "human_review_queue_rows": min(len(review_rows), MAX_REVIEW_ROWS),
        "thresholds": {
            "repeated_min_observed_frames": REPEATED_MIN_OBSERVED_FRAMES,
            "repeated_min_observed_duration_sec": REPEATED_MIN_OBSERVED_DURATION_SEC,
            "limited_min_observed_frames": LIMITED_MIN_OBSERVED_FRAMES,
            "note": "Exploratory engineering thresholds, not clinically/statistically validated attendance thresholds."
        },
        "identity_verification_performed": False,
        "physical_entry_exit_detection_performed": False,
        "attendance_decision_performed": False,
        "limitations": [
            "The source V10 run covers only a short sampled video segment, not a full class session.",
            "ByteTrack IDs are temporary and may change after occlusion or ID switches.",
            "First/last observed timestamps are not confirmed physical entry/exit times.",
            "Repeated detections do not establish a verified student identity.",
            "This output must not be used to mark a person present or absent."
        ],
        "outputs": {
            "track_temporal_evidence_csv": str(track_csv),
            "time_window_evidence_csv": str(window_csv),
            "first_last_observation_events_csv": str(events_csv),
            "human_review_queue_csv": str(review_csv),
        },
        "elapsed_seconds": round(time.time() - started, 2),
    }

    write_json_atomic(summary_out, summary)

    package_path = OUT_DIR / "PresenceIQ_V11_Temporal_Evidence_Results.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [summary_out, track_csv, window_csv, events_csv, review_csv]:
            z.write(p, arcname=p.name)

    log("\n" + "=" * 76)
    log("PRESENCEIQ V11 | COMPLETED")
    log("Sampled frames:", total_sampled_frames)
    log("Approx. source segment seconds:", round(source_seconds, 2))
    log("Unique temporary tracks:", len(track_rows))
    log("Time windows:", len(window_rows))
    log("Temporal evidence categories:", dict(evidence_counts))
    log("Human review queue:", min(len(review_rows), MAX_REVIEW_ROWS))
    log("Summary JSON:", summary_out)
    log("Track evidence CSV:", track_csv)
    log("Window evidence CSV:", window_csv)
    log("Observation events CSV:", events_csv)
    log("Human review CSV:", review_csv)
    log("Results ZIP:", package_path)
    log("No identity verification or attendance decision was performed.")
    log("=" * 76)
