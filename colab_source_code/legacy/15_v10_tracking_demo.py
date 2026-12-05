# =============================================================================
# PRESENCEIQ V10 | YOLO11n + BYTETRACK | LOW-RAM VIDEO TRACKING DEMO
# ONE CELL | GOOGLE COLAB | ONE VIDEO | STREAMING | NO TRAINING
#
# Purpose:
#   - Load the already-trained V9 best.pt checkpoint.
#   - Read ONE source video directly from the Part 1 ZIP archive.
#   - Track PERSON detections only (class 0) with ByteTrack.
#   - Process one frame at a time with a strict frame cap.
#   - Save detection rows, per-frame counts, track summaries and a short preview.
#
# Important:
#   - ByteTrack IDs are temporary tracking IDs, NOT verified student identities.
#   - Track duration is observation duration, NOT proof of class attendance.
#   - This demo does not perform face recognition or mark attendance.
# =============================================================================

# ------------------------------- USER SETTINGS --------------------------------
from pathlib import Path
ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")

ARCHIVE_CANDIDATES = [
    ROOT / "downloads/part1/part1.zip",
    ROOT / "downloads/part1.zip",
]
V9_RUN_DIR = ROOT / "training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42"
V9_BEST_EXPECTED = V9_RUN_DIR / "weights/best.pt"

# Select one video from the 17 source videos listed from the archive.
# 0 = first video in sorted order. Change this only if you want another clip.
VIDEO_INDEX = 0

# Free-Colab-safe settings. Increase only after this short run completes.
IMAGE_SIZE = 640
VIDEO_STRIDE = 3                 # Process every 3rd source frame
MAX_PROCESSED_FRAMES = 120       # About 12 seconds from a 30 FPS source
DETECT_CONFIDENCE = 0.10         # Keep low-confidence candidates for ByteTrack
NMS_IOU = 0.50
MAX_DETECTIONS_PER_FRAME = 100
PERSON_CLASS_ID = 0
SAVE_ANNOTATED_VIDEO = True
SNAPSHOT_EVERY = 30              # Save a preview frame every 30 processed frames
MAX_SNAPSHOTS = 6
FORCE_RERUN = False              # Set True to overwrite a completed run

RUN_DIR = ROOT / "training_runs/v10_yolo11n_bytetrack_demo" / f"sample_video_{VIDEO_INDEX:02d}"
LOCAL_WORK = Path("/content/presenceiq_v10_work")
LOCAL_VIDEO = LOCAL_WORK / "source_sample_video.mp4"
LOCAL_ANNOTATED = LOCAL_WORK / "annotated_preview.mp4"

# ------------------------------- DRIVE / IMPORTS -------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import os, sys, csv, json, time, shutil, zipfile, gc, subprocess
from datetime import datetime, timezone
from collections import defaultdict

def log(*items):
    print(*items, flush=True)

def save_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def find_archive():
    for p in ARCHIVE_CANDIDATES:
        if p.is_file():
            return p
    search_root = ROOT / "downloads"
    if search_root.is_dir():
        found = sorted(search_root.rglob("part1.zip"))
        if found:
            return found[0]
    return None

def find_v9_checkpoint():
    if V9_BEST_EXPECTED.is_file():
        return V9_BEST_EXPECTED
    if V9_RUN_DIR.is_dir():
        candidates = sorted(
            V9_RUN_DIR.rglob("best.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        if candidates:
            return candidates[0]
    return None

def list_video_members(zf):
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".mpeg", ".mpg"}
    members = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        suffix = Path(info.filename).suffix.lower()
        if suffix in video_exts and info.file_size > 1024 * 1024:
            members.append(info)
    return sorted(members, key=lambda x: x.filename.lower())

def extract_one_video(archive_path, video_index, destination):
    with zipfile.ZipFile(archive_path, "r") as zf:
        members = list_video_members(zf)
        if not members:
            raise FileNotFoundError("No supported video files were found inside the Part 1 ZIP.")
        log("\nSOURCE VIDEOS FOUND:", len(members))
        for i, info in enumerate(members[:25]):
            log(f"  [{i}] {info.filename} | {info.file_size / (1024**2):.1f} MB")
        if video_index < 0 or video_index >= len(members):
            raise IndexError(
                f"VIDEO_INDEX={video_index} is invalid. Choose 0 to {len(members)-1}."
            )
        chosen = members[video_index]
        destination.parent.mkdir(parents=True, exist_ok=True)
        log("\nSelected video:", chosen.filename)
        log("Uncompressed video size:", f"{chosen.file_size / (1024**2):.1f} MB")
        copied = 0
        with zf.open(chosen, "r") as source, open(destination, "wb") as target:
            while True:
                chunk = source.read(8 * 1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                copied += len(chunk)
                if copied and copied % (128 * 1024 * 1024) < len(chunk):
                    log(f"  Extracted {copied / (1024**2):.0f} MB")
        if copied != chosen.file_size:
            raise IOError(f"Extracted size mismatch: {copied} vs {chosen.file_size}")
        return chosen.filename, chosen.file_size, len(members)

def write_csv_header(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

# Completed run guard: do not accidentally process the same video again.
summary_path = RUN_DIR / "v10_tracking_summary.json"
if summary_path.is_file() and not FORCE_RERUN:
    existing = json.loads(summary_path.read_text(encoding="utf-8"))
    log("=" * 78)
    log("PRESENCEIQ V10 | COMPLETED TRACKING RUN FOUND")
    log("Run folder:", RUN_DIR)
    log("Selected archive video:", existing.get("archive_video_member"))
    log("Processed frames:", existing.get("processed_frames"))
    log("Unique temporary person tracks:", existing.get("unique_person_tracks"))
    log("Set FORCE_RERUN=True only if you deliberately want to rerun.")
    log("=" * 78)
else:
    archive_path = find_archive()
    checkpoint = find_v9_checkpoint()

    if archive_path is None:
        raise FileNotFoundError(
            "Part 1 ZIP not found. Expected: " + str(ARCHIVE_CANDIDATES[0])
        )
    if checkpoint is None:
        raise FileNotFoundError(
            "V9 best.pt not found under: " + str(V9_RUN_DIR)
        )

    log("=" * 78)
    log("PRESENCEIQ V10 | YOLO11n + BYTETRACK | LOW-RAM SAMPLE VIDEO")
    log("Archive:", archive_path)
    log("V9 checkpoint:", checkpoint)
    log("Video index:", VIDEO_INDEX)
    log("Frame stride:", VIDEO_STRIDE)
    log("Maximum processed frames:", MAX_PROCESSED_FRAMES)
    log("=" * 78)

    # Install only the required inference package if absent.
    try:
        import ultralytics
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])
        import ultralytics

    try:
        import cv2
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
        import cv2

    import torch
    from ultralytics import YOLO

    device = "0" if torch.cuda.is_available() else "cpu"
    use_half = bool(torch.cuda.is_available())
    log("Ultralytics version:", getattr(ultralytics, "__version__", "unknown"))
    log("Device:", "GPU (CUDA)" if device == "0" else "CPU")
    if device == "cpu":
        log("CPU mode selected. The sample is deliberately capped to a short clip.")

    # Restart incomplete runs from the beginning so ByteTrack's internal state
    # is consistent. The clip is short and only one video is processed.
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    SNAP_DIR = RUN_DIR / "snapshots"
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    if LOCAL_VIDEO.exists():
        LOCAL_VIDEO.unlink()
    if LOCAL_ANNOTATED.exists():
        LOCAL_ANNOTATED.unlink()

    archive_member, archive_video_bytes, archive_video_count = extract_one_video(
        archive_path, VIDEO_INDEX, LOCAL_VIDEO
    )

    # Read video metadata without loading video frames into RAM.
    cap = cv2.VideoCapture(str(LOCAL_VIDEO))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the extracted source video.")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 0:
        source_fps = 30.0
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    source_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if source_width <= 0 or source_height <= 0:
        raise RuntimeError("Could not determine source video dimensions.")

    output_fps = max(1.0, source_fps / VIDEO_STRIDE)
    log("\nVIDEO METADATA")
    log("Resolution:", f"{source_width}x{source_height}")
    log("Source FPS:", source_fps)
    log("Source total frames:", source_total_frames)
    log("Approx. source duration (sec):",
        round(source_total_frames / source_fps, 2) if source_total_frames else "unknown")
    log("Expected sampled duration (sec):",
        round(MAX_PROCESSED_FRAMES * VIDEO_STRIDE / source_fps, 2))

    # Explicit ByteTrack config. track_buffer is measured in processed frames.
    tracker_yaml = RUN_DIR / "bytetrack_presenceiq.yaml"
    tracker_yaml.write_text(
        "tracker_type: bytetrack\n"
        "track_high_thresh: 0.25\n"
        "track_low_thresh: 0.10\n"
        "new_track_thresh: 0.25\n"
        "track_buffer: 30\n"
        "match_thresh: 0.80\n"
        "fuse_score: True\n",
        encoding="utf-8"
    )

    detections_csv = RUN_DIR / "v10_track_detections.csv"
    frame_csv = RUN_DIR / "v10_frame_summary.csv"
    track_csv = RUN_DIR / "v10_track_summary.csv"
    progress_json = RUN_DIR / "v10_progress.json"
    snapshots = []

    detection_fields = [
        "processed_frame", "source_frame", "timestamp_sec", "video_member",
        "track_id", "class_id", "class_name", "confidence",
        "x1", "y1", "x2", "y2"
    ]
    frame_fields = [
        "processed_frame", "source_frame", "timestamp_sec",
        "person_detections", "tracked_person_ids"
    ]
    write_csv_header(detections_csv, detection_fields)
    write_csv_header(frame_csv, frame_fields)

    # Load V9 checkpoint, no training and no gradient computation.
    model = YOLO(str(checkpoint))
    names = model.names
    class_name = names.get(PERSON_CLASS_ID, "person") if isinstance(names, dict) else names[PERSON_CLASS_ID]
    if str(class_name).lower() != "person":
        log("WARNING: Class 0 name is", class_name, "rather than 'person'.")
        log("Tracking will still use configured class ID 0; verify your class mapping.")

    # Video writer is local during processing; copy the small finished preview to Drive.
    writer = None
    if SAVE_ANNOTATED_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(LOCAL_ANNOTATED), fourcc, output_fps, (source_width, source_height)
        )
        if not writer.isOpened():
            log("WARNING: MP4 writer unavailable; CSV tracking outputs will still be saved.")
            writer.release()
            writer = None

    track_state = {}
    total_detections = 0
    untracked_detections = 0
    processed_frames = 0
    peak_detections = 0
    t0 = time.time()

    # Streaming inference: no list of all frames/results is built in RAM.
    results_stream = model.track(
        source=str(LOCAL_VIDEO),
        stream=True,
        persist=True,
        tracker=str(tracker_yaml),
        imgsz=IMAGE_SIZE,
        conf=DETECT_CONFIDENCE,
        iou=NMS_IOU,
        classes=[PERSON_CLASS_ID],
        max_det=MAX_DETECTIONS_PER_FRAME,
        device=device,
        half=use_half,
        vid_stride=VIDEO_STRIDE,
        batch=1,
        verbose=False,
        save=False,
    )

    try:
        with detections_csv.open("a", newline="", encoding="utf-8-sig") as det_file, \
             frame_csv.open("a", newline="", encoding="utf-8-sig") as frm_file:
            det_writer = csv.DictWriter(det_file, fieldnames=detection_fields)
            frm_writer = csv.DictWriter(frm_file, fieldnames=frame_fields)

            for result in results_stream:
                processed_frames += 1
                source_frame = (processed_frames - 1) * VIDEO_STRIDE
                timestamp_sec = source_frame / source_fps

                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.detach().cpu().tolist()
                    cls_ids = boxes.cls.detach().cpu().int().tolist()
                    confs = boxes.conf.detach().cpu().tolist()
                    if boxes.id is not None:
                        track_ids = boxes.id.detach().cpu().int().tolist()
                    else:
                        track_ids = [None] * len(xyxy)
                else:
                    xyxy, cls_ids, confs, track_ids = [], [], [], []

                annotated = result.orig_img.copy() if SAVE_ANNOTATED_VIDEO else None
                frame_track_ids = set()

                for box, cls_id, conf, track_id in zip(xyxy, cls_ids, confs, track_ids):
                    x1, y1, x2, y2 = [float(v) for v in box]
                    tid = int(track_id) if track_id is not None else None
                    if tid is None:
                        untracked_detections += 1
                    else:
                        frame_track_ids.add(tid)
                        if tid not in track_state:
                            track_state[tid] = {
                                "track_id": tid,
                                "first_processed_frame": processed_frames,
                                "last_processed_frame": processed_frames,
                                "first_seen_sec": timestamp_sec,
                                "last_seen_sec": timestamp_sec,
                                "observed_frames": 0,
                                "max_confidence": float(conf),
                                "class_id": int(cls_id),
                                "class_name": str(class_name),
                            }
                        state = track_state[tid]
                        state["last_processed_frame"] = processed_frames
                        state["last_seen_sec"] = timestamp_sec
                        state["observed_frames"] += 1
                        state["max_confidence"] = max(state["max_confidence"], float(conf))

                    det_writer.writerow({
                        "processed_frame": processed_frames,
                        "source_frame": source_frame,
                        "timestamp_sec": round(timestamp_sec, 4),
                        "video_member": archive_member,
                        "track_id": "" if tid is None else tid,
                        "class_id": int(cls_id),
                        "class_name": str(class_name),
                        "confidence": round(float(conf), 6),
                        "x1": round(x1, 2), "y1": round(y1, 2),
                        "x2": round(x2, 2), "y2": round(y2, 2),
                    })

                    if annotated is not None:
                        p1 = (int(max(0, x1)), int(max(0, y1)))
                        p2 = (int(min(source_width - 1, x2)), int(min(source_height - 1, y2)))
                        cv2.rectangle(annotated, p1, p2, (40, 220, 80), 2)
                        label = f"ID {tid}" if tid is not None else "ID ?"
                        label += f" person {float(conf):.2f}"
                        cv2.putText(
                            annotated, label, (p1[0], max(20, p1[1] - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 80), 2,
                            cv2.LINE_AA
                        )

                frame_detections = len(xyxy)
                total_detections += frame_detections
                peak_detections = max(peak_detections, frame_detections)
                frm_writer.writerow({
                    "processed_frame": processed_frames,
                    "source_frame": source_frame,
                    "timestamp_sec": round(timestamp_sec, 4),
                    "person_detections": frame_detections,
                    "tracked_person_ids": len(frame_track_ids),
                })

                if writer is not None and annotated is not None:
                    writer.write(annotated)

                if (
                    processed_frames == 1
                    or processed_frames % SNAPSHOT_EVERY == 0
                ) and len(snapshots) < MAX_SNAPSHOTS and annotated is not None:
                    snap_path = SNAP_DIR / f"frame_{processed_frames:04d}.jpg"
                    cv2.imwrite(str(snap_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    snapshots.append(str(snap_path))

                # Flush output and save a small progress marker every 10 frames.
                if processed_frames % 10 == 0:
                    det_file.flush()
                    frm_file.flush()
                    save_json_atomic(progress_json, {
                        "status": "running",
                        "processed_frames": processed_frames,
                        "max_processed_frames": MAX_PROCESSED_FRAMES,
                        "updated_utc": datetime.now(timezone.utc).isoformat(),
                        "note": "If interrupted, rerun from frame 0 to preserve ByteTrack state."
                    })
                    log(
                        f"Processed {processed_frames}/{MAX_PROCESSED_FRAMES} frames | "
                        f"detections={total_detections} | tracks={len(track_state)}"
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                if processed_frames >= MAX_PROCESSED_FRAMES:
                    break

                del result, boxes, xyxy, cls_ids, confs, track_ids, annotated
    finally:
        try:
            results_stream.close()
        except Exception:
            pass
        if writer is not None:
            writer.release()
        del results_stream
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save final track summary.
    track_rows = []
    for tid, state in sorted(track_state.items()):
        first_sec = state["first_seen_sec"]
        last_sec = state["last_seen_sec"]
        track_rows.append({
            **state,
            "observed_duration_sec": round(max(0.0, last_sec - first_sec), 3),
            "note": "Temporary ByteTrack observation; not a verified identity or attendance decision."
        })

    track_fields = [
        "track_id", "class_id", "class_name",
        "first_processed_frame", "last_processed_frame",
        "first_seen_sec", "last_seen_sec", "observed_frames",
        "observed_duration_sec", "max_confidence", "note"
    ]
    with track_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=track_fields)
        w.writeheader()
        w.writerows(track_rows)

    if writer is not None and LOCAL_ANNOTATED.is_file():
        drive_video = RUN_DIR / "v10_annotated_tracking_preview.mp4"
        shutil.copy2(LOCAL_ANNOTATED, drive_video)
    else:
        drive_video = None

    elapsed = time.time() - t0
    summary = {
        "project": "PresenceIQ",
        "version": "V10",
        "status": "tracking_demo_complete",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "archive_path": str(archive_path),
        "archive_video_member": archive_member,
        "archive_video_count": archive_video_count,
        "archive_video_size_bytes": archive_video_bytes,
        "checkpoint": str(checkpoint),
        "model": "YOLO11n fine-tuned V9 checkpoint",
        "tracking_algorithm": "ByteTrack",
        "tracked_class_id": PERSON_CLASS_ID,
        "tracked_class_name": str(class_name),
        "face_recognition_performed": False,
        "identity_verification_performed": False,
        "attendance_decision_performed": False,
        "source_video_fps": source_fps,
        "source_video_resolution": [source_width, source_height],
        "source_video_total_frames": source_total_frames,
        "video_stride": VIDEO_STRIDE,
        "processed_frames": processed_frames,
        "approx_source_frames_covered": processed_frames * VIDEO_STRIDE,
        "approx_source_seconds_covered": round(processed_frames * VIDEO_STRIDE / source_fps, 3),
        "inference_image_size": IMAGE_SIZE,
        "inference_confidence": DETECT_CONFIDENCE,
        "device": "cuda" if device == "0" else "cpu",
        "unique_person_tracks": len(track_state),
        "total_person_detections": total_detections,
        "untracked_person_detections": untracked_detections,
        "peak_person_detections_per_sampled_frame": peak_detections,
        "elapsed_seconds": round(elapsed, 2),
        "track_csv": str(track_csv),
        "detection_csv": str(detections_csv),
        "frame_csv": str(frame_csv),
        "annotated_video": str(drive_video) if drive_video else None,
        "snapshots": snapshots,
        "interpretation": (
            "Track IDs are temporary within this video. First/last seen times and "
            "observed duration describe detections only; they are not verified "
            "person identities, continuous physical presence, or attendance."
        ),
    }
    save_json_atomic(summary_path, summary)
    save_json_atomic(progress_json, {
        "status": "complete",
        "processed_frames": processed_frames,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })

    # Package compact outputs for easy sharing.
    package_path = RUN_DIR / "PresenceIQ_V10_ByteTrack_Demo_Results.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [summary_path, detections_csv, frame_csv, track_csv, tracker_yaml, progress_json]:
            if p.is_file():
                z.write(p, arcname=p.name)
        for p in SNAP_DIR.glob("*.jpg"):
            z.write(p, arcname="snapshots/" + p.name)
        if drive_video and Path(drive_video).is_file():
            z.write(drive_video, arcname=Path(drive_video).name)

    log("\n" + "=" * 78)
    log("PRESENCEIQ V10 | TRACKING DEMO SUMMARY")
    log("Selected video:", archive_member)
    log("Processed frames:", processed_frames)
    log("Unique temporary person tracks:", len(track_state))
    log("Total person detections:", total_detections)
    log("Untracked detections:", untracked_detections)
    log("Elapsed seconds:", round(elapsed, 2))
    log("Summary JSON:", summary_path)
    log("Track CSV:", track_csv)
    log("Detection CSV:", detections_csv)
    log("Frame CSV:", frame_csv)
    log("Annotated preview:", drive_video)
    log("Results ZIP:", package_path)
    log("No face recognition or attendance decision was performed.")
    log("=" * 78)

    # Display only a few small snapshots, not the entire video.
    try:
        from IPython.display import display, Image as IPyImage
        for snap in snapshots[:4]:
            display(IPyImage(filename=snap))
    except Exception as e:
        log("Snapshot display skipped:", repr(e))

    # Release the model after the short sample.
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
