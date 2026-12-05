# =============================================================================
# PRESENCEIQ V11.3.1 | MANUAL TRACKING GROUND-TRUTH BENCHMARK PACK
# ONE COLAB CELL | GOOGLE DRIVE | RESUMABLE | LOW RAM | NO MODEL TRAINING
#
# Creates 5 representative 6-second clips (one per temporal window), sampled
# at the exact V11.3 frame stride. At 25 FPS / stride 3: 50 frames per clip,
# 250 frames total. Exports V11.3 predictions for those exact source frames.
#
# Output: annotation videos, frame images, contact sheets, CSV templates,
# V11.3 prediction CSV, README, summary JSON and one ZIP.
# =============================================================================

# ------------------------------- USER SETTINGS -------------------------------
V11_RUN_DIR_OVERRIDE = ""   # Optional: paste exact .../run_<signature> folder
CLIP_SECONDS = 6.0
WINDOW_COUNT = 5
AUTO_DOWNLOAD_ZIP = True
# -----------------------------------------------------------------------------

import os, csv, json, math, shutil, zipfile, time
from pathlib import Path
from datetime import datetime, timezone

from google.colab import drive, files
drive.mount("/content/drive", force_remount=False)

import cv2
from PIL import Image, ImageDraw

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
V11_BASE = ROOT / "training_runs/v11_3_full_video_tracking"
PART1_ZIP = ROOT / "downloads/part1/part1.zip"
LOCAL_VIDEO = Path("/content/presenceiq_v11_3_1_source_video.avi")
VIDEO_MEMBER_SUFFIX = "/Data/Videos/001.avi"
OUT = ROOT / "reports/v11_3_1_manual_tracking_benchmark"
FRAMES_DIR = OUT / "frames"
VIDEOS_DIR = OUT / "annotation_videos"
SHEETS_DIR = OUT / "contact_sheets"
for d in (OUT, FRAMES_DIR, VIDEOS_DIR, SHEETS_DIR):
    d.mkdir(parents=True, exist_ok=True)

def log(*args):
    print(*args, flush=True)

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".partial")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def find_v11_run():
    if V11_RUN_DIR_OVERRIDE.strip():
        p = Path(V11_RUN_DIR_OVERRIDE.strip())
        if not p.is_dir():
            raise FileNotFoundError(f"V11_RUN_DIR_OVERRIDE does not exist: {p}")
        return p
    candidates = []
    if V11_BASE.exists():
        for p in V11_BASE.glob("run_*"):
            if ((p / "v11_3_full_video_tracking_summary.json").is_file()
                and (p / "v11_3_all_detections.csv").is_file()):
                candidates.append(p)
    if not candidates:
        raise FileNotFoundError(
            "Could not find V11.3 results in Drive. Expected "
            f"{V11_BASE}/run_*/v11_3_full_video_tracking_summary.json"
        )
    return max(candidates, key=lambda p: (p / "v11_3_full_video_tracking_summary.json").stat().st_mtime)

def get_video():
    if LOCAL_VIDEO.is_file() and LOCAL_VIDEO.stat().st_size > 100_000_000:
        return LOCAL_VIDEO, "reused_colab_local_video"
    if not PART1_ZIP.is_file():
        raise FileNotFoundError(
            "Source video is not in this Colab session and Part 1 ZIP was not found:\n"
            f"{PART1_ZIP}"
        )
    log("Extracting only Data/Videos/001.avi from Part 1 ZIP...")
    with zipfile.ZipFile(PART1_ZIP, "r") as z:
        matches = [n for n in z.namelist()
                   if n.replace("\\", "/").endswith(VIDEO_MEMBER_SUFFIX)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {VIDEO_MEMBER_SUFFIX} member; found {len(matches)}")
        info = z.getinfo(matches[0])
        free = shutil.disk_usage("/content").free
        if info.file_size > free * 0.90:
            raise OSError(f"Insufficient Colab disk space for {info.file_size/1024**3:.2f} GB video.")
        tmp = Path(str(LOCAL_VIDEO) + ".partial")
        with z.open(matches[0], "r") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        tmp.replace(LOCAL_VIDEO)
    return LOCAL_VIDEO, "extracted_from_part1_zip"

started = time.time()
RUN_DIR = find_v11_run()
SUMMARY_PATH = RUN_DIR / "v11_3_full_video_tracking_summary.json"
DETECTIONS_PATH = RUN_DIR / "v11_3_all_detections.csv"
summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

video_meta = summary["video"]
fps = float(video_meta["fps"])
nframes = int(video_meta["frames"])
duration = float(video_meta.get("duration_seconds", nframes / fps))
stride = int(summary["inference"]["frame_stride"])
chunk_seconds = float(summary["inference"]["chunk_seconds"])
core_chunk_frames = int(round(chunk_seconds * fps))
if abs(fps - 25.0) > 0.01 or stride != 3:
    log("NOTE: This benchmark follows the V11.3 run's actual FPS and stride.")
if CLIP_SECONDS <= 0 or WINDOW_COUNT != 5:
    raise ValueError("Use five temporal windows and a positive CLIP_SECONDS value.")
samples_per_clip_float = CLIP_SECONDS * fps / stride
samples_per_clip = int(round(samples_per_clip_float))
if abs(samples_per_clip_float - samples_per_clip) > 1e-6:
    raise ValueError("CLIP_SECONDS * FPS must be divisible by the V11.3 frame stride.")

VIDEO, VIDEO_SOURCE = get_video()
cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise RuntimeError(f"Could not open source video: {VIDEO}")
vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
actual_nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if actual_nframes != nframes:
    cap.release()
    raise RuntimeError(f"Video frame count mismatch: V11.3={nframes}, current={actual_nframes}")
if abs(actual_fps - fps) > 0.05:
    cap.release()
    raise RuntimeError(f"Video FPS mismatch: V11.3={fps}, current={actual_fps}")

log("=" * 78)
log("PRESENCEIQ V11.3.1 | MANUAL TRACKING BENCHMARK PACK")
log("V11.3 run:", RUN_DIR)
log("Video:", VIDEO, "|", vw, "x", vh, "|", fps, "FPS |", nframes, "frames")
log("V11.3 sampling stride:", stride, "| benchmark clip length:", CLIP_SECONDS, "sec")
log("Frames per clip:", samples_per_clip, "| total planned frames:", samples_per_clip * WINDOW_COUNT)
log("Output:", OUT)
log("=" * 78)

# Select one short clip centered in each of five equal temporal windows.
clip_specs = []
all_source_frames = set()
for wi in range(WINDOW_COUNT):
    window_start = wi * duration / WINDOW_COUNT
    window_end = (wi + 1) * duration / WINDOW_COUNT
    center = (window_start + window_end) / 2.0
    desired_start = center - CLIP_SECONDS / 2.0
    start_frame = int(round((desired_start * fps) / stride) * stride)
    source_frames = [start_frame + j * stride for j in range(samples_per_clip)]
    if source_frames[0] < 0 or source_frames[-1] >= nframes:
        raise RuntimeError(f"Selected frames out of video range in window {wi+1}.")
    chunks = {int(sf // core_chunk_frames) for sf in source_frames}
    if len(chunks) != 1:
        raise RuntimeError(
            f"Window {wi+1} clip crosses a V11.3 chunk boundary. "
            "Shorten CLIP_SECONDS or choose a different center."
        )
    spec = {
        "window_id": f"W{wi+1}",
        "window_start_sec": window_start,
        "window_end_sec": window_end,
        "clip_center_sec": center,
        "clip_start_frame": start_frame,
        "clip_start_sec": start_frame / fps,
        "clip_end_source_frame": source_frames[-1],
        "clip_end_sec": source_frames[-1] / fps,
        "chunk_index": next(iter(chunks)),
        "source_frames": source_frames,
    }
    clip_specs.append(spec)
    all_source_frames.update(source_frames)

# Read only predictions for the 250 selected exact V11.3 source frames.
frame_to_window = {}
for spec in clip_specs:
    for j, sf in enumerate(spec["source_frames"]):
        frame_to_window[sf] = (spec["window_id"], j)

prediction_fields = [
    "window_id", "frame_id", "clip_frame_index", "source_frame",
    "timestamp_sec", "v11_3_chunk_track_id", "local_track_id",
    "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"
]
prediction_rows = []
prediction_count_by_frame = {sf: 0 for sf in all_source_frames}
with DETECTIONS_PATH.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    required = {"source_frame", "is_core", "chunk_track_id", "x1", "y1", "x2", "y2"}
    if not required.issubset(set(reader.fieldnames or [])):
        raise RuntimeError("V11.3 detections CSV is missing required columns.")
    for r in reader:
        sf = int(float(r["source_frame"]))
        if sf not in all_source_frames or str(r["is_core"]).strip() not in ("1", "1.0", "True", "true"):
            continue
        wid, local_idx = frame_to_window[sf]
        frame_id = f"{wid}_F{local_idx+1:03d}"
        prediction_rows.append({
            "window_id": wid, "frame_id": frame_id,
            "clip_frame_index": local_idx + 1, "source_frame": sf,
            "timestamp_sec": round(sf / fps, 5),
            "v11_3_chunk_track_id": r["chunk_track_id"],
            "local_track_id": r["local_track_id"],
            "class_id": r["class_id"], "class_name": r["class_name"],
            "confidence": r["confidence"],
            "x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"]
        })
        prediction_count_by_frame[sf] += 1

write_csv(OUT / "v11_3_predictions_for_benchmark.csv", prediction_rows, prediction_fields)

# Extract the same exact frames V11.3 processed. Each clip is resumable independently.
manifest_rows = []
annotation_rows = []
for spec in clip_specs:
    wid = spec["window_id"]
    clip_frame_dir = FRAMES_DIR / wid
    clip_frame_dir.mkdir(parents=True, exist_ok=True)
    video_path = VIDEOS_DIR / f"{wid}_annotation_clip.mp4"
    image_paths = [clip_frame_dir / f"{wid}_F{j+1:03d}.jpg"
                   for j in range(samples_per_clip)]
    complete = all(p.is_file() and p.stat().st_size > 1000 for p in image_paths) and video_path.is_file()

    if complete:
        log(f"[{wid}] RESUME: existing frames and video reused.")
    else:
        log(f"[{wid}] Extracting {samples_per_clip} exact V11.3 frames...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(spec["clip_start_frame"]))
        first_pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        if first_pos != spec["clip_start_frame"]:
            raise RuntimeError(f"{wid}: decoder seek mismatch ({first_pos} vs {spec['clip_start_frame']}).")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, fps / stride, (vw, vh))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create MP4 annotation clip using mp4v codec.")

        for j, sf in enumerate(spec["source_frames"]):
            ok, frame = cap.read()
            if not ok:
                writer.release()
                cap.release()
                raise RuntimeError(f"{wid}: failed reading source frame {sf}.")
            actual_sf = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
            if actual_sf != sf:
                writer.release()
                cap.release()
                raise RuntimeError(f"{wid}: expected frame {sf}, decoded frame {actual_sf}.")
            image_path = image_paths[j]
            if not cv2.imwrite(str(image_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                writer.release()
                cap.release()
                raise RuntimeError(f"Could not save {image_path}")
            writer.write(frame)
            if j < samples_per_clip - 1:
                for _ in range(stride - 1):
                    if not cap.grab():
                        writer.release()
                        cap.release()
                        raise RuntimeError(f"{wid}: failed skipping to next sampled frame.")
        writer.release()

    # Frame manifest and one blank annotation row per image.
    for j, sf in enumerate(spec["source_frames"]):
        frame_id = f"{wid}_F{j+1:03d}"
        rel_image = str(image_paths[j].relative_to(OUT))
        timestamp = round(sf / fps, 5)
        manifest_rows.append({
            "frame_id": frame_id, "window_id": wid,
            "clip_frame_index": j + 1, "source_frame": sf,
            "source_time_sec": timestamp, "image_file": rel_image,
            "v11_3_prediction_count": prediction_count_by_frame[sf],
            "v11_3_chunk_index": spec["chunk_index"]
        })
        annotation_rows.append({
            "frame_id": frame_id, "window_id": wid,
            "clip_frame_index": j + 1, "source_frame": sf,
            "source_time_sec": timestamp, "image_file": rel_image,
            "manual_person_id": "", "x1": "", "y1": "", "x2": "", "y2": "",
            "visibility": "", "ignore_for_id_metrics": "", "annotator_notes": ""
        })

cap.release()

manifest_fields = [
    "frame_id", "window_id", "clip_frame_index", "source_frame",
    "source_time_sec", "image_file", "v11_3_prediction_count", "v11_3_chunk_index"
]
annotation_fields = [
    "frame_id", "window_id", "clip_frame_index", "source_frame",
    "source_time_sec", "image_file", "manual_person_id",
    "x1", "y1", "x2", "y2", "visibility",
    "ignore_for_id_metrics", "annotator_notes"
]
write_csv(OUT / "frame_manifest.csv", manifest_rows, manifest_fields)
write_csv(OUT / "manual_annotations_template.csv", annotation_rows, annotation_fields)

# Generate one contact sheet per window from original, unannotated frames.
for spec in clip_specs:
    wid = spec["window_id"]
    images = [FRAMES_DIR / wid / f"{wid}_F{j+1:03d}.jpg"
              for j in range(samples_per_clip)]
    cols, thumb_w, thumb_h, label_h = 5, 320, 180, 24
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for j, path in enumerate(images):
        im = Image.open(path).convert("RGB")
        im.thumbnail((thumb_w, thumb_h))
        x = (j % cols) * thumb_w
        y = (j // cols) * (thumb_h + label_h)
        sheet.paste(im, (x, y + label_h))
        draw.text((x + 4, y + 4), f"{wid} | frame {j+1:03d}", fill="black")
        im.close()
    sheet.save(SHEETS_DIR / f"{wid}_contact_sheet.jpg", quality=88)

# Annotation protocol: IDs are local to each six-second clip, never across windows.
readme = f"""# PresenceIQ V11.3.1 — Manual Tracking Benchmark

## Purpose
Create a small manually annotated ground-truth benchmark for evaluating the
existing V11.3 YOLO11n + ByteTrack predictions. This cell does not train a model
or run new inference.

## Sample design
- Source: AIRC-SMARTCLASS Part 1, video 001.avi.
- Video duration: {duration:.2f} seconds.
- Five clips: one centered in each equal temporal fifth of the video.
- Clip length: {CLIP_SECONDS:.1f} seconds.
- Sampling: every {stride} source frames, exactly matching V11.3.
- Frames: {samples_per_clip} per clip, {samples_per_clip * WINDOW_COUNT} total.
- All selected frames are exact source frames present in the V11.3 detections CSV.

## Important identity rule
Assign person IDs only within each clip. Use IDs such as W1_P01, W1_P02 in W1,
W2_P01, W2_P02 in W2, etc. Do not assume that a person in W1 is the same person
in W2. The clips are separated in time and cross-window identity is not part of
this benchmark.

## Recommended annotation workflow
1. Create five separate video annotation tasks using the five MP4 files in
   `annotation_videos/`.
2. Use CVAT (or another video annotation tool) with a single label: `person`.
3. Use TRACK mode and assign one persistent track ID per visible person within
   each six-second clip.
4. Annotate the visible body bounding box, not an imagined fully occluded body.
5. Mark partially occluded people as `occluded` when the person can still be
   located reliably. If identity or location is genuinely ambiguous, mark the
   object as ignored/uncertain rather than inventing an ID.
6. Export annotations in MOT format if available, or CVAT video XML. Keep each
   window as a separate sequence.
7. Do not use the V11.3 prediction CSV to decide the ground-truth IDs. Annotate
   independently to reduce confirmation bias.

## CSV template
`manual_annotations_template.csv` contains one blank row per frame. If using a
spreadsheet workflow, duplicate a frame's row once per visible person and fill:
- `manual_person_id`: stable within that clip, e.g. W3_P04.
- `x1,y1,x2,y2`: pixel coordinates in the original 1920x1080 frame.
- `visibility`: visible / occluded / uncertain.
- `ignore_for_id_metrics`: 0 or 1.
The CSV template is a convenience; a video annotation tool is recommended for
consistent box drawing and track identity.

## Predictions
`v11_3_predictions_for_benchmark.csv` contains the original V11.3 detections and
chunk-local track IDs for the exact same source frames. These are predictions,
not ground truth. Keep them separate from manual annotations.

## Evaluation limits
Do not claim IDF1, HOTA, MOTA, ID-switch rate, or attendance accuracy until the
manual annotations are completed, reviewed, and converted into a compatible
ground-truth format. Report the five clips as a small validation sample, not as
a statistically representative full-dataset benchmark.

## Files
- `annotation_videos/`: five short MP4 clips for track annotation.
- `frames/`: original sampled frames.
- `contact_sheets/`: visual overview per clip.
- `frame_manifest.csv`: exact source frame and timestamp mapping.
- `manual_annotations_template.csv`: blank object-level annotation template.
- `v11_3_predictions_for_benchmark.csv`: existing V11.3 predictions.
- `v11_3_1_benchmark_summary.json`: extraction and prediction coverage.
"""

(OUT / "ANNOTATION_README.md").write_text(readme, encoding="utf-8")

predicted_frames = sum(1 for sf, n in prediction_count_by_frame.items() if n > 0)
summary_out = {
    "version": "V11.3.1",
    "status": "annotation_pack_ready",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "source_v11_run": str(RUN_DIR),
    "source_video": str(VIDEO),
    "video_source": VIDEO_SOURCE,
    "video": {"width": vw, "height": vh, "fps": fps, "frames": nframes,
              "duration_seconds": duration},
    "sampling": {"window_count": WINDOW_COUNT, "clip_seconds": CLIP_SECONDS,
                 "v11_3_frame_stride": stride, "samples_per_clip": samples_per_clip,
                 "total_frames": samples_per_clip * WINDOW_COUNT,
                 "sample_rate_fps": fps / stride,
                 "exact_v11_3_source_frames": True},
    "prediction_coverage": {
        "selected_frames": len(all_source_frames),
        "frames_with_at_least_one_v11_3_prediction": predicted_frames,
        "prediction_rows": len(prediction_rows),
        "coverage_fraction": round(predicted_frames / max(1, len(all_source_frames)), 6)
    },
    "clips": [
        {k: v for k, v in s.items() if k != "source_frames"}
        for s in clip_specs
    ],
    "important_limits": [
        "No model training or new inference was performed.",
        "Manual identity annotations have not yet been created.",
        "Person IDs must be assigned independently within each clip.",
        "No identity should be inferred across the five separated clips.",
        "Tracking metrics must not be reported until ground truth is reviewed."
    ],
    "elapsed_seconds": round(time.time() - started, 2)
}
write_json(OUT / "v11_3_1_benchmark_summary.json", summary_out)

# Build ZIP incrementally; never load all images into RAM.
zip_path = OUT / "PresenceIQ_V11_3_1_Manual_Tracking_Benchmark.zip"
tmp_zip = Path(str(zip_path) + ".partial")
tmp_zip.unlink(missing_ok=True)
with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and p not in (zip_path, tmp_zip) and not p.name.endswith(".partial"):
            z.write(p, p.relative_to(OUT))
tmp_zip.replace(zip_path)

log("\n" + "=" * 78)
log("PRESENCEIQ V11.3.1 | BENCHMARK PACK COMPLETE")
log("Frames extracted:", len(manifest_rows))
log("V11.3 prediction rows:", len(prediction_rows))
log("Frames with predictions:", predicted_frames, "/", len(all_source_frames))
log("Annotation videos:", WINDOW_COUNT)
log("Annotation template:", OUT / "manual_annotations_template.csv")
log("Predictions:", OUT / "v11_3_predictions_for_benchmark.csv")
log("Summary:", OUT / "v11_3_1_benchmark_summary.json")
log("Results ZIP:", zip_path)
log("No model training, no new inference, no identity merging.")
log("=" * 78)

if AUTO_DOWNLOAD_ZIP:
    files.download(str(zip_path))
