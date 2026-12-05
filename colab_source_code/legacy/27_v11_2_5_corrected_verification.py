# =============================================================================
# PRESENCEIQ V11.2.5 | CORRECTED TRACK VERIFICATION
# ONE COLAB CELL | GOOGLE DRIVE | CPU ONLY | NO YOLO | NO TRAINING
# Fixes V11.2.4 crop-overlay contamination and adds the ID 29 -> ID 21
# context-switch hypothesis observed at source frames 120 and 129.
# No identity verification, automatic ID merging, face recognition or attendance.
# =============================================================================

from google.colab import drive, files
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
import csv, json, math, shutil, zipfile, re
import cv2
from PIL import Image, ImageDraw
from IPython.display import display, Image as DisplayImage

# ------------------------------- SETTINGS -------------------------------------
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
V10 = ROOT / "training_runs/v10_yolo11n_bytetrack_demo/sample_video_00"
V11 = ROOT / "training_runs/v11_1_tracking_reliability_audit/sample_video_00"
TARGET_IDS = {"21", "29", "31", "46"}
MAX_SAMPLES_PER_TRACK = 10
CONTEXT_PADDING = 1.35
MIN_CROP_W, MIN_CROP_H = 320, 320
MAX_CROP_W, MAX_CROP_H = 1000, 850
JPEG_QUALITY = 90
FORCE_REBUILD = False

# Optional path overrides. Leave blank for automatic discovery.
MANUAL_VIDEO_PATH = ""       # e.g. /content/presenceiq_v11_2_source_video.avi
MANUAL_ARCHIVE_PATH = ""     # e.g. /content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/downloads/part1/part1.zip
MANUAL_VIDEO_MEMBER = ""     # exact ZIP member path, only if auto-detection fails
MANUAL_DETECTIONS_CSV = ""   # exact V10 detection CSV path, only if auto-detection fails
MANUAL_FRAME_SUMMARY_CSV = ""# exact V10 frame summary CSV path, optional

OUT = ROOT / "training_runs/v11_2_5_corrected_track_verification/sample_video_00"
FULL_DIR = OUT / "annotated_full_frames"
CLEAN_DIR = OUT / "clean_context_crops"
FULL_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"21": (0, 220, 0), "46": (0, 180, 255), "29": (255, 120, 0), "31": (220, 0, 220)}


def log(*args):
    print(*args, flush=True)


def as_int(value, default=-1):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def as_float(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def sort_id(value):
    value = str(value)
    return (0, int(value)) if value.isdigit() else (1, value)


def read_csv_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def norm_header(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


ALIASES = {
    "track_id": ["track_id", "trackid", "tracker_id", "object_id", "id"],
    "processed_frame": ["processed_frame", "processedframe", "frame_idx", "frame_index", "frame_id", "frame"],
    "source_frame": ["source_frame", "sourceframe", "video_frame", "original_frame", "source_frame_idx"],
    "timestamp_sec": ["timestamp_sec", "timestamp", "time_sec", "seconds", "time"],
    "class_id": ["class_id", "classid", "cls", "category_id"],
    "class_name": ["class_name", "classname", "label", "class"],
    "confidence": ["confidence", "conf", "score", "probability"],
    "x1": ["x1", "xmin", "bbox_x1", "left", "x_min"],
    "y1": ["y1", "ymin", "bbox_y1", "top", "y_min"],
    "x2": ["x2", "xmax", "bbox_x2", "right", "x_max"],
    "y2": ["y2", "ymax", "bbox_y2", "bottom", "y_max"],
}


def map_columns(fieldnames):
    lookup = {norm_header(k): k for k in (fieldnames or [])}
    result = {}
    for canonical, names in ALIASES.items():
        for name in names:
            key = norm_header(name)
            if key in lookup:
                result[canonical] = lookup[key]
                break
    # Alternative xyxy format with a common bbox prefix.
    if not all(k in result for k in ("x1", "y1", "x2", "y2")):
        for prefix in ("bbox", "box", "xyxy"):
            keys = [prefix + "x1", prefix + "y1", prefix + "x2", prefix + "y2"]
            if all(k in lookup for k in keys):
                for c, k in zip(("x1", "y1", "x2", "y2"), keys):
                    result[c] = lookup[k]
                break
    return result


def find_csv_with_columns(folder, required, preferred_names=()):
    folder = Path(folder)
    if not folder.exists():
        return None
    candidates = []
    for p in folder.rglob("*.csv"):
        try:
            with p.open("r", newline="", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                header = next(reader, [])
            mapped = map_columns(header)
            if all(k in mapped for k in required):
                score = sum(1 for name in preferred_names if name.lower() in p.name.lower())
                candidates.append((score, p.stat().st_size, p, mapped))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


# ------------------------------- LOCATE INPUTS ---------------------------------
if MANUAL_DETECTIONS_CSV:
    DET_CSV = Path(MANUAL_DETECTIONS_CSV)
else:
    DET_CSV = V10 / "v10_track_detections.csv"
    if not DET_CSV.is_file():
        DET_CSV = find_csv_with_columns(
            V10,
            required=("track_id", "processed_frame", "x1", "y1", "x2", "y2"),
            preferred_names=("track_detections", "detections", "tracks"),
        )
if not DET_CSV or not Path(DET_CSV).is_file():
    raise FileNotFoundError(
        "Could not find V10 track detections CSV. Set MANUAL_DETECTIONS_CSV. "
        f"Expected under: {V10}"
    )

if MANUAL_FRAME_SUMMARY_CSV:
    FRAME_CSV = Path(MANUAL_FRAME_SUMMARY_CSV)
else:
    FRAME_CSV = V10 / "v10_frame_summary.csv"
    if not FRAME_CSV.is_file():
        FRAME_CSV = find_csv_with_columns(
            V10,
            required=("processed_frame", "source_frame"),
            preferred_names=("frame_summary", "frame_map"),
        )

CAND_CSV = V11 / "v11_1_possible_id_fragmentation_candidates.csv"
if not CAND_CSV.is_file():
    # Search only within the V11.1 output folder; do not select unrelated CSVs.
    matches = list(V11.rglob("*fragmentation*candidate*.csv")) if V11.exists() else []
    if matches:
        CAND_CSV = matches[0]
    else:
        raise FileNotFoundError(f"V11.1 candidate CSV not found: {CAND_CSV}")

log("=" * 78)
log("PRESENCEIQ V11.2.5 | CORRECTED TRACK VERIFICATION")
log("V10 detections:", DET_CSV)
log("V10 frame map:", FRAME_CSV if FRAME_CSV and Path(FRAME_CSV).is_file() else "not available")
log("V11.1 candidates:", CAND_CSV)
log("Output:", OUT)
log("=" * 78)

# ------------------------------- FRAME MAP -------------------------------------
frame_map = {}
if FRAME_CSV and Path(FRAME_CSV).is_file():
    rows = read_csv_rows(FRAME_CSV)
    if rows:
        cmap = map_columns(rows[0].keys())
        pf_key = cmap.get("processed_frame")
        sf_key = cmap.get("source_frame")
        ts_key = cmap.get("timestamp_sec")
        if pf_key and sf_key:
            for row in rows:
                pf = as_int(row.get(pf_key))
                sf = as_int(row.get(sf_key))
                if pf >= 0 and sf >= 0:
                    frame_map[pf] = {
                        "source_frame": sf,
                        "timestamp_sec": as_float(row.get(ts_key)) if ts_key else None,
                    }

# ------------------------------- LOAD DETECTIONS -------------------------------
all_by_pf = defaultdict(list)
tracks = defaultdict(list)
with Path(DET_CSV).open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    cmap = map_columns(reader.fieldnames)
    required = ("track_id", "processed_frame", "x1", "y1", "x2", "y2")
    missing = [k for k in required if k not in cmap]
    if missing:
        raise ValueError(
            f"Detection CSV is missing required fields {missing}. "
            f"Found columns: {reader.fieldnames}"
        )

    for raw in reader:
        tid = str(raw.get(cmap["track_id"]) or "").strip()
        pf = as_int(raw.get(cmap["processed_frame"]))
        if not tid or pf < 0:
            continue
        sf = as_int(raw.get(cmap["source_frame"])) if cmap.get("source_frame") else -1
        ts = as_float(raw.get(cmap["timestamp_sec"])) if cmap.get("timestamp_sec") else None
        if sf < 0 and pf in frame_map:
            sf = frame_map[pf]["source_frame"]
        if ts is None and pf in frame_map:
            ts = frame_map[pf]["timestamp_sec"]
        if sf < 0:
            raise ValueError(
                "No source_frame value or processed-to-source frame map was found. "
                "Set MANUAL_FRAME_SUMMARY_CSV to the V10 frame summary CSV."
            )
        box = [as_float(raw.get(cmap[k])) for k in ("x1", "y1", "x2", "y2")]
        if any(v is None for v in box):
            continue
        rec = {
            "track_id": tid,
            "processed_frame": pf,
            "source_frame": sf,
            "timestamp_sec": ts if ts is not None else None,
            "class_id": str(raw.get(cmap["class_id"]) or "") if cmap.get("class_id") else "",
            "class_name": str(raw.get(cmap["class_name"]) or "").lower() if cmap.get("class_name") else "",
            "confidence": as_float(raw.get(cmap["confidence"]), 0.0) if cmap.get("confidence") else 0.0,
            "box": box,
        }
        all_by_pf[pf].append(rec)
        if tid in TARGET_IDS:
            tracks[tid].append(rec)

for tid in TARGET_IDS:
    tracks[tid].sort(key=lambda r: (r["processed_frame"], r["source_frame"]))
missing_tracks = [tid for tid in TARGET_IDS if not tracks.get(tid)]
if missing_tracks:
    raise RuntimeError(f"No V10 detections found for target IDs: {missing_tracks}")

# ------------------------------- VIDEO LOCATOR ---------------------------------
def find_video():
    if MANUAL_VIDEO_PATH and Path(MANUAL_VIDEO_PATH).is_file():
        return Path(MANUAL_VIDEO_PATH), None, None
    cached = Path("/content/presenceiq_v11_2_source_video.avi")
    if cached.is_file() and cached.stat().st_size > 0:
        return cached, None, None

    archive = Path(MANUAL_ARCHIVE_PATH) if MANUAL_ARCHIVE_PATH else None
    if archive and not archive.is_file():
        raise FileNotFoundError(f"MANUAL_ARCHIVE_PATH does not exist: {archive}")
    if archive is None:
        for p in (ROOT / "downloads/part1/part1.zip", ROOT / "downloads/part1.zip"):
            if p.is_file():
                archive = p
                break
    if archive is None:
        candidates = list((ROOT / "downloads").rglob("part1.zip")) if (ROOT / "downloads").exists() else []
        if candidates:
            archive = candidates[0]
    if archive is None:
        raise FileNotFoundError("Source video cache and part1.zip were not found in Drive.")

    output = Path("/content/presenceiq_v11_2_source_video.avi")
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if MANUAL_VIDEO_MEMBER:
            member = MANUAL_VIDEO_MEMBER
            if member not in names:
                raise FileNotFoundError("MANUAL_VIDEO_MEMBER not found inside ZIP: " + member)
        else:
            matches = [n for n in names if n.replace("\\", "/").endswith("/Data/Videos/001.avi")]
            if len(matches) != 1:
                matches = [n for n in names if Path(n).name.lower() == "001.avi"]
            if len(matches) != 1:
                raise RuntimeError("Could not uniquely locate 001.avi inside Part 1 ZIP. Set MANUAL_VIDEO_MEMBER.")
            member = matches[0]
        info = zf.getinfo(member)
        free_bytes = shutil.disk_usage("/content").free
        if info.file_size > free_bytes * 0.90:
            raise OSError(
                f"001.avi needs {info.file_size / 1e9:.2f} GB; insufficient free /content disk space."
            )
        log("Extracting only:", member, "|", round(info.file_size / 1e9, 3), "GB")
        with zf.open(member) as src, output.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
    return output, archive, member


# ------------------------------- CANDIDATE PAIRS -------------------------------
candidate_rows = read_csv_rows(CAND_CSV)
# Use the exact pair IDs confirmed in the V11.1 candidate file where possible.
# Add 29 -> 21 as a separate manual hypothesis based on source frames 120 and 129.
pair_specs = [
    {
        "candidate_id": "candidate_1_21_to_46",
        "earlier_track_id": "21", "later_track_id": "46",
        "selection": "temporal_endpoints",
        "hypothesis": "V11.1 fragmentation candidate; verify temporal continuity.",
    },
    {
        "candidate_id": "candidate_2_29_to_31",
        "earlier_track_id": "29", "later_track_id": "31",
        "selection": "temporal_endpoints",
        "hypothesis": "V11.1 candidate; visual context suggests these may be different people.",
    },
    {
        "candidate_id": "candidate_3_29_to_21_context_switch",
        "earlier_track_id": "29", "later_track_id": "21",
        "selection": "fixed_source_frames",
        "earlier_source_frame": 120, "later_source_frame": 129,
        "hypothesis": "New manual hypothesis: same apparent rear-aisle person may switch from ID 29 to ID 21.",
    },
]


def choose_nearest(rows, source_frame, tolerance=3):
    if not rows:
        return None
    exact = [r for r in rows if r["source_frame"] == source_frame]
    if exact:
        return min(exact, key=lambda r: abs(r["source_frame"] - source_frame))
    near = [r for r in rows if abs(r["source_frame"] - source_frame) <= tolerance]
    if not near:
        return None
    return min(near, key=lambda r: (abs(r["source_frame"] - source_frame), r["processed_frame"]))


selected = {}
selected_reasons = defaultdict(set)
pair_endpoints = defaultdict(list)


def add_selected(rec, reason, pair_id=None):
    key = (rec["track_id"], rec["processed_frame"], rec["source_frame"])
    selected[key] = rec
    selected_reasons[key].add(reason)
    if pair_id:
        pair_endpoints[pair_id].append(rec)


# Track overview samples: evenly spaced, capped to keep memory and output manageable.
for tid in sorted(TARGET_IDS, key=sort_id):
    rows = tracks[tid]
    n = min(MAX_SAMPLES_PER_TRACK, len(rows))
    indices = sorted(set(round(i * (len(rows) - 1) / max(1, n - 1)) for i in range(n)))
    for idx in indices:
        add_selected(rows[idx], f"track_sample_{tid}")

pair_summary = []
for spec in pair_specs:
    pid = spec["candidate_id"]
    a, b = spec["earlier_track_id"], spec["later_track_id"]
    if spec["selection"] == "fixed_source_frames":
        first = choose_nearest(tracks[a], spec["earlier_source_frame"], tolerance=2)
        second = choose_nearest(tracks[b], spec["later_source_frame"], tolerance=2)
        if first is None or second is None:
            log("WARNING: Could not find both fixed-frame detections for", pid,
                "| earlier:", first is not None, "| later:", second is not None)
            continue
        add_selected(first, "candidate_endpoint_earlier", pid)
        add_selected(second, "candidate_endpoint_later", pid)
    else:
        first_rows, second_rows = tracks[a], tracks[b]
        for rec in first_rows[-2:]:
            add_selected(rec, "candidate_endpoint_earlier", pid)
        for rec in second_rows[:2]:
            add_selected(rec, "candidate_endpoint_later", pid)
        first, second = first_rows[-1], second_rows[0]

    # Pair evidence is descriptive only; it never authorizes automatic identity merging.
    pair_summary.append({
        "candidate_id": pid,
        "earlier_track_id": a,
        "later_track_id": b,
        "earlier_processed_frame": first["processed_frame"],
        "later_processed_frame": second["processed_frame"],
        "earlier_source_frame": first["source_frame"],
        "later_source_frame": second["source_frame"],
        "earlier_timestamp_sec": first["timestamp_sec"],
        "later_timestamp_sec": second["timestamp_sec"],
        "source_frame_gap": second["source_frame"] - first["source_frame"],
        "time_gap_sec": (
            round(second["timestamp_sec"] - first["timestamp_sec"], 4)
            if first["timestamp_sec"] is not None and second["timestamp_sec"] is not None
            else None
        ),
        "hypothesis": spec["hypothesis"],
        "visual_continuity": "",
        "same_person_judgment": "",
        "manual_confidence_0_100": "",
        "reviewer_notes": "",
        "warning": "Do not merge IDs based only on proximity, bounding boxes or appearance.",
    })

# ------------------------------- OPEN VIDEO ------------------------------------
video_path, archive_path, video_member = find_video()
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError(f"OpenCV could not open source video: {video_path}")
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = as_float(cap.get(cv2.CAP_PROP_FPS), 0.0)
TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if W <= 0 or H <= 0:
    cap.release()
    raise RuntimeError("Invalid video dimensions.")


def to_pixel_box(box):
    x1, y1, x2, y2 = box
    # V10 stores YOLO-normalized coordinates when all coordinates are in [roughly 0,1].
    if max(abs(v) for v in box) <= 1.5:
        x1, x2 = x1 * W, x2 * W
        y1, y2 = y1 * H, y2 * H
    x1 = max(0, min(W - 1, int(round(x1))))
    x2 = max(0, min(W - 1, int(round(x2))))
    y1 = max(0, min(H - 1, int(round(y1))))
    y2 = max(0, min(H - 1, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def draw_label(image, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.62, 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    y = max(th + 8, y)
    cv2.rectangle(image, (x, y - th - 7), (x + tw + 8, y + base), color, -1)
    cv2.putText(image, text, (x + 4, y - 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def expanded_clean_crop(original_frame, box):
    """Return unmodified pixels from the original frame; draw no boxes or labels."""
    b = to_pixel_box(box)
    if b is None:
        return None
    x1, y1, x2, y2 = b
    bw, bh = x2 - x1, y2 - y1
    pad_x = max((MIN_CROP_W - bw) / 2, bw * CONTEXT_PADDING)
    pad_y = max((MIN_CROP_H - bh) / 2, bh * CONTEXT_PADDING)
    pad_x = min(pad_x, max(0, (MAX_CROP_W - bw) / 2))
    pad_y = min(pad_y, max(0, (MAX_CROP_H - bh) / 2))
    ax, ay = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    bx, by = min(W, int(x2 + pad_x)), min(H, int(y2 + pad_y))
    return original_frame[ay:by, ax:bx].copy()


# Group selected detections by original source frame.
selected_by_source = defaultdict(list)
for rec in selected.values():
    selected_by_source[rec["source_frame"]].append(rec)

# Map source frame -> V10 processed frames. This ensures annotations are drawn from
# the same processed-frame detections that generated the selected track sample.
source_to_processed = defaultdict(set)
for pf, detections in all_by_pf.items():
    for rec in detections:
        source_to_processed[rec["source_frame"]].add(pf)

full_index, crop_index, failed_frames = [], [], []
log("Video:", video_path, "|", W, "x", H, "| FPS:", FPS, "| frames:", TOTAL_FRAMES)
log("Selected target detections:", len(selected), "| unique source frames:", len(selected_by_source))
log("Candidate pairs:", len(pair_summary))
log("=" * 78)

for source_frame in sorted(selected_by_source):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(source_frame))
    ok, decoded = cap.read()
    if not ok or decoded is None:
        failed_frames.append(source_frame)
        continue

    # CRITICAL FIX: preserve raw frame before drawing any tracking overlay.
    original_frame = decoded.copy()
    annotated_frame = decoded.copy()

    processed_frames = sorted(source_to_processed.get(source_frame, set()))
    seen = set()
    for pf in processed_frames:
        for det in all_by_pf.get(pf, []):
            unique_key = (det["track_id"], pf)
            if unique_key in seen:
                continue
            seen.add(unique_key)
            box = to_pixel_box(det["box"])
            if box is None:
                continue
            tid = det["track_id"]
            color = COLORS.get(tid, (155, 165, 175))
            thickness = 3 if tid in TARGET_IDS else 1
            cv2.rectangle(annotated_frame, (box[0], box[1]), (box[2], box[3]), color, thickness)
            draw_label(annotated_frame, f"ID {tid} {det['confidence']:.2f}", box[0], max(24, box[1]), color)

    ts_values = [r["timestamp_sec"] for r in selected_by_source[source_frame] if r["timestamp_sec"] is not None]
    timestamp = min(ts_values) if ts_values else (source_frame / FPS if FPS else 0.0)
    target_ids = sorted({r["track_id"] for r in selected_by_source[source_frame]}, key=sort_id)
    target_text = ",".join(target_ids)
    cv2.rectangle(annotated_frame, (0, 0), (W, 42), (25, 25, 25), -1)
    cv2.putText(
        annotated_frame,
        f"V11.2.5 | frame {source_frame} | {timestamp:.2f}s | target IDs {target_text}",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA
    )

    full_path = FULL_DIR / f"frame_{source_frame:09d}.jpg"
    if FORCE_REBUILD or not full_path.exists():
        cv2.imwrite(str(full_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    full_index.append({
        "source_frame": source_frame,
        "timestamp_sec": round(timestamp, 4),
        "target_track_ids": target_text,
        "reason_codes": "|".join(sorted({
            reason for rec in selected_by_source[source_frame]
            for reason in selected_reasons[(rec["track_id"], rec["processed_frame"], rec["source_frame"])]
        })),
        "image_path": str(full_path),
        "image_type": "annotated_full_frame",
    })

    # CLEAN CROPS ARE MADE FROM original_frame, not annotated_frame.
    for rec in selected_by_source[source_frame]:
        tid = rec["track_id"]
        crop_path = CLEAN_DIR / f"track_{tid}" / f"ID{tid}_pf{rec['processed_frame']:06d}_sf{source_frame:09d}.jpg"
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        if FORCE_REBUILD or not crop_path.exists():
            crop = expanded_clean_crop(original_frame, rec["box"])
            if crop is None or crop.size == 0:
                continue
            cv2.imwrite(str(crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        crop_index.append({
            "track_id": tid,
            "processed_frame": rec["processed_frame"],
            "source_frame": source_frame,
            "timestamp_sec": rec["timestamp_sec"],
            "class_id": rec["class_id"],
            "class_name": rec["class_name"],
            "confidence": round(rec["confidence"], 5),
            "candidate_pairs": "|".join(sorted({
                spec["candidate_id"] for spec in pair_specs
                if any(
                    e["track_id"] == tid and e["processed_frame"] == rec["processed_frame"]
                    and e["source_frame"] == source_frame
                    for e in pair_endpoints.get(spec["candidate_id"], [])
                )
            })),
            "image_path": str(crop_path),
            "crop_source": "original_unannotated_video_frame_no_overlay",
            "manual_visual_class": "",
            "person_visible": "",
            "occlusion_level": "",
            "same_person_judgment": "",
            "reviewer_notes": "",
        })

cap.release()

# ------------------------------- CONTACT SHEETS --------------------------------
def create_contact_sheet(items, output_path, columns=4, thumb_width=420):
    valid = []
    for item in items:
        image_path = Path(item["image_path"])
        if not image_path.is_file():
            continue
        try:
            im = Image.open(image_path).convert("RGB")
            thumb_h = max(1, int(im.height * thumb_width / im.width))
            im = im.resize((thumb_width, thumb_h), Image.Resampling.LANCZOS)
            valid.append((im, item))
        except Exception:
            continue
    if not valid:
        return False
    label_h = 52
    cell_h = max(im.height for im, _ in valid) + label_h
    rows = math.ceil(len(valid) / columns)
    sheet = Image.new("RGB", (columns * thumb_width, rows * cell_h), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for i, (im, item) in enumerate(valid):
        x = (i % columns) * thumb_width
        y = (i // columns) * cell_h
        sheet.paste(im, (x, y + label_h))
        title = f"ID {item.get('track_id', item.get('target_track_ids', ''))} | frame {item.get('source_frame', '')}"
        detail = f"t={item.get('timestamp_sec', '')} | conf={item.get('confidence', '')}"
        draw.text((x + 4, y + 3), title[:68], fill="black")
        draw.text((x + 4, y + 24), detail[:68], fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=88)
    return True


full_sheet = OUT / "v11_2_5_annotated_full_frame_contact_sheet.jpg"
clean_sheet = OUT / "v11_2_5_clean_context_crop_contact_sheet.jpg"
full_sheet_ok = create_contact_sheet(full_index, full_sheet, columns=4, thumb_width=480)
clean_sheet_ok = create_contact_sheet(crop_index, clean_sheet, columns=4, thumb_width=360)

track_sheet_results = {}
for tid in sorted(TARGET_IDS, key=sort_id):
    rows = [r for r in crop_index if r["track_id"] == tid]
    path = OUT / f"v11_2_5_track_{tid}_clean_contact_sheet.jpg"
    track_sheet_results[tid] = create_contact_sheet(rows, path, columns=3, thumb_width=360)

pair_sheet_results = {}
for pair in pair_summary:
    pid = pair["candidate_id"]
    endpoint_sources = {
        pair["earlier_source_frame"],
        pair["later_source_frame"],
    }
    # Include all selected frames between the two endpoints where possible.
    lo, hi = min(endpoint_sources), max(endpoint_sources)
    pair_full_rows = [r for r in full_index if lo <= r["source_frame"] <= hi]
    pair_crop_rows = [
        r for r in crop_index
        if r["track_id"] in {pair["earlier_track_id"], pair["later_track_id"]}
        and lo <= r["source_frame"] <= hi
    ]
    combined = []
    for r in pair_full_rows:
        combined.append({
            "track_id": "FULL FRAME",
            "source_frame": r["source_frame"],
            "timestamp_sec": r["timestamp_sec"],
            "confidence": "context",
            "image_path": r["image_path"],
        })
    for r in pair_crop_rows:
        combined.append(r)
    path = OUT / f"v11_2_5_{pid}_review_sheet.jpg"
    pair_sheet_results[pid] = create_contact_sheet(combined, path, columns=3, thumb_width=420)

# ------------------------------- REVIEW CSVs -----------------------------------
manual_crop_rows = []
for r in crop_index:
    manual_crop_rows.append({
        "track_id": r["track_id"],
        "processed_frame": r["processed_frame"],
        "source_frame": r["source_frame"],
        "timestamp_sec": r["timestamp_sec"],
        "class_id": r["class_id"],
        "class_name": r["class_name"],
        "confidence": r["confidence"],
        "candidate_pairs": r["candidate_pairs"],
        "image_path": r["image_path"],
        "crop_source": r["crop_source"],
        "manual_visual_class": "",
        "person_visible": "",
        "occlusion_level": "",
        "same_person_judgment": "",
        "reviewer_notes": "",
    })

write_csv(OUT / "v11_2_5_clean_crop_review.csv", manual_crop_rows)
write_csv(OUT / "v11_2_5_pair_review.csv", pair_summary)
write_csv(OUT / "v11_2_5_full_frame_index.csv", full_index)
write_csv(OUT / "v11_2_5_clean_crop_index.csv", crop_index)

track_summary = []
for tid in sorted(TARGET_IDS, key=sort_id):
    rows = tracks[tid]
    confidence = [r["confidence"] for r in rows]
    class_counts = Counter((r["class_id"], r["class_name"]) for r in rows)
    track_summary.append({
        "track_id": tid,
        "detections_in_v10_csv": len(rows),
        "clean_crops_created": sum(1 for r in crop_index if r["track_id"] == tid),
        "class_distribution": {f"{cid}:{name}": count for (cid, name), count in class_counts.items()},
        "mean_confidence": round(sum(confidence) / len(confidence), 5) if confidence else None,
    })

summary = {
    "version": "V11.2.5",
    "status": "completed" if full_index and crop_index else "incomplete",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "source_video": str(video_path),
    "source_video_member": video_member,
    "video_properties": {"width": W, "height": H, "fps": FPS, "total_frames": TOTAL_FRAMES},
    "input_detection_csv": str(DET_CSV),
    "input_frame_summary_csv": str(FRAME_CSV) if FRAME_CSV and Path(FRAME_CSV).is_file() else None,
    "target_track_ids": sorted(TARGET_IDS, key=sort_id),
    "track_summary": track_summary,
    "candidate_pairs": pair_summary,
    "selected_detections": len(selected),
    "unique_source_frames": len(selected_by_source),
    "annotated_full_frames_created_or_reused": len(full_index),
    "clean_context_crops_created_or_reused": len(crop_index),
    "failed_source_frames": failed_frames,
    "contact_sheets": {
        "annotated_full_frames": full_sheet_ok,
        "clean_context_crops": clean_sheet_ok,
        "per_track": track_sheet_results,
        "candidate_pairs": pair_sheet_results,
    },
    "crop_integrity": {
        "crop_source": "original unannotated decoded frame",
        "tracking_overlay_applied_to_crop": False,
        "crop_has_any_annotation_overlay": False,
        "annotated_full_frames_saved_separately": True,
    },
    "identity_verification": False,
    "automatic_id_merging": False,
    "face_recognition": False,
    "attendance_decision": False,
    "limitations": [
        "The 29-to-21 pair is a manually added visual hypothesis based on source frames 120 and 129; it is not confirmed identity.",
        "The selected V10 detections are sparse samples and do not establish continuity over the full video.",
        "Clean crops remove tracking overlays but do not prove identity.",
        "No automatic track IDs are merged or modified.",
    ],
}
write_json(OUT / "v11_2_5_corrected_verification_summary.json", summary)

# ------------------------------- PACKAGE ---------------------------------------
zip_path = OUT / "PresenceIQ_V11_2_5_Corrected_Track_Verification.zip"
if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in OUT.rglob("*"):
        if path.is_file() and path != zip_path:
            zf.write(path, path.relative_to(OUT))

log("\n" + "=" * 78)
log("PRESENCEIQ V11.2.5 | COMPLETE")
log("Track IDs:", sorted(TARGET_IDS, key=sort_id))
log("Candidate pairs:", len(pair_summary))
for pair in pair_summary:
    log(" -", pair["candidate_id"], pair["earlier_track_id"], "->", pair["later_track_id"],
        "| source frames", pair["earlier_source_frame"], "->", pair["later_source_frame"])
log("Annotated full frames:", len(full_index))
log("Clean context crops:", len(crop_index))
log("Failed frames:", len(failed_frames))
log("Crop source: ORIGINAL UNANNOTATED FRAMES")
log("Full-frame sheet:", full_sheet if full_sheet_ok else "not created")
log("Clean-crop sheet:", clean_sheet if clean_sheet_ok else "not created")
log("Pair review CSV:", OUT / "v11_2_5_pair_review.csv")
log("Summary JSON:", OUT / "v11_2_5_corrected_verification_summary.json")
log("Results ZIP:", zip_path)
log("No identity verification, automatic ID merging, face recognition or attendance decision.")
log("=" * 78)

for pair in pair_summary:
    path = OUT / f"v11_2_5_{pair['candidate_id']}_review_sheet.jpg"
    if path.is_file():
        print("\nVISUAL REVIEW:", pair["candidate_id"])
        display(DisplayImage(filename=str(path)))

files.download(str(zip_path))
