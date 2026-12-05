# =============================================================================
# PRESENCEIQ V11.2 | VISUAL TRACKING VERIFICATION | LOW-RAM / NO TRAINING
# ONE CELL | V10 VIDEO + V10 DETECTIONS + V11.1 AUDIT
#
# Creates:
#   - Annotated snapshots for the 8 (or current) tracks in the V11.1 review queue
#   - Before/after snapshots for possible ID-fragmentation candidates
#   - Contact sheets for quick human inspection
#   - Manual review CSV templates
#   - JSON summary + downloadable ZIP in Google Drive
#
# No YOLO inference, no PyTorch, no GPU, no model training.
# Only selected frames are decoded; the full video is not loaded into RAM.
#
# IMPORTANT:
#   - Visual similarity/proximity does not prove identity.
#   - Do not merge IDs automatically.
#   - A person may leave/re-enter the camera view; temporary IDs are video-local.
#   - No attendance or present/absent decision is made.
# =============================================================================

# ------------------------------- USER SETTINGS --------------------------------
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
V10_PARENT = ROOT / "training_runs/v10_yolo11n_bytetrack_demo"
V11_1_PARENT = ROOT / "training_runs/v11_1_tracking_reliability_audit"
DOWNLOADS_DIR = ROOT / "downloads"

# Select the latest completed V10/V11.1 sample automatically.
AUTO_FIND_LATEST = True

# Frame selection per review track: first, middle, last, and largest-gap edges.
MAX_FRAMES_PER_REVIEW_TRACK = 5

# Add nearby context frames around fragmentation endpoints.
ADD_CONTEXT_FRAME_AROUND_CANDIDATES = True

# Contact sheet layout.
CONTACT_SHEET_COLUMNS = 4
THUMBNAIL_WIDTH = 420

# Reuse extracted source video and already rendered frames on reruns.
KEEP_EXTRACTED_SOURCE_VIDEO = True
FORCE_REBUILD_FRAMES = False

# If automatic archive search fails, set the exact ZIP path here.
# Example: "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/downloads/part1/part1.zip"
MANUAL_ARCHIVE_PATH = ""

# If the source video member is not recorded in V10 JSON, set its exact ZIP member path here.
MANUAL_VIDEO_MEMBER = ""

# ------------------------------- DRIVE / IMPORTS -------------------------------
from google.colab import drive, files
drive.mount("/content/drive", force_remount=False)

import csv, json, math, os, shutil, zipfile, time
from collections import defaultdict
from datetime import datetime, timezone

try:
    import cv2
except ImportError:
    raise ImportError("OpenCV is required. In Colab run: !pip -q install opencv-python-headless")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    raise ImportError("Pillow is required. In Colab run: !pip -q install pillow")

def log(*args):
    print(*args, flush=True)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def read_csv_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)

def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def safe_int(value, default=-1):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default

def safe_float(value, default=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default

def id_key(value):
    s = str(value)
    return (0, int(s)) if s.isdigit() else (1, s)

def locate_latest_folder(parent, required_files):
    if not parent.is_dir():
        return None
    matches = []
    for folder in parent.glob("sample_video_*"):
        if folder.is_dir() and all((folder / name).is_file() for name in required_files):
            marker = folder / required_files[0]
            matches.append((marker.stat().st_mtime, folder))
    if not matches:
        return None
    matches.sort(reverse=True, key=lambda x: x[0])
    return matches[0][1]

def find_video_member_in_zip(zf, desired_member):
    names = [n for n in zf.namelist() if not n.endswith("/")]
    if desired_member:
        desired_norm = desired_member.replace("\\", "/").lstrip("./")
        exact = [n for n in names if n.replace("\\", "/").lstrip("./") == desired_norm]
        if exact:
            return exact[0]
        suffix = [n for n in names if n.replace("\\", "/").endswith("/" + Path(desired_norm).name)]
        if len(suffix) == 1:
            return suffix[0]
        if len(suffix) > 1:
            # Prefer the closest path suffix match; still report exact chosen member.
            suffix.sort(key=lambda n: len(n))
            return suffix[0]

    video_exts = (".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".m4v")
    candidates = [n for n in names if n.lower().endswith(video_exts)]
    if len(candidates) == 1:
        return candidates[0]
    if desired_member and candidates:
        basename = Path(desired_member).name.lower()
        same = [n for n in candidates if Path(n).name.lower() == basename]
        if len(same) == 1:
            return same[0]
    return None

def find_archive():
    if MANUAL_ARCHIVE_PATH:
        p = Path(MANUAL_ARCHIVE_PATH)
        if p.is_file():
            return p
        raise FileNotFoundError("MANUAL_ARCHIVE_PATH does not exist: " + str(p))

    preferred = [
        DOWNLOADS_DIR / "part1" / "part1.zip",
        DOWNLOADS_DIR / "part1.zip",
        ROOT / "downloads" / "part1" / "part1.zip",
    ]
    for p in preferred:
        if p.is_file():
            return p

    if DOWNLOADS_DIR.is_dir():
        candidates = list(DOWNLOADS_DIR.rglob("part1.zip"))
        if not candidates:
            candidates = list(DOWNLOADS_DIR.rglob("*.zip"))
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
            return candidates[0]
    return None

def locate_source_video(v10_dir, v10_summary):
    # First, accept an explicitly recorded source path if it still exists.
    path_keys = ("source_video_path", "video_path", "local_video_path", "extracted_video_path")
    for key in path_keys:
        value = v10_summary.get(key)
        if value:
            p = Path(str(value))
            if p.is_file():
                return p, None, None

    desired_member = MANUAL_VIDEO_MEMBER or str(v10_summary.get("archive_video_member") or "")
    if desired_member:
        basename = Path(desired_member).name
        # Search likely staging and run folders for the exact basename.
        search_roots = [
            v10_dir,
            Path("/content/presenceiq_v8_person_face"),
            Path("/content/PresenceIQ"),
        ]
        for root in search_roots:
            if root.is_dir():
                matches = list(root.rglob(basename))
                for p in matches:
                    if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".m4v"):
                        return p, None, desired_member

    archive_path = find_archive()
    if archive_path is None:
        return None, None, desired_member

    with zipfile.ZipFile(archive_path, "r") as zf:
        member = find_video_member_in_zip(zf, desired_member)
        if member is None:
            available = [n for n in zf.namelist() if n.lower().endswith(
                (".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".m4v")
            )]
            raise FileNotFoundError(
                "Could not identify the source video member in the archive. "
                f"V10 summary member={desired_member!r}; archive={archive_path}; "
                f"video members found={len(available)}. Set MANUAL_VIDEO_MEMBER to the exact "
                "archive member path printed by inspecting the ZIP."
            )
        return None, archive_path, member

# ------------------------------- LOCATE INPUTS --------------------------------
required_v10 = [
    "v10_tracking_summary.json",
    "v10_track_detections.csv",
    "v10_frame_summary.csv",
]
required_v11 = [
    "v11_1_tracking_reliability_summary.json",
    "v11_1_human_review_queue.csv",
    "v11_1_possible_id_fragmentation_candidates.csv",
]

V10_DIR = locate_latest_folder(V10_PARENT, required_v10)
if V10_DIR is None:
    raise FileNotFoundError("Completed V10 sample folder not found under " + str(V10_PARENT))

V11_1_DIR = V11_1_PARENT / V10_DIR.name
if not all((V11_1_DIR / name).is_file() for name in required_v11):
    V11_1_DIR = locate_latest_folder(
        V11_1_PARENT,
        required_v11
    )
if V11_1_DIR is None:
    raise FileNotFoundError(
        "V11.1 audit files not found. Run V11.1 first. Expected under "
        + str(V11_1_PARENT / V10_DIR.name)
    )

v10_summary = read_json(V10_DIR / "v10_tracking_summary.json")
v11_summary = read_json(V11_1_DIR / "v11_1_tracking_reliability_summary.json")

OUT_DIR = ROOT / "training_runs/v11_2_visual_track_verification" / V10_DIR.name
FRAME_DIR = OUT_DIR / "annotated_frames"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)

summary_out = OUT_DIR / "v11_2_visual_verification_summary.json"
if summary_out.exists() and not FORCE_REBUILD_FRAMES:
    log("An earlier V11.2 summary exists. Existing frames will be reused where possible.")

# ------------------------------- READ AUDIT CSVs ------------------------------
review_rows = list(read_csv_rows(V11_1_DIR / "v11_1_human_review_queue.csv"))
fragment_rows = list(read_csv_rows(V11_1_DIR / "v11_1_possible_id_fragmentation_candidates.csv"))
detection_rows = list(read_csv_rows(V10_DIR / "v10_track_detections.csv"))
frame_rows = list(read_csv_rows(V10_DIR / "v10_frame_summary.csv"))

if not frame_rows:
    raise RuntimeError("V10 frame summary is empty.")
if not detection_rows:
    raise RuntimeError("V10 detection CSV is empty.")

# Normalize V10 frame summary.
frame_by_processed = {}
for r in frame_rows:
    pf = safe_int(r.get("processed_frame"))
    sf = safe_int(r.get("source_frame"))
    ts = safe_float(r.get("timestamp_sec"), -1)
    if pf >= 0 and ts >= 0:
        frame_by_processed[pf] = {
            "processed_frame": pf,
            "source_frame": sf,
            "timestamp_sec": ts,
        }

# Normalize detections and index by track and processed frame.
detections_by_track = defaultdict(list)
detections_by_processed = defaultdict(list)
all_track_ids = set()

def get_box(row):
    # Primary V10 schema used by V11.1.
    keys = [
        ("x1", "y1", "x2", "y2"),
        ("xmin", "ymin", "xmax", "ymax"),
        ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"),
    ]
    for a, b, c, d in keys:
        if all(k in row and row[k] not in ("", None) for k in (a, b, c, d)):
            vals = [safe_float(row[k], float("nan")) for k in (a, b, c, d)]
            if all(math.isfinite(v) for v in vals) and vals[2] > vals[0] and vals[3] > vals[1]:
                return vals
    return None

for r in detection_rows:
    tid = str(r.get("track_id") or "").strip()
    pf = safe_int(r.get("processed_frame"))
    if not tid or pf < 0:
        continue
    sf = safe_int(r.get("source_frame"), -1)
    ts = safe_float(r.get("timestamp_sec"), -1)
    if sf < 0 and pf in frame_by_processed:
        sf = frame_by_processed[pf]["source_frame"]
    if ts < 0 and pf in frame_by_processed:
        ts = frame_by_processed[pf]["timestamp_sec"]

    box = get_box(r)
    item = {
        "track_id": tid,
        "processed_frame": pf,
        "source_frame": sf,
        "timestamp_sec": ts,
        "confidence": safe_float(r.get("confidence"), 0),
        "class_name": str(r.get("class_name") or "person"),
        "box": box,
    }
    detections_by_track[tid].append(item)
    detections_by_processed[pf].append(item)
    all_track_ids.add(tid)

for tid in detections_by_track:
    detections_by_track[tid].sort(key=lambda x: (x["processed_frame"], x["timestamp_sec"]))

review_track_ids = sorted(
    {str(r.get("track_id") or "").strip() for r in review_rows if str(r.get("track_id") or "").strip()},
    key=id_key
)

# Include both IDs from fragmentation candidates even if they are not in review queue.
fragment_track_ids = set()
for r in fragment_rows:
    a = str(r.get("earlier_track_id") or "").strip()
    b = str(r.get("later_track_id") or "").strip()
    if a:
        fragment_track_ids.add(a)
    if b:
        fragment_track_ids.add(b)

# ------------------------------- VIDEO LOCATOR --------------------------------
source_video_path, archive_path, archive_member = locate_source_video(V10_DIR, v10_summary)

if source_video_path is None:
    if archive_path is None or archive_member is None:
        raise FileNotFoundError(
            "Could not find the original V10 source video or the Part 1 archive. "
            "Check that part1.zip exists in " + str(DOWNLOADS_DIR)
        )

    safe_suffix = Path(archive_member).suffix or ".mp4"
    extracted_path = Path("/content") / ("presenceiq_v11_2_source_video" + safe_suffix)
    if not extracted_path.is_file() or extracted_path.stat().st_size == 0:
        with zipfile.ZipFile(archive_path, "r") as zf:
            info = zf.getinfo(archive_member)
            free_bytes = shutil.disk_usage("/content").free
            if info.file_size > free_bytes * 0.90:
                raise OSError(
                    f"Source video is {info.file_size/1e9:.2f} GB but free /content disk "
                    f"is only {free_bytes/1e9:.2f} GB. Free space or set up the original "
                    "video in /content and rerun."
                )
            log("Extracting only the selected source video to temporary Colab disk...")
            log("Archive member:", archive_member)
            log("Video size:", round(info.file_size / 1e9, 3), "GB")
            with zf.open(archive_member, "r") as src, extracted_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    source_video_path = extracted_path

log("=" * 78)
log("PRESENCEIQ V11.2 | VISUAL TRACK VERIFICATION")
log("V10 source:", V10_DIR)
log("V11.1 audit:", V11_1_DIR)
log("Video:", source_video_path)
log("Review tracks:", len(review_track_ids))
log("Fragmentation candidates:", len(fragment_rows))
log("Mode: selected-frame decoding only; no inference/training")
log("=" * 78)

# ------------------------------- VIDEO OPEN -----------------------------------
cap = cv2.VideoCapture(str(source_video_path))
if not cap.isOpened():
    raise RuntimeError(
        "OpenCV could not open the source video: " + str(source_video_path)
    )

video_fps = cap.get(cv2.CAP_PROP_FPS) or safe_float(v10_summary.get("source_video_fps"), 0)
video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

if video_width <= 0 or video_height <= 0:
    cap.release()
    raise RuntimeError("Could not read source video dimensions.")

log("Video properties:", video_width, "x", video_height, "| FPS:", round(video_fps, 3),
    "| Frames:", video_total_frames)

# ------------------------------- FRAME PLAN -----------------------------------
# Each requested source frame maps to one or more reasons / target track IDs.
frame_requests = {}

def add_request(source_frame, processed_frame, timestamp, reason, target_ids):
    if source_frame is None or source_frame < 0:
        return
    key = int(source_frame)
    if key not in frame_requests:
        frame_requests[key] = {
            "source_frame": key,
            "processed_frames": set(),
            "timestamps": [],
            "reasons": set(),
            "target_ids": set(),
        }
    item = frame_requests[key]
    if processed_frame is not None and processed_frame >= 0:
        item["processed_frames"].add(int(processed_frame))
    if timestamp is not None and timestamp >= 0:
        item["timestamps"].append(float(timestamp))
    item["reasons"].add(str(reason))
    for tid in target_ids:
        if tid:
            item["target_ids"].add(str(tid))

def request_processed_frame(pf, reason, target_ids):
    fr = frame_by_processed.get(int(pf))
    if fr is None:
        # Fallback from the configured V10 stride if frame summary is incomplete.
        stride = max(1, safe_int(v10_summary.get("video_stride"), 1))
        sf = int(pf) * stride
        ts = sf / video_fps if video_fps > 0 else -1
    else:
        sf, ts = fr["source_frame"], fr["timestamp_sec"]
    if sf < 0:
        return
    add_request(sf, int(pf), ts, reason, target_ids)

# Per-track sample points: first, middle, last and both sides of largest gap.
for tid in review_track_ids:
    obs = detections_by_track.get(tid, [])
    if not obs:
        continue
    unique = {}
    for o in obs:
        unique.setdefault(o["processed_frame"], o)
    ordered = [unique[k] for k in sorted(unique)]
    selected = set()
    selected.add(0)
    selected.add(len(ordered) // 2)
    selected.add(len(ordered) - 1)

    if len(ordered) >= 2:
        gaps = []
        for i in range(len(ordered) - 1):
            gap = ordered[i + 1]["processed_frame"] - ordered[i]["processed_frame"] - 1
            gaps.append((gap, i))
        if gaps:
            _, gap_i = max(gaps)
            selected.add(gap_i)
            selected.add(gap_i + 1)

    selected = sorted(selected)
    if len(selected) > MAX_FRAMES_PER_REVIEW_TRACK:
        # Preserve first, last, middle, and the largest-gap endpoints where possible.
        selected = selected[:MAX_FRAMES_PER_REVIEW_TRACK]
    for idx in selected:
        o = ordered[idx]
        request_processed_frame(
            o["processed_frame"],
            "review_track_" + tid,
            [tid]
        )

# Fragmentation pair endpoints and optional context frames.
for cand_i, cand in enumerate(fragment_rows, start=1):
    a = str(cand.get("earlier_track_id") or "").strip()
    b = str(cand.get("later_track_id") or "").strip()
    if not a or not b:
        continue
    a_obs = detections_by_track.get(a, [])
    b_obs = detections_by_track.get(b, [])
    if not a_obs or not b_obs:
        continue

    a_last = max(a_obs, key=lambda x: x["processed_frame"])
    b_first = min(b_obs, key=lambda x: x["processed_frame"])

    request_processed_frame(
        a_last["processed_frame"],
        f"fragmentation_candidate_{cand_i}_earlier_track_last",
        [a, b]
    )
    request_processed_frame(
        b_first["processed_frame"],
        f"fragmentation_candidate_{cand_i}_later_track_first",
        [a, b]
    )

    if ADD_CONTEXT_FRAME_AROUND_CANDIDATES:
        stride = max(1, safe_int(v10_summary.get("video_stride"), 1))
        for pf, label in [
            (a_last["processed_frame"] - 1, f"fragmentation_candidate_{cand_i}_before"),
            (b_first["processed_frame"] + 1, f"fragmentation_candidate_{cand_i}_after"),
        ]:
            if pf in frame_by_processed:
                request_processed_frame(pf, label, [a, b])

if not frame_requests:
    cap.release()
    raise RuntimeError(
        "No frames could be selected. Check that V11.1 review track IDs match "
        "the V10 detection CSV and that source_frame values are valid."
    )

# ------------------------------- RENDER FRAMES --------------------------------
def normalize_box(box):
    if box is None:
        return None
    x1, y1, x2, y2 = box
    # If normalized xyxy coordinates were exported, convert to pixels.
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        x1, x2 = x1 * video_width, x2 * video_width
        y1, y2 = y1 * video_height, y2 * video_height
    x1 = max(0, min(video_width - 1, int(round(x1))))
    y1 = max(0, min(video_height - 1, int(round(y1))))
    x2 = max(0, min(video_width - 1, int(round(x2))))
    y2 = max(0, min(video_height - 1, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2

def draw_label(img, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.8, video_width / 1800))
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    y0 = max(th + 6, y)
    cv2.rectangle(img, (x, y0 - th - 6), (x + tw + 8, y0 + baseline), color, -1)
    cv2.putText(img, text, (x + 4, y0 - 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

rendered_rows = []
rendered_paths = []
failed_frames = []

for frame_no, req in sorted(frame_requests.items()):
    filename = f"source_frame_{frame_no:09d}.jpg"
    out_path = FRAME_DIR / filename

    if out_path.is_file() and not FORCE_REBUILD_FRAMES:
        rendered_paths.append(out_path)
        rendered_rows.append({
            "source_frame": frame_no,
            "processed_frames": "|".join(map(str, sorted(req["processed_frames"]))),
            "timestamp_sec": round(min(req["timestamps"]), 4) if req["timestamps"] else "",
            "reason_codes": "|".join(sorted(req["reasons"])),
            "target_track_ids": "|".join(sorted(req["target_ids"], key=id_key)),
            "image_path": str(out_path),
            "render_status": "REUSED_EXISTING",
        })
        continue

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
    ok, frame = cap.read()
    if not ok or frame is None:
        failed_frames.append(frame_no)
        continue

    pf_candidates = sorted(req["processed_frames"])
    # Use the processed frame with the strongest matching evidence for annotation.
    pf = pf_candidates[0] if pf_candidates else None
    frame_dets = detections_by_processed.get(pf, []) if pf is not None else []

    target_ids = set(req["target_ids"])
    for det in frame_dets:
        box = normalize_box(det["box"])
        if box is None:
            continue
        tid = det["track_id"]
        is_target = tid in target_ids
        color = (0, 220, 0) if is_target else (255, 170, 0)
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID {tid} | {det['confidence']:.2f}"
        draw_label(frame, label, x1, max(20, y1), color)

    timestamp = min(req["timestamps"]) if req["timestamps"] else (
        frame_no / video_fps if video_fps > 0 else 0
    )
    title = (
        f"V11.2 | source frame {frame_no} | t={timestamp:.2f}s | "
        + ",".join(sorted(req["target_ids"], key=id_key))
    )
    cv2.rectangle(frame, (0, 0), (video_width, 34), (30, 30, 30), -1)
    cv2.putText(frame, title[:130], (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)

    if not frame_dets:
        cv2.putText(frame, "No V10 detections mapped to this processed frame",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2, cv2.LINE_AA)

    if not cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
        failed_frames.append(frame_no)
        continue

    rendered_paths.append(out_path)
    rendered_rows.append({
        "source_frame": frame_no,
        "processed_frames": "|".join(map(str, sorted(req["processed_frames"]))),
        "timestamp_sec": round(timestamp, 4),
        "reason_codes": "|".join(sorted(req["reasons"])),
        "target_track_ids": "|".join(sorted(req["target_ids"], key=id_key)),
        "image_path": str(out_path),
        "render_status": "RENDERED",
    })

cap.release()

# ------------------------------- CONTACT SHEET --------------------------------
def create_contact_sheet(items, output_path, columns=4, thumb_width=420):
    if not items:
        return False
    thumbs = []
    for item in items:
        p = Path(item["image_path"])
        if not p.is_file():
            continue
        try:
            im = Image.open(p).convert("RGB")
            ratio = thumb_width / im.width
            h = max(1, int(im.height * ratio))
            im = im.resize((thumb_width, h), Image.Resampling.LANCZOS)
            thumbs.append((im, item))
        except Exception:
            continue
    if not thumbs:
        return False

    label_h = 56
    cell_w = thumb_width
    cell_h = max(im.height for im, _ in thumbs) + label_h
    rows_n = math.ceil(len(thumbs) / columns)
    sheet = Image.new("RGB", (columns * cell_w, rows_n * cell_h), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)

    for i, (im, item) in enumerate(thumbs):
        x = (i % columns) * cell_w
        y = (i // columns) * cell_h
        sheet.paste(im, (x, y + label_h))
        caption = (
            f"Frame {item['source_frame']} | {item.get('timestamp_sec','')}s\n"
            f"ID {item.get('target_track_ids','')} | {item.get('reason_codes','')[:48]}"
        )
        draw.multiline_text((x + 5, y + 4), caption, fill=(0, 0, 0), spacing=2)
    sheet.save(output_path, quality=88)
    return True

contact_sheet_path = OUT_DIR / "v11_2_all_review_frames_contact_sheet.jpg"
contact_created = create_contact_sheet(
    rendered_rows, contact_sheet_path,
    columns=CONTACT_SHEET_COLUMNS,
    thumb_width=THUMBNAIL_WIDTH
)

# Separate fragmentation-only contact sheet.
frag_items = [
    r for r in rendered_rows
    if "fragmentation_candidate" in r["reason_codes"]
]
fragment_sheet_path = OUT_DIR / "v11_2_fragmentation_candidates_contact_sheet.jpg"
fragment_sheet_created = create_contact_sheet(
    frag_items, fragment_sheet_path,
    columns=2,
    thumb_width=THUMBNAIL_WIDTH
)

# ------------------------------- REVIEW TEMPLATES -----------------------------
review_template_rows = []
for r in rendered_rows:
    review_template_rows.append({
        "source_frame": r["source_frame"],
        "timestamp_sec": r["timestamp_sec"],
        "processed_frames": r["processed_frames"],
        "target_track_ids": r["target_track_ids"],
        "reason_codes": r["reason_codes"],
        "image_path": r["image_path"],
        "visual_quality": "",
        "track_box_correct": "",
        "possible_occlusion": "",
        "reviewer_decision": "",
        "reviewer_notes": "",
    })

review_template_path = OUT_DIR / "v11_2_visual_frame_review_template.csv"
write_csv(
    review_template_path,
    [
        "source_frame", "timestamp_sec", "processed_frames", "target_track_ids",
        "reason_codes", "image_path", "visual_quality", "track_box_correct",
        "possible_occlusion", "reviewer_decision", "reviewer_notes"
    ],
    review_template_rows
)

fragment_template_rows = []
for i, r in enumerate(fragment_rows, start=1):
    fragment_template_rows.append({
        "candidate_id": i,
        "earlier_track_id": r.get("earlier_track_id", ""),
        "later_track_id": r.get("later_track_id", ""),
        "processed_frame_gap": r.get("processed_frame_gap", ""),
        "time_gap_sec": r.get("time_gap_sec", ""),
        "endpoint_bbox_iou": r.get("endpoint_bbox_iou", ""),
        "normalized_center_distance": r.get("normalized_center_distance", ""),
        "manual_visual_judgment": "",
        "same_person_confidence_0_to_100": "",
        "reviewer_notes": "",
        "warning": "Do not merge IDs based on geometry alone.",
    })

fragment_template_path = OUT_DIR / "v11_2_fragmentation_review_template.csv"
write_csv(
    fragment_template_path,
    [
        "candidate_id", "earlier_track_id", "later_track_id",
        "processed_frame_gap", "time_gap_sec", "endpoint_bbox_iou",
        "normalized_center_distance", "manual_visual_judgment",
        "same_person_confidence_0_to_100", "reviewer_notes", "warning"
    ],
    fragment_template_rows
)

# ------------------------------- SUMMARY / ZIP -------------------------------
summary = {
    "project": "PresenceIQ",
    "version": "V11.2",
    "status": "visual_tracking_verification_frames_generated" if rendered_rows else "no_frames_rendered",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "v10_source_folder": str(V10_DIR),
    "v11_1_audit_folder": str(V11_1_DIR),
    "source_video_path": str(source_video_path),
    "source_video_archive": str(archive_path) if archive_path else None,
    "source_video_archive_member": archive_member,
    "video_properties": {
        "fps": video_fps,
        "total_frames": video_total_frames,
        "width": video_width,
        "height": video_height,
    },
    "review_queue_tracks": review_track_ids,
    "fragmentation_candidate_count": len(fragment_rows),
    "fragmentation_candidate_pairs": [
        {
            "earlier_track_id": r.get("earlier_track_id"),
            "later_track_id": r.get("later_track_id"),
        } for r in fragment_rows
    ],
    "unique_source_frames_requested": len(frame_requests),
    "frames_rendered_or_reused": len(rendered_rows),
    "frames_failed": failed_frames,
    "contact_sheet_created": contact_created,
    "fragmentation_contact_sheet_created": fragment_sheet_created,
    "identity_verification_performed": False,
    "automatic_id_merging_performed": False,
    "attendance_decision_performed": False,
    "limitations": [
        "The selected snapshots provide visual evidence for manual review, not automatic identity verification.",
        "A temporary tracking ID is not a persistent person identity.",
        "Visual proximity and bounding-box overlap do not prove two IDs belong to the same person.",
        "The source V10 clip is a short sample and does not establish full-session attendance.",
        "If the selected source_frame indexing differs from the video's frame indexing, snapshots may need manual alignment review."
    ],
    "outputs": {
        "annotated_frames_folder": str(FRAME_DIR),
        "all_review_contact_sheet": str(contact_sheet_path) if contact_created else None,
        "fragmentation_contact_sheet": str(fragment_sheet_path) if fragment_sheet_created else None,
        "visual_frame_review_template": str(review_template_path),
        "fragmentation_review_template": str(fragment_template_path),
    },
}

write_json_atomic(summary_out, summary)
write_csv(
    OUT_DIR / "v11_2_rendered_frame_index.csv",
    [
        "source_frame", "processed_frames", "timestamp_sec",
        "reason_codes", "target_track_ids", "image_path", "render_status"
    ],
    rendered_rows
)

package_path = OUT_DIR / "PresenceIQ_V11_2_Visual_Verification_Results.zip"
with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
    files_to_add = [
        summary_out,
        review_template_path,
        fragment_template_path,
        OUT_DIR / "v11_2_rendered_frame_index.csv",
    ]
    if contact_created:
        files_to_add.append(contact_sheet_path)
    if fragment_sheet_created:
        files_to_add.append(fragment_sheet_path)
    for p in files_to_add:
        if p.is_file():
            z.write(p, arcname=p.name)
    for p in rendered_paths:
        if p.is_file():
            z.write(p, arcname="annotated_frames/" + p.name)

log("\n" + "=" * 78)
log("PRESENCEIQ V11.2 | VISUAL FRAME GENERATION COMPLETE")
log("Review tracks:", len(review_track_ids))
log("Fragmentation candidates:", len(fragment_rows))
log("Unique frames requested:", len(frame_requests))
log("Frames rendered/reused:", len(rendered_rows))
log("Frames failed:", len(failed_frames))
log("All-review contact sheet:", contact_sheet_path if contact_created else "not created")
log("Fragmentation contact sheet:", fragment_sheet_path if fragment_sheet_created else "not created")
log("Manual frame review CSV:", review_template_path)
log("Fragmentation review CSV:", fragment_template_path)
log("Summary JSON:", summary_out)
log("Results ZIP:", package_path)
log("No IDs merged; no identity or attendance decision made.")
log("=" * 78)

# Offer the results package for immediate download.
files.download(str(package_path))
