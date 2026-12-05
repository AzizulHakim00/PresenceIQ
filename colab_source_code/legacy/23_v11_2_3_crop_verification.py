
# =============================================================================
# PRESENCEIQ V11.2.3 | INDIVIDUAL TRACK CROP VERIFICATION
# ONE CELL | LOW RAM | CPU ONLY | RESUMABLE
# =============================================================================

from google.colab import drive, files
drive.mount("/content/drive", force_remount=False)

from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image, ImageDraw
import csv, json, cv2, math, zipfile, shutil, os

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")

V10 = ROOT / "training_runs/v10_yolo11n_bytetrack_demo/sample_video_00"
V11 = ROOT / "training_runs/v11_1_tracking_reliability_audit/sample_video_00"

DET = V10 / "v10_track_detections.csv"
CAND = V11 / "v11_1_possible_id_fragmentation_candidates.csv"

OUT = ROOT / "training_runs/v11_2_3_candidate_crop_verification"
CROP_DIR = OUT / "individual_crops"

OUT.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

TARGET_IDS = {"21", "46", "29", "31"}
MAX_CROPS_PER_TRACK = 30
PADDING_RATIO = 0.20

def num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default

def integer(x, default=-1):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default

def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

assert DET.exists(), f"Missing V10 detection CSV: {DET}"
assert CAND.exists(), f"Missing candidate CSV: {CAND}"

# ---------------------- LOAD FRAME MAPPING ----------------------

frame_map = {}

frame_file = V10 / "v10_frame_summary.csv"

if frame_file.exists():
    with open(frame_file, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            pf = integer(r.get("processed_frame"))
            sf = integer(r.get("source_frame"))
            if pf >= 0 and sf >= 0:
                frame_map[pf] = sf

# ---------------------- LOAD TRACK RECORDS ----------------------

tracks = defaultdict(list)

with open(DET, encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):

        tid = str(r.get("track_id", "")).strip()

        if tid not in TARGET_IDS:
            continue

        pf = integer(r.get("processed_frame"))

        sf = integer(r.get("source_frame"))
        if sf < 0:
            sf = frame_map.get(pf, -1)

        box = [
            num(r.get("x1")),
            num(r.get("y1")),
            num(r.get("x2")),
            num(r.get("y2"))
        ]

        if sf < 0 or any(v is None for v in box):
            continue

        tracks[tid].append({
            "track_id": tid,
            "processed_frame": pf,
            "source_frame": sf,
            "timestamp_sec": num(r.get("timestamp_sec")),
            "class_id": str(r.get("class_id", "")),
            "class_name": str(r.get("class_name", "")).strip().lower(),
            "confidence": num(r.get("confidence"), 0.0),
            "box": box
        })

for tid in TARGET_IDS:
    tracks[tid].sort(key=lambda x: x["source_frame"])

# ---------------------- CORRECT CLASS COMPARISON ----------------------

def semantic_classes(tid):
    return {
        (r["class_id"], r["class_name"])
        for r in tracks.get(tid, [])
    }

pair_results = []

with open(CAND, encoding="utf-8-sig", newline="") as f:
    candidates = list(csv.DictReader(f))

for c in candidates:

    a = str(c["earlier_track_id"])
    b = str(c["later_track_id"])

    ca = semantic_classes(a)
    cb = semantic_classes(b)

    pair_results.append({
        "earlier_track": a,
        "later_track": b,
        "earlier_semantic_classes": str(sorted(ca)),
        "later_semantic_classes": str(sorted(cb)),
        "same_semantic_class": ca == cb,
        "earlier_detection_count": len(tracks.get(a, [])),
        "later_detection_count": len(tracks.get(b, [])),
        "identity_relationship": "NOT_ESTABLISHED"
    })

# ---------------------- FIND VIDEO ----------------------

video = Path("/content/presenceiq_v11_2_source_video.avi")

if not video.exists():

    preferred = [
        ROOT / "downloads/part1/part1.zip",
        ROOT / "downloads/part1.zip"
    ]

    archive = next((p for p in preferred if p.exists()), None)

    if archive is None:
        matches = list((ROOT / "downloads").rglob("part1.zip"))
        archive = matches[0] if matches else None

    if archive is None:
        raise FileNotFoundError("Part 1 ZIP or extracted source video not found.")

    member_name = (
        "AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/"
        "Data/Videos/001.avi"
    )

    with zipfile.ZipFile(archive) as z:
        if member_name not in z.namelist():
            matches = [
                n for n in z.namelist()
                if n.endswith("/001.avi")
            ]
            if len(matches) != 1:
                raise FileNotFoundError(
                    "Could not uniquely identify 001.avi in archive."
                )
            member_name = matches[0]

        print("Extracting source video...")
        with z.open(member_name) as src, open(video, "wb") as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)

# ---------------------- SELECT FRAME SAMPLES ----------------------

selected = {}

for tid, rows in tracks.items():

    if not rows:
        continue

    n = min(MAX_CROPS_PER_TRACK, len(rows))

    indices = sorted(set(
        round(i * (len(rows) - 1) / max(1, n - 1))
        for i in range(n)
    ))

    selected[tid] = [rows[i] for i in indices]

# ---------------------- EXTRACT INDIVIDUAL CROPS ----------------------

cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    raise RuntimeError("Could not open source video.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

crop_index = []
failed = 0

for tid, rows in selected.items():

    track_dir = CROP_DIR / f"track_{tid}"
    track_dir.mkdir(parents=True, exist_ok=True)

    for i, r in enumerate(rows):

        sf = r["source_frame"]

        cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
        ok, frame = cap.read()

        if not ok:
            failed += 1
            continue

        x1, y1, x2, y2 = r["box"]

        # Handle normalized coordinates if present.
        if max(abs(v) for v in [x1, y1, x2, y2]) <= 1.5:
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height

        bw = x2 - x1
        bh = y2 - y1

        if bw <= 1 or bh <= 1:
            failed += 1
            continue

        px = bw * PADDING_RATIO
        py = bh * PADDING_RATIO

        x1 = max(0, int(x1 - px))
        y1 = max(0, int(y1 - py))
        x2 = min(width, int(x2 + px))
        y2 = min(height, int(y2 + py))

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            failed += 1
            continue

        filename = (
            f"ID{tid}_frame{sf:07d}_"
            f"conf{r['confidence']:.3f}.jpg"
        )

        output = track_dir / filename

        cv2.imwrite(
            str(output),
            crop,
            [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        )

        crop_index.append({
            "track_id": tid,
            "processed_frame": r["processed_frame"],
            "source_frame": sf,
            "timestamp_sec": r["timestamp_sec"],
            "class_id": r["class_id"],
            "class_name": r["class_name"],
            "confidence": round(r["confidence"], 5),
            "crop_path": str(output),
            "manual_visual_class": "",
            "manual_notes": ""
        })

cap.release()

# ---------------------- CREATE CONTACT SHEETS ----------------------

def create_sheet(tid, items):

    images = []

    for r in items:
        p = Path(r["crop_path"])
        if not p.exists():
            continue

        im = Image.open(p).convert("RGB")
        im.thumbnail((240, 240))

        images.append((im, r))

    if not images:
        return None

    columns = 4
    cell_w = 260
    cell_h = 290
    rows = math.ceil(len(images) / columns)

    sheet = Image.new(
        "RGB",
        (columns * cell_w, rows * cell_h),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (im, r) in enumerate(images):

        x = (i % columns) * cell_w
        y = (i // columns) * cell_h

        px = x + (cell_w - im.width) // 2
        sheet.paste(im, (px, y + 35))

        label = (
            f"ID {tid} | Frame {r['source_frame']}\n"
            f"Confidence: {r['confidence']:.3f}"
        )

        draw.text((x + 5, y + 5), label, fill="black")

    path = OUT / f"track_{tid}_crop_contact_sheet.jpg"
    sheet.save(path, quality=92)

    return path

sheets = []

for tid, rows in selected.items():

    actual = [
        r for r in crop_index
        if r["track_id"] == tid
    ]

    path = create_sheet(tid, actual)

    if path:
        sheets.append(path)

# ---------------------- TRACK SUMMARY ----------------------

track_summary = []

for tid in sorted(TARGET_IDS, key=int):

    rows = tracks.get(tid, [])
    conf = [r["confidence"] for r in rows]

    classes = Counter(
        (r["class_id"], r["class_name"])
        for r in rows
    )

    track_summary.append({
        "track_id": tid,
        "detections": len(rows),
        "crops_generated": sum(
            1 for r in crop_index if r["track_id"] == tid
        ),
        "class_distribution": json.dumps({
            f"{a}:{b}": n for (a, b), n in classes.items()
        }),
        "mean_confidence": round(sum(conf) / len(conf), 5)
            if conf else "",
        "min_confidence": round(min(conf), 5)
            if conf else "",
        "max_confidence": round(max(conf), 5)
            if conf else "",
        "manual_review": "PENDING"
    })

# ---------------------- SAVE REPORTS ----------------------

write_csv(OUT / "v11_2_3_track_summary.csv", track_summary)
write_csv(OUT / "v11_2_3_all_detection_crops.csv", crop_index)
write_csv(OUT / "v11_2_3_pair_class_comparison.csv", pair_results)

review_rows = []

for r in crop_index:
    review_rows.append({
        "track_id": r["track_id"],
        "source_frame": r["source_frame"],
        "confidence": r["confidence"],
        "crop_path": r["crop_path"],
        "manual_visual_class": "",
        "same_person_as_candidate_pair": "",
        "review_notes": ""
    })

write_csv(OUT / "v11_2_3_manual_review.csv", review_rows)

summary = {
    "version": "V11.2.3",
    "track_ids": sorted(TARGET_IDS),
    "track_summary": track_summary,
    "pair_comparison": pair_results,
    "crops_generated": len(crop_index),
    "failed_crops": failed,
    "identity_verified": False,
    "ids_merged": False,
    "attendance_decision": False,
    "contact_sheets": [str(p) for p in sheets]
}

(OUT / "v11_2_3_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

# ---------------------- PACKAGE RESULTS ----------------------

zip_path = OUT / "PresenceIQ_V11_2_3_Crop_Review.zip"

with zipfile.ZipFile(
    zip_path, "w", zipfile.ZIP_DEFLATED
) as z:

    for p in OUT.rglob("*"):
        if p.is_file() and p != zip_path:
            z.write(p, p.relative_to(OUT))

print("\n" + "=" * 65)
print("PRESENCEIQ V11.2.3 COMPLETE")
print("=" * 65)

for r in track_summary:
    print(
        f"ID {r['track_id']} | "
        f"Detections {r['detections']} | "
        f"Crops {r['crops_generated']} | "
        f"Mean confidence {r['mean_confidence']}"
    )

print("\nCorrected pair comparison:")
for r in pair_results:
    print(r)

print("\nCrops generated:", len(crop_index))
print("Failed crops:", failed)
print("Output:", OUT)
print("ZIP:", zip_path)
print("No identity verification or ID merging performed.")

files.download(str(zip_path))
