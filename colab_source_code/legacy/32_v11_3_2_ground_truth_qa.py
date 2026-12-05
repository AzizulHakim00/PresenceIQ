
# ============================================================================
# PRESENCEIQ V11.3.2 | GROUND-TRUTH VISUAL QA
# Single Colab cell | CPU only | RAM-conscious | Resumable inputs
# ============================================================================

from google.colab import drive, files
from pathlib import Path
import zipfile, xml.etree.ElementTree as ET
import csv, json, shutil, math, cv2
import numpy as np
from collections import defaultdict
from datetime import datetime

drive.mount("/content/drive", force_remount=False)

PROJECT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
BENCH = PROJECT / "reports/v11_3_1_manual_tracking_benchmark"

VIDEO = BENCH / "annotation_videos/W1_annotation_clip.mp4"
MANIFEST = BENCH / "frame_manifest.csv"
PREDICTIONS = BENCH / "v11_3_predictions_for_benchmark.csv"

OUT = PROJECT / "reports/v11_3_2_ground_truth_visual_qa"
ZIP_OUT = PROJECT / "reports/PresenceIQ_V11_3_2_GroundTruth_Visual_QA.zip"

N_FRAMES = 50
CHECKPOINTS = [0, 10, 20, 30, 40, 49]
IOU_LIMIT = 0.50

print("=" * 75)
print("PRESENCEIQ V11.3.2 | GROUND-TRUTH VISUAL QA")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Find and validate the W1 video
# ---------------------------------------------------------------------------

if not VIDEO.is_file():
    matches = list(BENCH.glob("**/W1_annotation_clip.mp4"))
    if not matches:
        raise FileNotFoundError(
            f"W1 video missing: {VIDEO}\n"
            "Run V11.3.1 benchmark preparation again."
        )
    VIDEO = matches[0]

# ---------------------------------------------------------------------------
# 2. Obtain the CVAT ZIP
# ---------------------------------------------------------------------------

zip_path = None
drive_matches = list(BENCH.glob("**/PresenceIQ_W1_GroundTruth.zip"))

if drive_matches:
    zip_path = drive_matches[0]
else:
    print("\nUpload PresenceIQ_W1_GroundTruth.zip")
    uploaded = files.upload()
    zip_names = [n for n in uploaded if n.lower().endswith(".zip")]

    if not zip_names:
        raise ValueError("No CVAT ZIP uploaded.")

    zip_path = Path("/content/PresenceIQ_W1_GroundTruth.zip")
    zip_path.write_bytes(uploaded[zip_names[0]])

if not zipfile.is_zipfile(zip_path):
    raise ValueError("Invalid CVAT ZIP file.")

with zipfile.ZipFile(zip_path) as z:
    if z.testzip():
        raise ValueError("CVAT ZIP integrity check failed.")

    xml_files = [n for n in z.namelist()
                 if n.lower().endswith("annotations.xml")]

    if len(xml_files) != 1:
        raise ValueError(f"Expected one annotations.xml, found {xml_files}")

    xml_bytes = z.read(xml_files[0])

root = ET.fromstring(xml_bytes)

# ---------------------------------------------------------------------------
# 3. Parse the CVAT XML
# ---------------------------------------------------------------------------

tracks = {}
frame_boxes = defaultdict(list)

for t in root.findall("track"):
    tid = str(t.get("id"))
    records = []

    for b in t.findall("box"):
        r = {
            "track_id": tid,
            "label": t.get("label", ""),
            "frame": int(b.get("frame")),
            "keyframe": int(b.get("keyframe", 0)),
            "outside": int(b.get("outside", 0)),
            "occluded": int(b.get("occluded", 0)),
            "xtl": float(b.get("xtl")),
            "ytl": float(b.get("ytl")),
            "xbr": float(b.get("xbr")),
            "ybr": float(b.get("ybr"))
        }
        records.append(r)
        frame_boxes[r["frame"]].append(r)

    tracks[tid] = records

if not tracks:
    raise ValueError("No person tracks found in CVAT XML.")

task = root.find("./meta/task")
if task is not None:
    task_name = task.findtext("name", "")
    task_size = int(task.findtext("size", "0"))

    if task_name != "PresenceIQ_W1_GroundTruth":
        raise ValueError(f"Unexpected CVAT task: {task_name}")

    if task_size != N_FRAMES:
        raise ValueError(f"Expected 50 frames, XML reports {task_size}.")

# ---------------------------------------------------------------------------
# 4. Open the exact video used for annotation
# ---------------------------------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open W1 annotation video.")

video_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = float(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if video_count < N_FRAMES:
    raise RuntimeError(
        f"Video contains {video_count} frames, expected at least 50."
    )

xml_size = root.find("./meta/task/original_size")
if xml_size is not None:
    xml_w = int(xml_size.findtext("width", "0"))
    xml_h = int(xml_size.findtext("height", "0"))
    if (xml_w, xml_h) != (width, height):
        raise RuntimeError("CVAT XML and video dimensions do not match.")

print("Video:", width, "x", height, "| FPS:", fps)
print("Video frames:", video_count)
print("Person tracks:", len(tracks))

# ---------------------------------------------------------------------------
# 5. Prepare output folders
# ---------------------------------------------------------------------------

if OUT.exists():
    shutil.rmtree(OUT)

FRAME_DIR = OUT / "annotated_frames"
SHEET_DIR = OUT / "contact_sheets"
CHECK_DIR = OUT / "checkpoint_frames"

for d in [FRAME_DIR, SHEET_DIR, CHECK_DIR]:
    d.mkdir(parents=True, exist_ok=True)

def color_for(tid):
    n = int(tid)
    return (70 + n * 53 % 170,
            70 + n * 97 % 170,
            70 + n * 131 % 170)

def iou(a, b):
    iw = max(0, min(a["xbr"], b["xbr"]) -
                max(a["xtl"], b["xtl"]))
    ih = max(0, min(a["ybr"], b["ybr"]) -
                max(a["ytl"], b["ytl"]))
    inter = iw * ih
    aa = max(0, a["xbr"]-a["xtl"]) * max(0, a["ybr"]-a["ytl"])
    ab = max(0, b["xbr"]-b["xtl"]) * max(0, b["ybr"]-b["ytl"])
    union = aa + ab - inter
    return inter / union if union > 0 else 0

def put_label(img, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    y0 = max(0, y - th - base - 4)
    cv2.rectangle(img, (x, y0), (x+tw+6, y0+th+base+4),
                  color, -1)
    cv2.putText(img, text, (x+3, y0+th+1), font,
                scale, (255,255,255), 1, cv2.LINE_AA)

# ---------------------------------------------------------------------------
# 6. Track-level quality analysis
# ---------------------------------------------------------------------------

track_report = []
static_review = []
bbox_errors = []

for tid, records in sorted(tracks.items(), key=lambda x: int(x[0])):
    records = sorted(records, key=lambda r: r["frame"])
    keyframes = [r["frame"] for r in records if r["keyframe"]]
    visible = [r for r in records if not r["outside"]]

    geometries = {
        (round(r["xtl"], 2), round(r["ytl"], 2),
         round(r["xbr"], 2), round(r["ybr"], 2))
        for r in records
    }

    centers = [
        ((r["xtl"]+r["xbr"])/2, (r["ytl"]+r["ybr"])/2)
        for r in visible
    ]

    movement = 0
    if centers:
        movement = max(
            math.hypot(x-centers[0][0], y-centers[0][1])
            for x, y in centers
        )

    invalid = 0
    outside_image = 0

    for r in records:
        if r["xbr"] <= r["xtl"] or r["ybr"] <= r["ytl"]:
            invalid += 1
            bbox_errors.append({
                "track_id": tid, "frame": r["frame"],
                "issue": "invalid_width_or_height"
            })

        if (r["xtl"] < 0 or r["ytl"] < 0 or
            r["xbr"] > width or r["ybr"] > height):
            outside_image += 1
            bbox_errors.append({
                "track_id": tid, "frame": r["frame"],
                "issue": "outside_image"
            })

    static = len(geometries) == 1 and len(keyframes) == 1

    row = {
        "track_id": tid,
        "label": records[0]["label"],
        "box_records": len(records),
        "unique_frames": len(set(r["frame"] for r in records)),
        "visible_frames": len(visible),
        "keyframe_count": len(keyframes),
        "keyframe_frames": ";".join(map(str, keyframes)),
        "unique_box_geometries": len(geometries),
        "max_center_shift_px": round(movement, 2),
        "invalid_boxes": invalid,
        "out_of_bounds_boxes": outside_image,
        "static_geometry": static,
        "review_status": (
            "REVIEW_STATIC_BOX" if static else "REVIEW_UPDATED_TRACK"
        )
    }
    track_report.append(row)

    if static:
        static_review.append({
            "track_id": tid,
            "frames": len(records),
            "keyframes": len(keyframes),
            "max_center_shift_px": round(movement, 2),
            "review_required": "Check box at all visible positions."
        })

# ---------------------------------------------------------------------------
# 7. Render each of the 50 frames sequentially
# ---------------------------------------------------------------------------

frame_report = []
overlap_report = []

for frame in range(N_FRAMES):
    ok, image = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"Video decoding failed at frame {frame}.")

    records = sorted(
        frame_boxes.get(frame, []),
        key=lambda r: int(r["track_id"])
    )
    visible = [r for r in records if not r["outside"]]

    for r in visible:
        x1 = max(0, min(width-1, round(r["xtl"])))
        y1 = max(0, min(height-1, round(r["ytl"])))
        x2 = max(0, min(width-1, round(r["xbr"])))
        y2 = max(0, min(height-1, round(r["ybr"])))

        color = color_for(r["track_id"])
        cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)

        suffix = " K" if r["keyframe"] else ""
        put_label(image, f"ID {r['track_id']}{suffix}",
                  x1, y1, color)

    overlaps = 0
    for i in range(len(visible)):
        for j in range(i+1, len(visible)):
            score = iou(visible[i], visible[j])
            if score >= IOU_LIMIT:
                overlaps += 1
                overlap_report.append({
                    "frame": frame,
                    "track_a": visible[i]["track_id"],
                    "track_b": visible[j]["track_id"],
                    "iou": round(score, 4),
                    "review": "Possible occlusion or duplicate box"
                })

    frame_report.append({
        "frame": frame,
        "box_records": len(records),
        "visible_tracks": len(visible),
        "overlap_pairs": overlaps,
        "keyframe_boxes": sum(r["keyframe"] for r in records)
    })

    frame_path = FRAME_DIR / f"frame_{frame:03d}.jpg"
    cv2.imwrite(str(frame_path), image,
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    if frame in CHECKPOINTS:
        cv2.imwrite(
            str(CHECK_DIR / f"checkpoint_{frame:02d}.jpg"),
            image, [cv2.IMWRITE_JPEG_QUALITY, 92]
        )

    del image

cap.release()

# ---------------------------------------------------------------------------
# 8. Generate five contact sheets (10 frames each)
# ---------------------------------------------------------------------------

TW, TH, HEADER = 480, 270, 30

for start in range(0, 50, 10):
    sheet = np.full((5*(TH+HEADER), 2*TW, 3),
                    245, dtype=np.uint8)

    for i, frame in enumerate(range(start, start+10)):
        img = cv2.imread(str(FRAME_DIR / f"frame_{frame:03d}.jpg"))
        if img is None:
            continue

        thumb = cv2.resize(img, (TW, TH),
                           interpolation=cv2.INTER_AREA)
        row, col = divmod(i, 2)
        x, y = col*TW, row*(TH+HEADER)

        cv2.putText(sheet, f"W1 | Frame {frame}",
                    (x+8, y+21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (20,20,20), 2, cv2.LINE_AA)

        sheet[y+HEADER:y+HEADER+TH, x:x+TW] = thumb
        del img, thumb

    cv2.imwrite(
        str(SHEET_DIR / f"frames_{start:02d}_{start+9:02d}.jpg"),
        sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    del sheet

# ---------------------------------------------------------------------------
# 9. Save reports
# ---------------------------------------------------------------------------

def save_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

save_csv(OUT/"track_quality.csv", track_report, list(track_report[0]))
save_csv(OUT/"static_tracks_review.csv", static_review,
         ["track_id","frames","keyframes",
          "max_center_shift_px","review_required"])
save_csv(OUT/"frame_quality.csv", frame_report, list(frame_report[0]))
save_csv(OUT/"overlap_review.csv", overlap_report,
         ["frame","track_a","track_b","iou","review"])
save_csv(OUT/"bbox_errors.csv", bbox_errors,
         ["track_id","frame","issue"])

# Preserve the source annotations and supporting benchmark data.
(OUT/"annotations.xml").write_bytes(xml_bytes)

support = OUT/"supporting_files"
support.mkdir()

for p in [MANIFEST, PREDICTIONS]:
    if p.is_file():
        shutil.copy2(p, support/p.name)

# ---------------------------------------------------------------------------
# 10. Summary
# ---------------------------------------------------------------------------

total_boxes = sum(len(v) for v in tracks.values())
single_keyframe = sum(r["keyframe_count"] == 1 for r in track_report)
full_tracks = sum(r["unique_frames"] == 50 for r in track_report)

summary = {
    "audit": "PresenceIQ V11.3.2",
    "timestamp": datetime.utcnow().isoformat()+"Z",
    "video": str(VIDEO),
    "video_dimensions": [width,height],
    "fps": fps,
    "frames_audited": N_FRAMES,
    "tracks": len(tracks),
    "interpolated_box_records": total_boxes,
    "tracks_covering_all_50_frames": full_tracks,
    "single_keyframe_tracks": single_keyframe,
    "static_geometry_tracks": len(static_review),
    "keyframe_total": sum(r["keyframe_count"] for r in track_report),
    "invalid_or_out_of_bounds_boxes": len(bbox_errors),
    "high_overlap_observations": len(overlap_report),
    "interpretation": [
        "Interpolated CVAT boxes are not independent manual annotations.",
        "Static tracks require visual review, not automatic rejection.",
        "Overlap may represent legitimate occlusion.",
        "This audit does not calculate IDF1, HOTA or MOTA.",
        "No model inference or training was performed."
    ]
}

with open(OUT/"v11_3_2_summary.json","w") as f:
    json.dump(summary,f,indent=2)

# ---------------------------------------------------------------------------
# 11. Create downloadable ZIP
# ---------------------------------------------------------------------------

ZIP_OUT.parent.mkdir(parents=True,exist_ok=True)

if ZIP_OUT.exists():
    ZIP_OUT.unlink()

with zipfile.ZipFile(ZIP_OUT,"w",zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file():
            z.write(p,p.relative_to(OUT))

with zipfile.ZipFile(ZIP_OUT) as z:
    if z.testzip():
        raise RuntimeError("Output ZIP integrity failure.")

print("\n"+"="*75)
print("PRESENCEIQ V11.3.2 | COMPLETE")
print("="*75)
print("Frames rendered:",N_FRAMES)
print("Tracks:",len(tracks))
print("Interpolated boxes:",total_boxes)
print("Full-coverage tracks:",full_tracks)
print("Single-keyframe tracks:",single_keyframe)
print("Static tracks requiring review:",len(static_review))
print("High-overlap observations:",len(overlap_report))
print("Invalid/out-of-bounds boxes:",len(bbox_errors))
print("\nContact sheets:",SHEET_DIR)
print("Track report:",OUT/"track_quality.csv")
print("Static track report:",OUT/"static_tracks_review.csv")
print("Summary:",OUT/"v11_3_2_summary.json")
print("ZIP:",ZIP_OUT)
print("="*75)

files.download(str(ZIP_OUT))
