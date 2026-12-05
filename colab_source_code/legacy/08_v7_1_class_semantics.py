# =============================================================================
# PRESENCEIQ | AIRC-SMARTCLASS PART 1 | V7.1 CLASS-SEMANTICS RESOLUTION
# ONE CELL | GOOGLE DRIVE | READ-ONLY ZIP | REUSES V7 CACHE
#
# WHY V7.1:
# - labels_list.csv uses STRING IDs: face, person, status, temp, mode, fan_lv.
# - These are semantic label names, NOT numeric YOLO class IDs.
# - V7 incorrectly tried int("face"), so its class map became empty.
# - Official Mendeley description reports people-counting, face, and AC-screen
#   annotation tasks; V7.1 treats the numeric-to-semantic mapping as PROVISIONAL
#   until the actual class-specific bounding-box crops are visually confirmed.
#
# V7.1:
# 1) Reads the textual metadata labels correctly.
# 2) Reuses the V7 scan cache; no 9.31 GB re-scan unless cache missing/stale.
# 3) Computes class-wise box geometry statistics from actual TXT files.
# 4) Creates per-class bounding-box crop sheets for IDs 0..5.
# 5) Writes a PROVISIONAL mapping for review, never silently confirms it.
# 6) Checks that V7's train/val/test split keeps each video group in one split.
# 7) Re-confirms missing labels; no empty labels are fabricated.
# 8) Does NOT train or extract the dataset.
# =============================================================================

# ------------------------------ USER SETTINGS ---------------------------------
ARCHIVE_PATH = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "downloads/part1/part1.zip"
)
V7_REPORT_DIR = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "reports/part1_preparation_v7"
)
OUTPUT_DIR = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "reports/part1_preparation_v7_1"
)

EXPECTED_YOLO_CLASS_IDS = list(range(6))
SAMPLES_PER_CLASS = 12
RANDOM_SEED = 42
REUSE_V7_CACHE = True

# Candidate mapping only. Confirm after looking at each class crop sheet.
# Rationale: class 0 has the largest box count and is a candidate for full-body
# people; class 1 is the next-largest and is a candidate for faces; IDs 2..5
# are similarly sized and are candidates for the four AC fields.
# This is NOT treated as confirmed ground truth by this cell.
PROVISIONAL_NUMERIC_TO_SEMANTIC = {
    0: "person",
    1: "face",
    2: "status",
    3: "temp",
    4: "mode",
    5: "fan_lv",
}
CONFIRMED_BY_USER = False  # Change to True only after visually verifying sheets.

# ------------------------------ DRIVE / IMPORTS -------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import os, re, csv, json, math, time, random, zipfile, statistics, hashlib
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from io import BytesIO

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    import sys, subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pillow"])
    from PIL import Image, ImageDraw, ImageFont

from IPython.display import display, Image as IPyImage

ARCHIVE_PATH = Path(ARCHIVE_PATH)
V7_REPORT_DIR = Path(V7_REPORT_DIR)
OUTPUT_DIR = Path(OUTPUT_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = V7_REPORT_DIR / "v7_scan_cache.json"
V7_SPLIT_PATH = V7_REPORT_DIR / "video_grouped_split_manifest.csv"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LABEL_NAMES = ["face", "person", "status", "temp", "mode", "fan_lv"]

def log(*args):
    print(*args, flush=True)

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def archive_signature(path):
    st = path.stat()
    return {
        "archive_path": str(path.resolve()),
        "size_bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }

def read_semantic_labels(zf):
    candidates = [
        n for n in zf.namelist()
        if PurePosixPath(n).name.casefold() == "labels_list.csv"
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one labels_list.csv, found {len(candidates)}: {candidates}"
        )

    path = candidates[0]
    raw = zf.read(path).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(raw.splitlines())
    rows = []
    for row in reader:
        rows.append({
            "dataset_label_id": (row.get("Label ID") or "").strip(),
            "label_type": (row.get("Label type") or "").strip(),
            "description": (row.get("Description") or "").strip(),
            "note": (row.get("Note") or "").strip(),
        })
    return path, rows

def read_yolo_rows(text):
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        p = line.strip().split()
        if not p:
            continue
        if len(p) != 5:
            continue
        try:
            cls_float = float(p[0])
            cls = int(cls_float)
            if cls_float != cls:
                continue
            x, y, w, h = map(float, p[1:])
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                continue
            if x - w/2 < -1e-6 or y - h/2 < -1e-6 or x + w/2 > 1.000001 or y + h/2 > 1.000001:
                continue
            rows.append({
                "class_id": cls, "cx": x, "cy": y, "w": w, "h": h,
                "line_no": line_no,
            })
        except Exception:
            continue
    return rows

def load_v7_cache():
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"V7 cache not found: {CACHE_PATH}. Run V7 first."
        )
    cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    if cached.get("cache_version") != 1:
        raise RuntimeError("Unsupported V7 cache version.")
    current = archive_signature(ARCHIVE_PATH)
    if cached.get("signature") != current:
        raise RuntimeError(
            "V7 cache archive signature does not match current ZIP. "
            "Run V7 again to rebuild the cache."
        )
    return cached["scan"]

def create_class_sheet(zf, image_records, class_id, output_path, seed=42):
    candidates = []
    for rec in image_records:
        if rec.get("pair_status") != "matched" or not rec.get("label_path"):
            continue
        counts = rec.get("class_counts", {})
        if int(counts.get(str(class_id), 0)) > 0:
            candidates.append(rec)

    rng = random.Random(seed + class_id)
    rng.shuffle(candidates)

    # Keep one representative box per image to avoid repeated frames dominating.
    chosen = candidates[:SAMPLES_PER_CLASS]
    cols = 3
    cell_w, cell_h = 360, 250
    rows = max(1, math.ceil(len(chosen) / cols))
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw_sheet = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
        small = ImageFont.truetype("DejaVuSans.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    samples = []
    for idx, rec in enumerate(chosen):
        try:
            label_text = zf.read(rec["label_path"]).decode("utf-8-sig", errors="replace")
            boxes = [b for b in read_yolo_rows(label_text) if b["class_id"] == class_id]
            if not boxes:
                continue
            # Choose a deterministic representative box from this image.
            box = boxes[0]
            img = Image.open(BytesIO(zf.read(rec["image_path"]))).convert("RGB")
            W, H = img.size

            x1 = (box["cx"] - box["w"]/2) * W
            y1 = (box["cy"] - box["h"]/2) * H
            x2 = (box["cx"] + box["w"]/2) * W
            y2 = (box["cy"] + box["h"]/2) * H

            # Crop around the box with contextual padding.
            bw = max(2, x2 - x1)
            bh = max(2, y2 - y1)
            pad_x = max(12, bw * 0.65)
            pad_y = max(12, bh * 0.65)
            left = max(0, int(x1 - pad_x))
            top = max(0, int(y1 - pad_y))
            right = min(W, int(x2 + pad_x))
            bottom = min(H, int(y2 + pad_y))
            crop = img.crop((left, top, right, bottom))
            crop.thumbnail((cell_w - 12, cell_h - 45))

            col = idx % cols
            row = idx // cols
            x0, y0 = col * cell_w, row * cell_h
            px = x0 + (cell_w - crop.width) // 2
            py = y0 + 28 + (cell_h - 40 - crop.height) // 2
            sheet.paste(crop, (px, py))

            # Draw the target box relative to the cropped and resized image.
            sx = crop.width / max(1, right - left)
            sy = crop.height / max(1, bottom - top)
            rx1 = px + (x1 - left) * sx
            ry1 = py + (y1 - top) * sy
            rx2 = px + (x2 - left) * sx
            ry2 = py + (y2 - top) * sy
            ImageDraw.Draw(sheet).rectangle((rx1, ry1, rx2, ry2), outline=(255, 30, 30), width=3)

            name = PROVISIONAL_NUMERIC_TO_SEMANTIC.get(class_id, "unmapped")
            title = f"YOLO ID {class_id} | candidate: {name}"
            draw_sheet.text((x0 + 6, y0 + 5), title[:45], fill="black", font=font)
            draw_sheet.text(
                (x0 + 6, y0 + cell_h - 17),
                PurePosixPath(rec["image_path"]).name[:48],
                fill="black", font=small
            )
            samples.append({
                "class_id": class_id,
                "provisional_name": name,
                "image_path": rec["image_path"],
                "label_path": rec["label_path"],
                "clip_group": rec.get("clip_group", ""),
                "box_xywh_normalized": [
                    box["cx"], box["cy"], box["w"], box["h"]
                ],
            })
        except Exception as exc:
            log(f"  Class {class_id} sample rendering warning:", repr(exc))

    sheet.save(output_path, quality=92)
    return candidates, samples, str(output_path)

def inspect_class_geometry(zf, image_records):
    per_class = defaultdict(list)
    sample_label_paths = defaultdict(list)
    for rec in image_records:
        if rec.get("pair_status") != "matched" or not rec.get("label_path"):
            continue
        try:
            text = zf.read(rec["label_path"]).decode("utf-8-sig", errors="replace")
        except Exception:
            continue
        for box in read_yolo_rows(text):
            per_class[box["class_id"]].append(box)
            if rec["label_path"] not in sample_label_paths[box["class_id"]]:
                sample_label_paths[box["class_id"]].append(rec["label_path"])

    rows = []
    for cid in sorted(per_class):
        boxes = per_class[cid]
        widths = [b["w"] for b in boxes]
        heights = [b["h"] for b in boxes]
        areas = [b["w"] * b["h"] for b in boxes]
        ratios = [b["w"] / b["h"] for b in boxes if b["h"] > 0]
        rows.append({
            "yolo_class_id": cid,
            "provisional_semantic_name": PROVISIONAL_NUMERIC_TO_SEMANTIC.get(cid, "UNMAPPED"),
            "box_count": len(boxes),
            "median_width_norm": statistics.median(widths),
            "median_height_norm": statistics.median(heights),
            "median_area_norm": statistics.median(areas),
            "median_aspect_ratio": statistics.median(ratios) if ratios else None,
            "mean_width_norm": statistics.mean(widths),
            "mean_height_norm": statistics.mean(heights),
            "unique_label_files": len(sample_label_paths[cid]),
        })
    return rows

def check_video_split():
    if not V7_SPLIT_PATH.exists():
        return {"exists": False, "valid": False, "reason": "V7 split manifest missing."}
    rows = []
    with V7_SPLIT_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    mapping = defaultdict(set)
    for row in rows:
        if row.get("pair_status") == "matched":
            mapping[row.get("clip_group", "")].add(row.get("split", ""))
    conflicts = {g: sorted(v) for g, v in mapping.items() if len(v) != 1}
    unassigned = [g for g, v in mapping.items() if not g or "unassigned_group" in v]
    split_counts = Counter(row.get("split", "") for row in rows if row.get("pair_status") == "matched")
    return {
        "exists": True,
        "valid": not conflicts and not unassigned,
        "group_count": len(mapping),
        "conflicting_groups": conflicts,
        "unassigned_groups": unassigned,
        "image_counts": dict(split_counts),
    }

# ------------------------------ MAIN -------------------------------------------
def main():
    started = time.time()
    log("=" * 78)
    log("PRESENCEIQ | V7.1 CLASS-SEMANTICS RESOLUTION")
    log("Archive:", ARCHIVE_PATH)
    log("V7 cache:", CACHE_PATH)
    log("Output:", OUTPUT_DIR)
    log("=" * 78)

    if not ARCHIVE_PATH.is_file():
        raise FileNotFoundError(f"Archive not found: {ARCHIVE_PATH}")

    scan = load_v7_cache()
    image_records = scan["image_records"]
    log("RESUME: Reused V7 cache; no full archive re-index required.")
    log("Cached images:", len(image_records))
    log("Cached match summary:", scan["counts"])

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as zf:
        metadata_path, semantic_rows = read_semantic_labels(zf)
        log("\nMetadata file:", metadata_path)
        log("Textual semantic labels:")
        for row in semantic_rows:
            log(
                f"  {row['dataset_label_id']:8s} | {row['label_type']} | "
                f"{row['description']}"
            )

        log("\nComputing numeric YOLO class geometry from actual annotations...")
        geometry_rows = inspect_class_geometry(zf, image_records)

        log("\nCreating per-class visual crop sheets...")
        sheet_results = []
        for cid in EXPECTED_YOLO_CLASS_IDS:
            candidates, samples, path = create_class_sheet(
                zf, image_records, cid,
                OUTPUT_DIR / f"yolo_class_{cid}_visual_review.jpg",
                seed=RANDOM_SEED
            )
            sheet_results.append({
                "class_id": cid,
                "candidate_images": len(candidates),
                "samples_rendered": len(samples),
                "sheet_path": path,
                "samples": samples,
            })
            log(
                f"  YOLO class {cid}: {len(candidates)} candidate images; "
                f"{len(samples)} visual crops -> {path}"
            )

    write_csv(
        OUTPUT_DIR / "semantic_label_definitions.csv",
        semantic_rows,
        ["dataset_label_id", "label_type", "description", "note"]
    )
    write_csv(
        OUTPUT_DIR / "numeric_class_geometry.csv",
        geometry_rows,
        [
            "yolo_class_id", "provisional_semantic_name", "box_count",
            "median_width_norm", "median_height_norm", "median_area_norm",
            "median_aspect_ratio", "mean_width_norm", "mean_height_norm",
            "unique_label_files",
        ]
    )

    candidate_rows = []
    for cid in EXPECTED_YOLO_CLASS_IDS:
        candidate_rows.append({
            "yolo_class_id": cid,
            "provisional_semantic_name": PROVISIONAL_NUMERIC_TO_SEMANTIC.get(cid, ""),
            "mapping_status": "PROVISIONAL_NOT_CONFIRMED",
            "evidence": (
                "Candidate based on class frequency pattern and dataset task description; "
                "must be visually checked against the class-specific crop sheet."
            ),
            "visual_sheet": str(OUTPUT_DIR / f"yolo_class_{cid}_visual_review.jpg"),
        })
    write_csv(
        OUTPUT_DIR / "provisional_yolo_class_mapping.csv",
        candidate_rows,
        ["yolo_class_id", "provisional_semantic_name", "mapping_status",
         "evidence", "visual_sheet"]
    )

    split_check = check_video_split()
    missing = scan.get("missing_records", [])
    ambiguous = scan.get("ambiguous_records", [])
    class_ids_found = [r["yolo_class_id"] for r in geometry_rows]
    all_six_present = set(class_ids_found) == set(EXPECTED_YOLO_CLASS_IDS)

    # Never mark training-ready solely because a provisional mapping exists.
    training_ready = bool(
        CONFIRMED_BY_USER
        and all_six_present
        and split_check.get("valid")
        and len(ambiguous) == 0
    )

    summary = {
        "version": "V7.1",
        "created_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "archive_path": str(ARCHIVE_PATH),
        "cache_reused": True,
        "metadata_file": metadata_path,
        "semantic_label_definitions": semantic_rows,
        "provisional_numeric_to_semantic": {
            str(k): v for k, v in PROVISIONAL_NUMERIC_TO_SEMANTIC.items()
        },
        "mapping_confirmed_by_user": CONFIRMED_BY_USER,
        "numeric_class_geometry": geometry_rows,
        "class_sheets": [
            {k: v for k, v in item.items() if k != "samples"}
            for item in sheet_results
        ],
        "missing_label_count": len(missing),
        "ambiguous_pair_count": len(ambiguous),
        "video_split_integrity": split_check,
        "training_ready": training_ready,
        "important_note": (
            "The metadata Label ID values are textual semantic IDs and do not "
            "directly specify numeric YOLO class IDs. The proposed mapping remains "
            "provisional until each class-specific visual sheet is checked."
        ),
        "outputs": {
            "semantic_label_definitions": str(OUTPUT_DIR / "semantic_label_definitions.csv"),
            "numeric_class_geometry": str(OUTPUT_DIR / "numeric_class_geometry.csv"),
            "provisional_mapping": str(OUTPUT_DIR / "provisional_yolo_class_mapping.csv"),
            "video_split_manifest": str(V7_SPLIT_PATH),
        },
    }
    write_json(OUTPUT_DIR / "v7_1_class_semantics_summary.json", summary)

    log("\n" + "=" * 78)
    log("V7.1 SUMMARY")
    log("Semantic metadata labels:", len(semantic_rows))
    log("Numeric YOLO classes found:", class_ids_found)
    log("Provisional mapping:", PROVISIONAL_NUMERIC_TO_SEMANTIC)
    log("Missing image-label pairs:", len(missing))
    log("Ambiguous pairs:", len(ambiguous))
    log("Video split integrity:", split_check)
    log("Mapping confirmed:", CONFIRMED_BY_USER)
    log("TRAINING READY:", training_ready)
    log("Output folder:", OUTPUT_DIR)
    log("Summary:", OUTPUT_DIR / "v7_1_class_semantics_summary.json")
    log("Elapsed seconds:", round(time.time() - started, 2))
    log("No extraction, re-download, or training performed.")
    log("=" * 78)

    # Display all six crop sheets in notebook output.
    for item in sheet_results:
        p = Path(item["sheet_path"])
        if p.exists():
            log(f"\nVISUAL REVIEW — YOLO CLASS {item['class_id']}")
            display(IPyImage(filename=str(p)))

main()
