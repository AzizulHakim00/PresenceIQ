# =============================================================================
# PRESENCEIQ | V9.1 | HELD-OUT TEST EVALUATION + PER-VIDEO ERROR ANALYSIS
# ONE GOOGLE COLAB CELL | NO TRAINING | TEST SET METRICS RUN ONCE
#
# Uses:
#   Prepared dataset:
#     MyDrive/PresenceIQ/AIRC_SMARTCLASS/prepared/v8_person_face_2class/
#   V9 best checkpoint:
#     MyDrive/PresenceIQ/AIRC_SMARTCLASS/training_runs/
#       v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt
#   Prepared image manifest:
#     prepared/v8_person_face_2class/reports/prepared_image_manifest.csv
#
# What it does:
#   1) Copies ONLY the 607 held-out test images/labels to Colab local storage.
#   2) Removes exact duplicate annotation rows from the LOCAL test copy only,
#      matching the V8.1 label-cleaning rule. Drive originals remain untouched.
#   3) Runs Ultralytics mAP evaluation on split="test" exactly once.
#   4) Runs one-image-at-a-time fixed-threshold inference for per-image/per-video
#      TP/FP/FN diagnostics (conf=0.25, IoU match=0.50).
#   5) Saves class metrics, video-group metrics, image diagnostics, confusion
#      matrix/PR plots, and annotated examples to Drive.
#   6) RAM SAFE + resumable: inference batch=1/workers=0; official test mAP is not repeated if its result JSON exists;
#      per-image diagnostic inference resumes from the last saved checkpoint.
#
# IMPORTANT:
#   - This cell DOES NOT train or modify the model.
#   - This cell NEVER edits the prepared Drive dataset or its labels.
#   - Test mAP is the official held-out result. Fixed-threshold metrics are
#     separate operating-point diagnostics, NOT mAP.
#   - Do not tune model settings using these test results. Use validation data
#     for future model selection.
# =============================================================================

# ------------------------------- USER SETTINGS --------------------------------
DRIVE_ROOT = "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS"

DATASET_ROOT = DRIVE_ROOT + "/prepared/v8_person_face_2class"
BEST_CHECKPOINT = (
    DRIVE_ROOT
    + "/training_runs/v9_yolo11n_personface/"
      "yolo11n_personface_50ep_seed42/weights/best.pt"
)

PREPARED_MANIFEST = (
    DATASET_ROOT + "/reports/prepared_image_manifest.csv"
)
V7_SPLIT_MANIFEST = (
    DRIVE_ROOT
    + "/reports/part1_preparation_v7/video_grouped_split_manifest.csv"
)

OUTPUT_ROOT = DRIVE_ROOT + "/reports/v9_1_test_evaluation"
LOCAL_TEST_ROOT = "/content/presenceiq_v9_1_test"

IMAGE_SIZE = 640
BATCH_SIZE = 1                 # RAM-safe evaluation batch
WORKERS = 0                    # Disable multiprocessing/prefetch workers
DIAGNOSTIC_BATCH_SIZE = 1
OFFICIAL_CONF = 0.001       # Standard low-confidence threshold for mAP calculation
OFFICIAL_IOU = 0.70         # Ultralytics NMS IoU for official validation
DIAGNOSTIC_CONF = 0.25      # Fixed operating point for per-image/per-video diagnostics
MATCH_IOU = 0.50            # IoU threshold for fixed-threshold TP/FP/FN matching
MAX_VISUAL_EXAMPLES = 48
RANDOM_VISUAL_SAMPLES = 12
SEED = 42

# Reported V9 validation metrics from the completed training log. These are
# reference-only values for a test-vs-validation gap summary; they are not
# recomputed or used to tune the model.
V9_VALIDATION_REFERENCE = {
    "overall": {
        "precision": 0.8743457288157129,
        "recall": 0.8738373306337012,
        "mAP50": 0.9264322703487421,
        "mAP50_95": 0.6516149035545667,
    },
    "per_class": {
        "person": {
            "precision": 0.9364516345268812,
            "recall": 0.9627450980392157,
            "mAP50": 0.9720105444730239,
            "mAP50_95": 0.6954632749108118,
        },
        "face": {
            "precision": 0.8122398231045447,
            "recall": 0.7849295632281866,
            "mAP50": 0.8808539962244603,
            "mAP50_95": 0.6077665321983213,
        },
    },
}

# Set True ONLY if the official evaluation was interrupted before its metrics
# JSON was saved, or if you deliberately need to repeat the held-out test.
ALLOW_REEVALUATE = False

CLASS_NAMES = {0: "person", 1: "face"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED_TEST_IMAGES = 607
EXPECTED_TEST_GROUPS = 3

# ------------------------------- DRIVE + IMPORTS ------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import os, sys, csv, json, math, time, random, shutil, subprocess, gc
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "numpy", "pillow"])
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

try:
    import torch
except ImportError:
    raise RuntimeError("PyTorch is unavailable. Use a Google Colab runtime with PyTorch installed.")

try:
    import ultralytics
    from ultralytics import YOLO
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.212"])
    import ultralytics
    from ultralytics import YOLO

# Keep the evaluation software consistent with the V9 training run.
if ultralytics.__version__ != "8.4.212":
    print(
        f"Installing Ultralytics 8.4.212 to match V9 training "
        f"(current={ultralytics.__version__})..."
    )
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "ultralytics==8.4.212"
    ])
    import importlib
    importlib.reload(ultralytics)
    from ultralytics import YOLO
    if ultralytics.__version__ != "8.4.212":
        raise RuntimeError(
            f"Could not establish Ultralytics 8.4.212; found {ultralytics.__version__}"
        )

# ------------------------------- PATHS -----------------------------------------
from pathlib import Path
DRIVE_ROOT_P = Path(DRIVE_ROOT)
DATASET_ROOT_P = Path(DATASET_ROOT)
CHECKPOINT_P = Path(BEST_CHECKPOINT)
MANIFEST_P = Path(PREPARED_MANIFEST)
V7_MANIFEST_P = Path(V7_SPLIT_MANIFEST)
OUT_P = Path(OUTPUT_ROOT)
LOCAL_ROOT_P = Path(LOCAL_TEST_ROOT)

OFFICIAL_JSON = OUT_P / "v9_1_official_test_metrics.json"
OFFICIAL_STARTED = OUT_P / "v9_1_official_test_started.json"
DIAGNOSTIC_CHECKPOINT = OUT_P / "v9_1_per_image_diagnostics_checkpoint.json"
FINAL_SUMMARY = OUT_P / "v9_1_test_evaluation_summary.json"
CLASS_CSV = OUT_P / "v9_1_per_class_metrics.csv"
VIDEO_CSV = OUT_P / "v9_1_per_video_metrics.csv"
IMAGE_CSV = OUT_P / "v9_1_per_image_diagnostics.csv"
SAMPLE_CSV = OUT_P / "v9_1_prediction_samples_manifest.csv"
VISUAL_DIR = OUT_P / "visual_examples"
CONTACT_SHEET = OUT_P / "v9_1_test_prediction_contact_sheet.jpg"
TEST_YAML = LOCAL_ROOT_P / "data.yaml"

OUT_P.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

def log(*args):
    print(*args, flush=True)

def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

def write_csv_atomic(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)

def canonical_label_line(line):
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Malformed YOLO label row: {line!r}")
    class_value = float(parts[0])
    class_id = int(class_value)
    coords = [float(v) for v in parts[1:]]
    if class_value != class_id or class_id not in CLASS_NAMES:
        raise ValueError(f"Unexpected class ID in test label: {parts[0]}")
    if not all(math.isfinite(v) for v in coords):
        raise ValueError(f"Non-finite test label coordinates: {line!r}")
    cx, cy, bw, bh = coords
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
        raise ValueError(f"Out-of-range test label coordinates: {line!r}")
    if (
        cx - bw / 2 < -1e-6 or cy - bh / 2 < -1e-6
        or cx + bw / 2 > 1.000001 or cy + bh / 2 > 1.000001
    ):
        raise ValueError(f"Test box extends outside image: {line!r}")
    key = (class_id, round(cx, 10), round(cy, 10), round(bw, 10), round(bh, 10))
    # V8.1 preserved the original numeric token strings after validating them.
    # Keep the same representation so this local copy matches the V9 training labels.
    return key, " ".join(parts)

def load_prepared_manifest():
    if not MANIFEST_P.is_file():
        raise FileNotFoundError(
            "Prepared image manifest is missing: " + str(MANIFEST_P)
        )
    with MANIFEST_P.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {"split", "clip_group", "image_dest"}
        if not required.issubset(fields):
            raise ValueError(
                f"Prepared manifest missing columns {sorted(required - set(fields))}; "
                f"found {fields}"
            )
        rows = list(reader)
    return rows

def load_v7_test_groups():
    """Cross-check the three held-out video groups in the original V7 manifest."""
    if not V7_MANIFEST_P.is_file():
        return {"available": False, "reason": "V7 split manifest not found"}
    with V7_MANIFEST_P.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {"image_path", "clip_group", "split", "pair_status"}
        if not required.issubset(fields):
            return {"available": False, "reason": f"Missing columns: {sorted(required - set(fields))}"}
        rows = list(reader)
    groups = sorted({
        str(r["clip_group"]).strip()
        for r in rows
        if str(r["split"]).strip().lower() == "test"
        and str(r["pair_status"]).strip().lower() == "matched"
        and str(r["clip_group"]).strip()
    })
    return {
        "available": True,
        "test_groups": groups,
        "test_group_count": len(groups),
        "test_image_rows": sum(
            1 for r in rows
            if str(r["split"]).strip().lower() == "test"
            and str(r["pair_status"]).strip().lower() == "matched"
        ),
    }

def prepare_test_copy(manifest_rows):
    """Copy test images/labels to local disk and deduplicate labels locally only."""
    test_rows = [
        r for r in manifest_rows
        if str(r.get("split", "")).strip().lower() == "test"
    ]
    if not test_rows:
        raise RuntimeError("No test rows found in prepared_image_manifest.csv")

    img_src_dir = DATASET_ROOT_P / "images" / "test"
    lbl_src_dir = DATASET_ROOT_P / "labels" / "test"
    if not img_src_dir.is_dir() or not lbl_src_dir.is_dir():
        raise FileNotFoundError(
            f"Expected test directories are missing: {img_src_dir} / {lbl_src_dir}"
        )

    img_dst_dir = LOCAL_ROOT_P / "images" / "test"
    lbl_dst_dir = LOCAL_ROOT_P / "labels" / "test"
    img_dst_dir.mkdir(parents=True, exist_ok=True)
    lbl_dst_dir.mkdir(parents=True, exist_ok=True)

    group_by_name = {}
    manifest_by_name = {}
    copied_images = 0
    reused_images = 0
    duplicate_rows_removed = 0
    label_files_written = 0

    for row in test_rows:
        image_dest = Path(str(row["image_dest"]))
        image_name = image_dest.name
        group = str(row["clip_group"]).strip()
        if not image_name or not group:
            raise ValueError(f"Bad prepared manifest row: {row}")

        src_img = img_src_dir / image_name
        src_lbl = lbl_src_dir / (Path(image_name).stem + ".txt")
        dst_img = img_dst_dir / image_name
        dst_lbl = lbl_dst_dir / (Path(image_name).stem + ".txt")

        if not src_img.is_file():
            raise FileNotFoundError(f"Test image missing: {src_img}")
        if not src_lbl.is_file():
            raise FileNotFoundError(f"Test label missing: {src_lbl}")

        # Incremental, verified image copy. Drive source is never modified.
        if dst_img.is_file() and dst_img.stat().st_size == src_img.stat().st_size:
            reused_images += 1
        else:
            tmp = dst_img.with_name(dst_img.name + ".partial")
            shutil.copy2(src_img, tmp)
            if tmp.stat().st_size != src_img.stat().st_size:
                raise IOError(f"Image copy size mismatch: {src_img}")
            os.replace(tmp, dst_img)
            copied_images += 1

        # Apply the same canonical exact-duplicate removal as V8.1 to a local copy.
        raw_lines = src_lbl.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        seen = set()
        kept = []
        removed_here = 0
        for line in raw_lines:
            if not line.strip():
                continue
            key, normalized = canonical_label_line(line)
            if key in seen:
                removed_here += 1
                continue
            seen.add(key)
            kept.append(normalized)
        duplicate_rows_removed += removed_here

        clean_text = "\n".join(kept) + ("\n" if kept else "")
        current = dst_lbl.read_text(encoding="utf-8", errors="replace") if dst_lbl.is_file() else None
        if current != clean_text:
            tmp = dst_lbl.with_name(dst_lbl.name + ".partial")
            tmp.write_text(clean_text, encoding="utf-8")
            os.replace(tmp, dst_lbl)
            label_files_written += 1

        group_by_name[image_name] = group
        manifest_by_name[image_name] = {
            "clip_group": group,
            "image_path": str(dst_img),
            "label_path": str(dst_lbl),
        }

    # Strictly check the prepared manifest and actual folders agree.
    actual_images = sorted(
        p.name for p in img_dst_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    expected_images = sorted(group_by_name)
    if actual_images != expected_images:
        missing = sorted(set(expected_images) - set(actual_images))
        extra = sorted(set(actual_images) - set(expected_images))
        raise RuntimeError(
            f"Local test image inventory mismatch. Missing={missing[:5]}, extra={extra[:5]}"
        )

    # Ensure labels are paired and count the test instances/backgrounds.
    person_boxes = face_boxes = backgrounds = 0
    for image_name in expected_images:
        label_path = lbl_dst_dir / (Path(image_name).stem + ".txt")
        if not label_path.is_file():
            raise FileNotFoundError(f"Local test label missing: {label_path}")
        lines = [x for x in label_path.read_text().splitlines() if x.strip()]
        if not lines:
            backgrounds += 1
        for line in lines:
            cid = int(line.split()[0])
            if cid == 0:
                person_boxes += 1
            elif cid == 1:
                face_boxes += 1

    # Test-only YAML: train/val/test all point to the local test directory,
    # but only split="test" is used by the official evaluation below.
    yaml_text = (
        f"path: '{LOCAL_ROOT_P.as_posix()}'\n"
        "train: images/test\n"
        "val: images/test\n"
        "test: images/test\n"
        "nc: 2\n"
        "names:\n"
        "  0: person\n"
        "  1: face\n"
    )
    LOCAL_ROOT_P.mkdir(parents=True, exist_ok=True)
    TEST_YAML.write_text(yaml_text, encoding="utf-8")

    return {
        "test_images": [img_dst_dir / n for n in expected_images],
        "group_by_name": group_by_name,
        "manifest_by_name": manifest_by_name,
        "counts": {
            "images": len(expected_images),
            "person_boxes_after_dedup": person_boxes,
            "face_boxes_after_dedup": face_boxes,
            "background_images": backgrounds,
            "exact_duplicate_rows_removed_local_only": duplicate_rows_removed,
            "images_copied": copied_images,
            "images_reused": reused_images,
            "label_files_written": label_files_written,
            "video_groups": sorted(set(group_by_name.values())),
        },
    }

def extract_official_metrics(metrics):
    """Convert Ultralytics DetMetrics into plain JSON-safe values."""
    box = getattr(metrics, "box", None)
    if box is None:
        raise RuntimeError("Ultralytics returned no detection box metrics.")

    result_dict = getattr(metrics, "results_dict", {}) or {}
    def first_value(keys, fallback=None):
        for key in keys:
            if key in result_dict:
                try:
                    return float(result_dict[key])
                except Exception:
                    pass
        return fallback

    overall = {
        "precision": first_value(["metrics/precision(B)", "metrics/precision"]),
        "recall": first_value(["metrics/recall(B)", "metrics/recall"]),
        "mAP50": first_value(["metrics/mAP50(B)", "metrics/mAP50"]),
        "mAP50_95": first_value(["metrics/mAP50-95(B)", "metrics/mAP50-95"]),
    }

    def arr(name):
        value = getattr(box, name, None)
        if value is None:
            return []
        try:
            return np.asarray(value).astype(float).tolist()
        except Exception:
            return []

    class_ids = []
    try:
        class_ids = np.asarray(box.ap_class_index).astype(int).tolist()
    except Exception:
        pass

    p, r = arr("p"), arr("r")
    ap50, ap = arr("ap50"), arr("ap")
    per_class = []
    for i, cid in enumerate(class_ids):
        per_class.append({
            "class_id": int(cid),
            "class_name": CLASS_NAMES.get(int(cid), f"class_{cid}"),
            "precision": p[i] if i < len(p) else None,
            "recall": r[i] if i < len(r) else None,
            "mAP50": ap50[i] if i < len(ap50) else None,
            "mAP50_95": ap[i] if i < len(ap) else None,
        })

    return {
        "overall": overall,
        "per_class": per_class,
        "results_dict": {
            str(k): (float(v) if isinstance(v, (int, float, np.number)) else str(v))
            for k, v in result_dict.items()
        },
    }

def xywhn_to_xyxy(box, width, height):
    cx, cy, bw, bh = box
    return [
        (cx - bw / 2) * width,
        (cy - bh / 2) * height,
        (cx + bw / 2) * width,
        (cy + bh / 2) * height,
    ]

def box_iou_xyxy(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def read_ground_truth(label_path, width, height):
    boxes_by_class = {cid: [] for cid in CLASS_NAMES}
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        cid = int(parts[0])
        coords = [float(v) for v in parts[1:]]
        boxes_by_class[cid].append(xywhn_to_xyxy(coords, width, height))
    return boxes_by_class

def fixed_threshold_counts(gt_by_class, pred_boxes, pred_classes, pred_conf):
    counts = {
        cid: {"tp": 0, "fp": 0, "fn": 0, "gt": len(gt_by_class[cid]), "pred": 0}
        for cid in CLASS_NAMES
    }
    for cid in CLASS_NAMES:
        gt = list(gt_by_class[cid])
        pred_indices = [
            i for i, c in enumerate(pred_classes)
            if int(c) == cid and float(pred_conf[i]) >= DIAGNOSTIC_CONF
        ]
        pred_indices.sort(key=lambda i: float(pred_conf[i]), reverse=True)
        counts[cid]["pred"] = len(pred_indices)
        matched_gt = set()

        for pred_i in pred_indices:
            pred_box = pred_boxes[pred_i]
            best_j, best_iou = None, 0.0
            for j, gt_box in enumerate(gt):
                if j in matched_gt:
                    continue
                iou = box_iou_xyxy(pred_box, gt_box)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j is not None and best_iou >= MATCH_IOU:
                counts[cid]["tp"] += 1
                matched_gt.add(best_j)
            else:
                counts[cid]["fp"] += 1
        counts[cid]["fn"] = len(gt) - len(matched_gt)
    return counts

def safe_prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1

def draw_annotated_sample(image_path, label_path, result, save_path):
    """Green = ground truth; red = model prediction."""
    with Image.open(image_path) as im:
        canvas = im.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    w, h = canvas.size
    gt_by_class = read_ground_truth(label_path, w, h)
    for cid, boxes in gt_by_class.items():
        for box in boxes:
            draw.rectangle(box, outline=(0, 190, 80), width=3)
            draw.text((max(0, box[0]), max(0, box[1] - 14)),
                      f"GT {CLASS_NAMES[cid]}", fill=(0, 150, 60), font=font)

    if result.boxes is not None and len(result.boxes) > 0:
        pboxes = result.boxes.xyxy.cpu().numpy().tolist()
        pclasses = result.boxes.cls.cpu().numpy().astype(int).tolist()
        pconfs = result.boxes.conf.cpu().numpy().tolist()
        for box, cid, conf in zip(pboxes, pclasses, pconfs):
            draw.rectangle(box, outline=(235, 45, 45), width=2)
            draw.text((max(0, box[0]), min(h - 16, max(0, box[1] + 2))),
                      f"Pred {CLASS_NAMES.get(cid, cid)} {conf:.2f}",
                      fill=(220, 30, 30), font=font)

    canvas.save(save_path, quality=90)

def aggregate_rows(rows, group_by_name):
    per_video = {}
    for row in rows:
        image_name = row["image"]
        group = group_by_name.get(image_name, "UNKNOWN")
        if group not in per_video:
            per_video[group] = {
                "video_group": group,
                "images": 0,
                **{
                    f"{CLASS_NAMES[cid]}_{suffix}": 0
                    for cid in CLASS_NAMES
                    for suffix in ("tp", "fp", "fn", "gt", "pred")
                },
            }
        target = per_video[group]
        target["images"] += 1
        for cid in CLASS_NAMES:
            name = CLASS_NAMES[cid]
            for suffix in ("tp", "fp", "fn", "gt", "pred"):
                target[f"{name}_{suffix}"] += int(row[f"{name}_{suffix}"])

    out = []
    for group in sorted(per_video):
        row = per_video[group]
        for name in CLASS_NAMES.values():
            tp, fp, fn = row[f"{name}_tp"], row[f"{name}_fp"], row[f"{name}_fn"]
            p, r, f1 = safe_prf(tp, fp, fn)
            row[f"{name}_precision"] = p
            row[f"{name}_recall"] = r
            row[f"{name}_f1"] = f1
        all_tp = sum(row[f"{CLASS_NAMES[c]}_tp"] for c in CLASS_NAMES)
        all_fp = sum(row[f"{CLASS_NAMES[c]}_fp"] for c in CLASS_NAMES)
        all_fn = sum(row[f"{CLASS_NAMES[c]}_fn"] for c in CLASS_NAMES)
        p, r, f1 = safe_prf(all_tp, all_fp, all_fn)
        row.update({
            "overall_tp": all_tp, "overall_fp": all_fp, "overall_fn": all_fn,
            "overall_precision": p, "overall_recall": r, "overall_f1": f1,
        })
        out.append(row)
    return out

def make_contact_sheet(paths, output_path, columns=3, thumb_size=(360, 240)):
    if not paths:
        return False
    thumbs = []
    for path in paths:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail(thumb_size)
                thumbs.append((path.name, im.copy()))
        except Exception:
            continue
    if not thumbs:
        return False
    rows = math.ceil(len(thumbs) / columns)
    cell_w, cell_h = thumb_size[0], thumb_size[1] + 28
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
    for i, (name, im) in enumerate(thumbs):
        x = (i % columns) * cell_w
        y = (i // columns) * cell_h
        sheet.paste(im, (x, y + 22))
        draw.text((x + 4, y + 4), name[:52], fill="black", font=font)
    sheet.save(output_path, quality=88)
    return True

# -------------------------------- MAIN -----------------------------------------
def main():
    started = time.time()
    log("=" * 82)
    log("PRESENCEIQ | V9.1 HELD-OUT TEST EVALUATION")
    log("Checkpoint:", CHECKPOINT_P)
    log("Dataset:", DATASET_ROOT_P)
    log("Output:", OUT_P)
    log("=" * 82)

    if FINAL_SUMMARY.is_file() and not ALLOW_REEVALUATE:
        log("A completed V9.1 summary already exists. No test evaluation will be repeated.")
        log("Existing summary:", FINAL_SUMMARY)
        log("If you intentionally need a fresh test evaluation, archive the output folder")
        log("and set ALLOW_REEVALUATE=True.")
        return

    if not DATASET_ROOT_P.is_dir():
        raise FileNotFoundError(f"Prepared dataset folder not found: {DATASET_ROOT_P}")
    if not CHECKPOINT_P.is_file():
        raise FileNotFoundError(f"V9 best.pt checkpoint not found: {CHECKPOINT_P}")

    # Prevent accidental repeated test peeking after a partial failed run.
    if OFFICIAL_STARTED.is_file() and not OFFICIAL_JSON.is_file() and not ALLOW_REEVALUATE:
        raise RuntimeError(
            "An earlier official test evaluation started but did not save its metrics. "
            "To deliberately retry after confirming the previous run failed, set "
            "ALLOW_REEVALUATE=True."
        )

    device = "0" if torch.cuda.is_available() else "cpu"
    log("Device:", "Tesla T4 / CUDA" if device == "0" else "CPU")
    log("Ultralytics:", ultralytics.__version__)
    log("Official test confidence:", OFFICIAL_CONF)
    log("Diagnostic confidence:", DIAGNOSTIC_CONF)
    log("Diagnostic IoU match threshold:", MATCH_IOU)

    log("\n[1/5] Loading manifests and preparing local test-only copy...")
    manifest_rows = load_prepared_manifest()
    v7_groups = load_v7_test_groups()
    log("V7 split manifest check:", v7_groups)

    prepared = prepare_test_copy(manifest_rows)
    test_images = prepared["test_images"]
    group_by_name = prepared["group_by_name"]
    counts = prepared["counts"]
    log("Test-copy summary:", counts)

    if len(test_images) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            f"Expected exactly {EXPECTED_TEST_IMAGES} held-out test images from the V9 "
            f"run log, but the prepared manifest contains {len(test_images)}. "
            "Stopping rather than evaluating an unexpected split."
        )
    if len(set(group_by_name.values())) != EXPECTED_TEST_GROUPS:
        log(
            "WARNING: Expected", EXPECTED_TEST_GROUPS,
            "test video groups based on V9 run log; found",
            sorted(set(group_by_name.values()))
        )

    # Ensure manifest grouping agrees with the original V7 test groups when available.
    if v7_groups.get("available"):
        prepared_groups = sorted(set(group_by_name.values()))
        if prepared_groups != sorted(v7_groups["test_groups"]):
            raise RuntimeError(
                "Prepared manifest video groups do not match V7 test groups: "
                f"prepared={prepared_groups}, V7={v7_groups['test_groups']}"
            )
        if v7_groups.get("test_image_rows") != len(test_images):
            raise RuntimeError(
                "Prepared test image count differs from V7 matched test rows: "
                f"{len(test_images)} vs {v7_groups.get('test_image_rows')}"
            )

    log("\n[2/5] Running official Ultralytics test mAP evaluation...")
    if OFFICIAL_JSON.is_file() and not ALLOW_REEVALUATE:
        official = json.loads(OFFICIAL_JSON.read_text(encoding="utf-8"))
        log("Official test metrics already saved; reusing without re-evaluation.")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        write_json_atomic(OFFICIAL_STARTED, {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(CHECKPOINT_P),
            "test_images": len(test_images),
            "note": "Official held-out test mAP evaluation started."
        })
        model = YOLO(str(CHECKPOINT_P))
        val_project = OUT_P / "ultralytics"
        val_project.mkdir(parents=True, exist_ok=True)
        metrics = model.val(
            data=str(TEST_YAML),
            split="test",
            imgsz=IMAGE_SIZE,
            batch=1,
            device=device,
            workers=0,
            plots=True,
            project=str(val_project),
            name="v9_1_official_test",
            exist_ok=True,
            verbose=True,
            conf=OFFICIAL_CONF,
            iou=OFFICIAL_IOU,
            max_det=300,
            save_json=False,
        )
        official = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(CHECKPOINT_P),
            "dataset_yaml": str(TEST_YAML),
            "split": "test",
            "test_images": len(test_images),
            "official_conf": OFFICIAL_CONF,
            "official_nms_iou": OFFICIAL_IOU,
            "image_size": IMAGE_SIZE,
            "metrics": extract_official_metrics(metrics),
            "ultralytics_save_dir": str(val_project / "v9_1_official_test"),
        }
        write_json_atomic(OFFICIAL_JSON, official)
        log("Official test metrics saved:", OFFICIAL_JSON)

        # Free validation objects before loading the diagnostic model.
        del metrics
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log("Released official-evaluation model/metrics memory.")

    # ------------------- FIXED-THRESHOLD DIAGNOSTIC INFERENCE -------------------
    log("\n[3/5] Running fixed-threshold diagnostic predictions (not mAP)...")
    model = YOLO(str(CHECKPOINT_P))

    if DIAGNOSTIC_CHECKPOINT.is_file():
        checkpoint_data = json.loads(DIAGNOSTIC_CHECKPOINT.read_text(encoding="utf-8"))
        image_rows = checkpoint_data.get("image_rows", [])
        completed = {r["image"] for r in image_rows}
        log("Resuming image diagnostics:", len(completed), "/", len(test_images), "already complete")
    else:
        image_rows = []
        completed = set()

    remaining_images = [p for p in test_images if p.name not in completed]
    sample_rng = random.Random(SEED)
    random_sample_names = set(
        p.name for p in sample_rng.sample(
            test_images, min(RANDOM_VISUAL_SAMPLES, len(test_images))
        )
    )
    sample_manifest_rows = []

    if remaining_images:
        # Critical RAM fix:
        # - Keep the file list on disk, but send only one image through inference at a time.
        # - batch=1 and workers=0 prevent dataloader prefetch/multiprocessing RAM spikes.
        # - stream=True avoids collecting all Results in memory.
        # - Explicitly delete per-image tensors/results and periodically collect garbage.
        predictions = model.predict(
            source=[str(p) for p in remaining_images],
            imgsz=IMAGE_SIZE,
            conf=DIAGNOSTIC_CONF,
            iou=0.70,
            device=device,
            batch=DIAGNOSTIC_BATCH_SIZE,
            workers=0,
            stream=True,
            verbose=False,
            save=False,
            max_det=100,
            half=(device == "0"),
        )

        try:
            for idx, result in enumerate(predictions, 1):
                image_name = Path(result.path).name
                image_path = LOCAL_ROOT_P / "images" / "test" / image_name
                label_path = LOCAL_ROOT_P / "labels" / "test" / (Path(image_name).stem + ".txt")
                if not image_path.is_file() or not label_path.is_file():
                    raise FileNotFoundError(f"Diagnostic image/label pair missing for {image_name}")

                with Image.open(image_path) as im:
                    width, height = im.size
                gt_by_class = read_ground_truth(label_path, width, height)

                if result.boxes is not None and len(result.boxes) > 0:
                    pred_boxes = result.boxes.xyxy.detach().cpu().numpy().tolist()
                    pred_classes = result.boxes.cls.detach().cpu().numpy().astype(int).tolist()
                    pred_conf = result.boxes.conf.detach().cpu().numpy().tolist()
                else:
                    pred_boxes, pred_classes, pred_conf = [], [], []

                class_counts = fixed_threshold_counts(
                    gt_by_class, pred_boxes, pred_classes, pred_conf
                )
                row = {
                    "image": image_name,
                    "video_group": group_by_name.get(image_name, "UNKNOWN"),
                    "person_gt": class_counts[0]["gt"],
                    "person_pred": class_counts[0]["pred"],
                    "person_tp": class_counts[0]["tp"],
                    "person_fp": class_counts[0]["fp"],
                    "person_fn": class_counts[0]["fn"],
                    "face_gt": class_counts[1]["gt"],
                    "face_pred": class_counts[1]["pred"],
                    "face_tp": class_counts[1]["tp"],
                    "face_fp": class_counts[1]["fp"],
                    "face_fn": class_counts[1]["fn"],
                }
                all_tp = class_counts[0]["tp"] + class_counts[1]["tp"]
                all_fp = class_counts[0]["fp"] + class_counts[1]["fp"]
                all_fn = class_counts[0]["fn"] + class_counts[1]["fn"]
                row["overall_tp"] = all_tp
                row["overall_fp"] = all_fp
                row["overall_fn"] = all_fn
                row["has_error"] = bool(all_fp or all_fn)
                image_rows.append(row)

                # Save a bounded number of error examples and deterministic random samples.
                should_save = (
                    image_name in random_sample_names
                    or (
                        row["has_error"]
                        and len(list(VISUAL_DIR.glob("*"))) < MAX_VISUAL_EXAMPLES
                    )
                )
                sample_path = VISUAL_DIR / image_name
                if should_save and not sample_path.is_file():
                    draw_annotated_sample(image_path, label_path, result, sample_path)

                # Checkpoint every 5 images. At most 4 images may need reprocessing
                # after a runtime interruption, while avoiding 607 full JSON rewrites.
                if len(image_rows) % 5 == 0:
                    write_json_atomic(DIAGNOSTIC_CHECKPOINT, {
                        "updated_utc": datetime.now(timezone.utc).isoformat(),
                        "completed_images": len(image_rows),
                        "total_images": len(test_images),
                        "image_rows": image_rows,
                    })

                if len(image_rows) % 25 == 0 or len(image_rows) == len(test_images):
                    log(
                        f"  RAM-safe diagnostic inference: {len(image_rows)}/{len(test_images)} "
                        f"test images processed"
                    )

                # Release references to this image's tensors/arrays immediately.
                del result, pred_boxes, pred_classes, pred_conf
                del class_counts, gt_by_class, row
                if len(image_rows) % 10 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        finally:
            # Close the generator so its loader and current batch are released.
            try:
                predictions.close()
            except Exception:
                pass
            del predictions
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Always write the final checkpoint, including when fewer than five images remain.
        write_json_atomic(DIAGNOSTIC_CHECKPOINT, {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "completed_images": len(image_rows),
            "total_images": len(test_images),
            "image_rows": image_rows,
        })

    # Rebuild sample manifest from all existing annotated examples.
    sample_files = sorted(VISUAL_DIR.glob("*"))
    sample_files = [p for p in sample_files if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not sample_files:
        # In case diagnostics resumed after checkpoint but visual files are absent,
        # create a small prediction-only sample pass for deterministic examples.
        log("No visual examples found; generating a small deterministic preview set.")
        preview_model = YOLO(str(CHECKPOINT_P))
        preview_names = sorted(random_sample_names)
        for name in preview_names:
            ip = LOCAL_ROOT_P / "images" / "test" / name
            lp = LOCAL_ROOT_P / "labels" / "test" / (Path(name).stem + ".txt")
            sp = VISUAL_DIR / name
            one_result = preview_model.predict(
                source=str(ip),
                imgsz=IMAGE_SIZE,
                conf=DIAGNOSTIC_CONF,
                iou=0.70,
                device=device,
                batch=1,
                workers=0,
                verbose=False,
                save=False,
                max_det=100,
                half=(device == "0"),
            )[0]
            draw_annotated_sample(ip, lp, one_result, sp)
            sample_files.append(sp)
            del one_result
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del preview_model
        gc.collect()

    # Verify that the diagnostic pass covered every held-out image exactly once.
    image_names = [r["image"] for r in image_rows]
    if len(image_names) != len(test_images) or len(set(image_names)) != len(test_images):
        raise RuntimeError(
            "Per-image diagnostic coverage is incomplete or duplicated: "
            f"{len(image_names)} rows for {len(test_images)} test images."
        )
    unknown_groups = sorted({
        r["video_group"] for r in image_rows
        if r["video_group"] == "UNKNOWN"
    })
    if unknown_groups:
        raise RuntimeError("Some test images could not be mapped to video groups.")

    # Save all final tabular diagnostics.
    image_rows = sorted(image_rows, key=lambda r: r["image"])
    write_csv_atomic(
        IMAGE_CSV, image_rows,
        [
            "image", "video_group",
            "person_gt", "person_pred", "person_tp", "person_fp", "person_fn",
            "face_gt", "face_pred", "face_tp", "face_fp", "face_fn",
            "overall_tp", "overall_fp", "overall_fn", "has_error",
        ]
    )

    video_rows = aggregate_rows(image_rows, group_by_name)
    write_csv_atomic(
        VIDEO_CSV, video_rows,
        [
            "video_group", "images",
            "person_gt", "person_pred", "person_tp", "person_fp", "person_fn",
            "person_precision", "person_recall", "person_f1",
            "face_gt", "face_pred", "face_tp", "face_fp", "face_fn",
            "face_precision", "face_recall", "face_f1",
            "overall_tp", "overall_fp", "overall_fn",
            "overall_precision", "overall_recall", "overall_f1",
        ]
    )

    per_class_rows = official["metrics"]["per_class"]
    write_csv_atomic(
        CLASS_CSV, per_class_rows,
        ["class_id", "class_name", "precision", "recall", "mAP50", "mAP50_95"]
    )

    sample_rows = []
    for p in sample_files[:MAX_VISUAL_EXAMPLES]:
        name = p.name
        matching = next((r for r in image_rows if r["image"] == name), {})
        sample_rows.append({
            "image": name,
            "video_group": group_by_name.get(name, "UNKNOWN"),
            "has_error": matching.get("has_error", ""),
            "overall_fp": matching.get("overall_fp", ""),
            "overall_fn": matching.get("overall_fn", ""),
            "saved_image": str(p),
        })
    write_csv_atomic(
        SAMPLE_CSV, sample_rows,
        ["image", "video_group", "has_error", "overall_fp", "overall_fn", "saved_image"]
    )

    make_contact_sheet(sample_files[:MAX_VISUAL_EXAMPLES], CONTACT_SHEET)

    # Aggregate fixed-threshold diagnostics across all test images.
    fixed_totals = {}
    for cid, name in CLASS_NAMES.items():
        tp = sum(int(r[f"{name}_tp"]) for r in image_rows)
        fp = sum(int(r[f"{name}_fp"]) for r in image_rows)
        fn = sum(int(r[f"{name}_fn"]) for r in image_rows)
        p, r, f1 = safe_prf(tp, fp, fn)
        fixed_totals[name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision_at_conf_0_25_iou_0_50": p,
            "recall_at_conf_0_25_iou_0_50": r,
            "f1_at_conf_0_25_iou_0_50": f1,
        }

    test_overall = official["metrics"]["overall"]
    validation_gap = {}
    for metric_name, test_value in test_overall.items():
        val_value = V9_VALIDATION_REFERENCE["overall"].get(metric_name)
        if test_value is not None and val_value is not None:
            validation_gap[metric_name] = {
                "validation": val_value,
                "test": test_value,
                "test_minus_validation": test_value - val_value,
            }

    summary = {
        "project": "PresenceIQ",
        "evaluation_version": "V9.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "training_performed": False,
        "checkpoint": str(CHECKPOINT_P),
        "checkpoint_size_bytes": CHECKPOINT_P.stat().st_size,
        "ultralytics_version": ultralytics.__version__,
        "device": "CUDA" if device == "0" else "CPU",
        "dataset_root": str(DATASET_ROOT_P),
        "test_split": {
            **counts,
            "expected_test_images_from_v9_log": EXPECTED_TEST_IMAGES,
            "v7_manifest_crosscheck": v7_groups,
        },
        "official_test_metrics": official["metrics"],
        "v9_validation_reference_from_training_log": V9_VALIDATION_REFERENCE,
        "test_minus_validation_gap": validation_gap,
        "official_test_settings": {
            "split": "test",
            "imgsz": IMAGE_SIZE,
            "batch": 1,
            "workers": 0,
            "conf": OFFICIAL_CONF,
            "nms_iou": OFFICIAL_IOU,
            "note": "Ultralytics official mAP evaluation; run once and cached."
        },
        "fixed_threshold_diagnostics": {
            "confidence_threshold": DIAGNOSTIC_CONF,
            "matching_iou_threshold": MATCH_IOU,
            "batch": DIAGNOSTIC_BATCH_SIZE,
            "workers": 0,
            "note": "Separate operating-point TP/FP/FN diagnostics; not mAP. One-image streaming with explicit memory cleanup.",
            "per_class": fixed_totals,
        },
        "per_video_groups": video_rows,
        "outputs": {
            "official_metrics_json": str(OFFICIAL_JSON),
            "per_class_csv": str(CLASS_CSV),
            "per_video_csv": str(VIDEO_CSV),
            "per_image_csv": str(IMAGE_CSV),
            "visual_examples": str(VISUAL_DIR),
            "contact_sheet": str(CONTACT_SHEET),
            "ultralytics_plots": official.get("ultralytics_save_dir"),
        },
        "elapsed_seconds": round(time.time() - started, 2),
        "warnings": [
            "Only three held-out video groups are available; per-video estimates have high uncertainty.",
            "The test split contains no background-only images according to the V9.1 local audit; empty-room false-positive performance remains unmeasured."
        ] if counts["background_images"] == 0 else [
            "Only three held-out video groups are available; per-video estimates have high uncertainty."
        ],
    }
    write_json_atomic(FINAL_SUMMARY, summary)

    log("\n" + "=" * 82)
    log("PRESENCEIQ V9.1 TEST EVALUATION COMPLETE")
    log("Official test metrics:", official["metrics"]["overall"])
    log("Per-class metrics:", official["metrics"]["per_class"])
    log("Fixed-threshold diagnostics:", fixed_totals)
    log("Per-video CSV:", VIDEO_CSV)
    log("Per-image CSV:", IMAGE_CSV)
    log("Visual examples:", VISUAL_DIR)
    log("Contact sheet:", CONTACT_SHEET)
    log("Final summary:", FINAL_SUMMARY)
    log("Training performed: NO")
    log("Drive dataset/labels modified: NO")
    log("Elapsed minutes:", round((time.time() - started) / 60, 2))
    log("=" * 82)

main()
