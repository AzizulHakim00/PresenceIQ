# =============================================================================
# PRESENCEIQ | V8.1 DATA QUALITY AUDIT + V9 YOLO11n 50-EPOCH FINE-TUNING
# ONE GOOGLE COLAB CELL | GOOGLE DRIVE | INCREMENTAL STAGING | RESUMABLE
#
# INPUTS (existing files; no re-download):
#   Part 1 prepared dataset:
#   MyDrive/PresenceIQ/AIRC_SMARTCLASS/prepared/v8_person_face_2class/
#   V8 best checkpoint:
#   MyDrive/PresenceIQ/AIRC_SMARTCLASS/training_runs/
#       v8_yolo11n_personface/yolo11n_personface_1ep_seed42/weights/best.pt
#   Original video-level split manifest from V7.
#
# V8.1:
#   - audits every image and YOLO label in train/val/test
#   - detects exact duplicate annotation rows
#   - validates class IDs and normalized bounding boxes
#   - checks empty-label/background images and missing/orphan labels
#   - checks whole-video group separation when manifest columns permit
#   - removes only exact duplicate rows from the LOCAL staging copy
#   - NEVER edits the prepared Drive source dataset
#
# V9:
#   - starts from V8 best.pt with a NEW optimizer (resume=False)
#   - trains up to 50 epochs with patience=12
#   - saves last/best checkpoints and periodic checkpoints to Drive
#   - resumes from V9 last.pt if the Colab runtime is interrupted
#   - validates on VAL only; TEST IS NOT EVALUATED
#
# IMPORTANT:
#   - Set Colab Runtime -> Change runtime type -> T4 GPU (or another CUDA GPU).
#   - Expected runtime can be roughly 1-2 hours on a T4; actual time varies.
#   - The code is designed to be rerun safely. Do not delete V8 outputs.
# =============================================================================

# ------------------------------- USER SETTINGS --------------------------------
DRIVE_ROOT = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS"
)
SOURCE_DATASET = (
    DRIVE_ROOT + "/prepared/v8_person_face_2class"
)
V7_SPLIT_MANIFEST = (
    DRIVE_ROOT + "/reports/part1_preparation_v7/"
    "video_grouped_split_manifest.csv"
)
V8_BEST = (
    DRIVE_ROOT + "/training_runs/v8_yolo11n_personface/"
    "yolo11n_personface_1ep_seed42/weights/best.pt"
)

# Reuse the exact V8 local staging path so a resumed checkpoint sees the
# same data.yaml path that was used when V9 began.
LOCAL_DATASET = "/content/presenceiq_v8_person_face"

AUDIT_DIR = DRIVE_ROOT + "/reports/v8_1_quality_audit"
V9_PROJECT = DRIVE_ROOT + "/training_runs/v9_yolo11n_personface"
V9_RUN_NAME = "yolo11n_personface_50ep_seed42"
V9_RUN_DIR = V9_PROJECT + "/" + V9_RUN_NAME
V9_COMPLETE_MARKER = V9_RUN_DIR + "/PRESENCEIQ_V9_COMPLETE.json"
V9_BEST_VAL_DIR_NAME = "v9_best_validation"

# Training settings. Keep 640/batch 8 for comparability with V8.
TRAIN_EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 8
PATIENCE = 12
SEED = 42
WORKERS = 2
SAVE_PERIOD = 5

# If you know the prepared Drive data has changed, set True to recopy all files.
FORCE_RESTAGE = False

# Only the reviewed two-class dataset is used for this baseline.
CLASS_NAMES = {0: "person", 1: "face"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ------------------------------- IMPORTS ---------------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import os, sys, csv, json, math, time, shutil, subprocess, importlib.metadata
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

try:
    from PIL import Image
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pillow"])
    from PIL import Image

import torch

# ------------------------------- HELPERS ---------------------------------------
def log(*args):
    print(*args, flush=True)

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def write_json(path, obj):
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def write_csv(path, rows, fields):
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def copy_incremental(src_root, dst_root, extensions=None):
    src_root, dst_root = Path(src_root), Path(dst_root)
    copied, reused = 0, 0
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source folder missing: {src_root}")
    for src in src_root.rglob("*"):
        if not src.is_file():
            continue
        if extensions is not None and src.suffix.lower() not in extensions:
            continue
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        ensure_dir(dst.parent)
        same = (
            dst.is_file()
            and dst.stat().st_size == src.stat().st_size
            and dst.stat().st_mtime_ns == src.stat().st_mtime_ns
        )
        if same and not FORCE_RESTAGE:
            reused += 1
        else:
            shutil.copy2(src, dst)
            copied += 1
    return copied, reused

def parse_yolo_label_file(label_path, split, image_name):
    """
    Parse YOLO detection rows: class cx cy width height.
    Only exact duplicate rows are removed from LOCAL staging.
    No approximate/overlapping boxes are removed.
    """
    raw_text = Path(label_path).read_text(encoding="utf-8-sig", errors="replace")
    lines = raw_text.splitlines()
    seen = {}
    kept_lines = []
    class_counts = Counter()
    duplicates = []
    malformed = []
    invalid = []
    raw_box_count = 0

    for line_no, original in enumerate(lines, start=1):
        line = original.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            malformed.append({
                "split": split, "image": image_name,
                "label_file": str(label_path), "line_no": line_no,
                "line": original, "reason": "expected exactly 5 fields"
            })
            continue
        try:
            class_value = float(parts[0])
            class_id = int(class_value)
            cx, cy, bw, bh = map(float, parts[1:])
        except Exception:
            malformed.append({
                "split": split, "image": image_name,
                "label_file": str(label_path), "line_no": line_no,
                "line": original, "reason": "non-numeric field"
            })
            continue

        raw_box_count += 1
        if class_value != class_id:
            invalid.append({
                "split": split, "image": image_name, "line_no": line_no,
                "class_id": parts[0], "reason": "class ID is not an integer"
            })
            continue
        if class_id not in CLASS_NAMES:
            invalid.append({
                "split": split, "image": image_name, "line_no": line_no,
                "class_id": class_id, "reason": "class ID outside {0,1}"
            })
            continue
        if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            invalid.append({
                "split": split, "image": image_name, "line_no": line_no,
                "class_id": class_id, "reason": "non-finite coordinate"
            })
            continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            invalid.append({
                "split": split, "image": image_name, "line_no": line_no,
                "class_id": class_id, "reason": "normalized coordinate/size out of range"
            })
            continue
        if (
            cx - bw / 2 < -1e-6 or cy - bh / 2 < -1e-6
            or cx + bw / 2 > 1.000001 or cy + bh / 2 > 1.000001
        ):
            invalid.append({
                "split": split, "image": image_name, "line_no": line_no,
                "class_id": class_id, "reason": "bounding box extends outside image"
            })
            continue

        # Canonical numeric key catches textual formatting variants of the same
        # exact box, while preserving different classes and genuinely different boxes.
        key = (
            class_id, round(cx, 10), round(cy, 10),
            round(bw, 10), round(bh, 10)
        )
        if key in seen:
            duplicates.append({
                "split": split,
                "image": image_name,
                "label_file": str(label_path),
                "class_id": class_id,
                "duplicate_line_no": line_no,
                "first_line_no": seen[key],
                "box": " ".join(parts)
            })
            continue

        seen[key] = line_no
        kept_lines.append(" ".join(parts))
        class_counts[class_id] += 1

    return {
        "raw_box_count": raw_box_count,
        "kept_box_count": len(kept_lines),
        "class_counts": class_counts,
        "kept_lines": kept_lines,
        "duplicates": duplicates,
        "malformed": malformed,
        "invalid": invalid,
    }


def valid_dataset_root(root):
    """A usable two-class YOLO dataset must contain all six split folders."""
    root = Path(root)
    required = [
        root / "images" / split for split in ("train", "val", "test")
    ] + [
        root / "labels" / split for split in ("train", "val", "test")
    ]
    if not all(p.is_dir() for p in required):
        return False
    # Require at least one image and one label file per split.
    for split in ("train", "val", "test"):
        image_count = sum(
            1 for p in (root / "images" / split).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        label_count = sum(
            1 for p in (root / "labels" / split).iterdir()
            if p.is_file() and p.suffix.lower() == ".txt"
        )
        if image_count == 0 or label_count == 0:
            return False
    return True


def resolve_dataset_root():
    """
    Resolve the dataset in this order:
      1) canonical Drive V8 output
      2) existing V8 local Colab staging folder
      3) another valid data.yaml dataset folder under PresenceIQ
    """
    candidates = [
        Path(SOURCE_DATASET),
        Path(LOCAL_DATASET),
    ]
    seen = set()

    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            if valid_dataset_root(candidate):
                return candidate, "direct_candidate"

    search_roots = [
        Path(DRIVE_ROOT) / "prepared",
        Path(DRIVE_ROOT),
    ]
    skip_dirs = {
        "downloads", "training_runs", "images", "labels",
        "visual_samples", "debug", "__pycache__"
    }

    for search_root in search_roots:
        if not search_root.is_dir():
            continue
        for current, dirs, files in os.walk(search_root):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            if "data.yaml" not in files:
                continue
            candidate = Path(current)
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if valid_dataset_root(candidate):
                return candidate, "discovered_data_yaml"

    return None, "not_found"


def resolve_v8_checkpoint():
    """Find the exact V8 baseline checkpoint, without selecting a V9 checkpoint."""
    exact = Path(V8_BEST)
    if exact.is_file():
        return exact

    v8_root = (
        Path(DRIVE_ROOT) / "training_runs" / "v8_yolo11n_personface"
    )
    if v8_root.is_dir():
        candidates = sorted(
            v8_root.rglob("best.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        if candidates:
            return candidates[0]
    return None


def find_manifest_columns(fieldnames):
    norm = {
        str(name).strip().lower().replace(" ", "_").replace("-", "_"): name
        for name in (fieldnames or [])
    }
    split_col = None
    group_col = None

    for candidate in ("split", "dataset_split", "subset", "partition"):
        if candidate in norm:
            split_col = norm[candidate]
            break
    if split_col is None:
        for key, original in norm.items():
            if "split" in key or "partition" in key:
                split_col = original
                break

    for candidate in (
        "clip_group", "video_group", "group_id", "clip_id",
        "video_id", "clip", "video"
    ):
        if candidate in norm:
            group_col = norm[candidate]
            break
    if group_col is None:
        for key, original in norm.items():
            if (
                ("group" in key or "clip" in key or "video" in key)
                and "path" not in key and "file" not in key
            ):
                group_col = original
                break
    return split_col, group_col

def audit_video_groups(manifest_path):
    result = {
        "manifest": str(manifest_path),
        "exists": Path(manifest_path).is_file(),
        "status": "not_checked",
        "groups": 0,
        "group_counts_by_split": {},
        "conflicts": {},
        "columns": [],
    }
    if not result["exists"]:
        result["status"] = "manifest_missing"
        return result

    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        result["columns"] = fields
        split_col, group_col = find_manifest_columns(fields)
        if not split_col or not group_col:
            result["status"] = "columns_not_recognized"
            result["split_column"] = split_col
            result["group_column"] = group_col
            return result

        group_to_splits = defaultdict(set)
        for row in reader:
            split = str(row.get(split_col, "")).strip().lower()
            group = str(row.get(group_col, "")).strip()
            if split in ("validation", "valid", "val"):
                split = "val"
            elif split in ("training", "train"):
                split = "train"
            elif split in ("testing", "test"):
                split = "test"
            if group and split in ("train", "val", "test"):
                group_to_splits[group].add(split)

    conflicts = {
        group: sorted(list(splits))
        for group, splits in group_to_splits.items()
        if len(splits) != 1
    }
    counts = Counter(
        next(iter(splits))
        for splits in group_to_splits.values()
        if len(splits) == 1
    )
    result.update({
        "status": "valid" if group_to_splits and not conflicts else "conflict_or_empty",
        "groups": len(group_to_splits),
        "group_counts_by_split": dict(counts),
        "conflicts": conflicts,
        "split_column": split_col,
        "group_column": group_col,
    })
    return result

# ------------------------------- PRE-FLIGHT ------------------------------------
def main():
    started = time.time()
    requested_source_root = Path(SOURCE_DATASET)
    local_root = Path(LOCAL_DATASET)
    audit_root = Path(AUDIT_DIR)
    source_root, source_resolution = resolve_dataset_root()
    v8_best = resolve_v8_checkpoint()

    log("=" * 82)
    log("PRESENCEIQ | V8.1 DATA QUALITY AUDIT + V9 YOLO11n FINE-TUNING")
    log("Requested Drive dataset:", requested_source_root)
    log("Resolved dataset source:", source_root)
    log("Dataset resolution:", source_resolution)
    log("Resolved V8 starting checkpoint:", v8_best)
    log("Local staging:", local_root)
    log("Audit reports:", audit_root)
    log("V9 run directory:", V9_RUN_DIR)
    log("=" * 82)

    if source_root is None:
        log("\\nDATASET AUTO-DISCOVERY FAILED.")
        log("Checked canonical Drive folder:", requested_source_root)
        log("Checked prior Colab staging folder:", local_root)
        log("Checked data.yaml files under:", Path(DRIVE_ROOT) / "prepared")
        log("Checked data.yaml files under:", DRIVE_ROOT)
        log("The previous V8 run log reported 4,081 prepared images, but this")
        log("current Colab runtime cannot see that prepared folder.")
        log("No dataset was modified and no training was started.")
        raise FileNotFoundError(
            "No valid person/face dataset folder found. Check the PresenceIQ "
            "Drive folder or rerun the V8 dataset preparation stage."
        )

    if v8_best is None or not v8_best.is_file():
        log("\\nV8 CHECKPOINT AUTO-DISCOVERY FAILED.")
        log("Expected baseline checkpoint:", V8_BEST)
        log("Searched under:", Path(DRIVE_ROOT) / "training_runs" / "v8_yolo11n_personface")
        log("No training was started.")
        raise FileNotFoundError(
            "V8 best.pt checkpoint not found. Restore the V8 checkpoint before V9."
        )

    # If the dataset is already in the Colab staging folder, audit it in place.
    # Otherwise copy the resolved Drive dataset to the stable local staging path.
    if Path(source_root).resolve() == local_root.resolve():
        log("Using existing local V8 staging dataset; no recopy required.")
    else:
        log("Using discovered Drive dataset; staging incrementally to Colab.")

    # -------------------------- INCREMENTAL STAGING -----------------------------
    log("\n[1/6] Incremental staging from Drive to Colab local storage...")
    stage_stats = {}
    for split in ("train", "val", "test"):
        for kind, exts in (
            ("images", IMAGE_EXTENSIONS),
            ("labels", {".txt"}),
        ):
            src = source_root / kind / split
            dst = local_root / kind / split
            if src.resolve() == dst.resolve():
                copied, reused = 0, sum(
                    1 for p in src.iterdir() if p.is_file()
                    and (p.suffix.lower() in exts)
                )
            else:
                copied, reused = copy_incremental(src, dst, exts)
            stage_stats[f"{split}_{kind}"] = {
                "copied": copied, "reused": reused
            }
            log(
                f"  {split}/{kind}: copied={copied}, reused={reused}"
            )

    # Write a deterministic local YAML. Test path is declared but never evaluated.
    ensure_dir(local_root)
    yaml_path = local_root / "data.yaml"
    yaml_text = (
        f"path: {local_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
        "  1: face\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    # -------------------------- V8.1 DATA AUDIT ----------------------------------
    log("\n[2/6] Auditing every image and label in train/val/test...")
    label_audit_rows = []
    duplicate_rows = []
    malformed_rows = []
    invalid_rows = []
    split_summary = {}
    local_label_rewrites = []

    for split in ("train", "val", "test"):
        image_dir = local_root / "images" / split
        label_dir = local_root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Missing {split} image/label directory under {local_root}"
            )

        image_paths = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        label_paths = {
            p.stem: p for p in label_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt"
        }
        image_stems = {p.stem for p in image_paths}
        orphan_labels = sorted(set(label_paths) - image_stems)

        class_instances = Counter()
        images_with_class = Counter()
        backgrounds = 0
        split_duplicates = 0
        split_invalid = 0
        split_malformed = 0
        corrupt_images = []
        missing_labels = []
        rewrite_items = []

        for idx, image_path in enumerate(image_paths, start=1):
            label_path = label_paths.get(image_path.stem)
            image_ok = True
            try:
                with Image.open(image_path) as im:
                    im.verify()
            except Exception as exc:
                image_ok = False
                corrupt_images.append({
                    "image": str(image_path), "error": repr(exc)
                })

            if label_path is None:
                missing_labels.append(str(image_path))
                continue

            parsed = parse_yolo_label_file(label_path, split, image_path.name)
            split_duplicates += len(parsed["duplicates"])
            split_invalid += len(parsed["invalid"])
            split_malformed += len(parsed["malformed"])
            duplicate_rows.extend(parsed["duplicates"])
            invalid_rows.extend(parsed["invalid"])
            malformed_rows.extend(parsed["malformed"])

            for cid, count in parsed["class_counts"].items():
                class_instances[cid] += count
                if count:
                    images_with_class[cid] += 1

            if parsed["kept_box_count"] == 0:
                backgrounds += 1

            label_audit_rows.append({
                "split": split,
                "image": image_path.name,
                "image_valid": image_ok,
                "label_file": label_path.name,
                "raw_boxes": parsed["raw_box_count"],
                "kept_boxes": parsed["kept_box_count"],
                "exact_duplicates_removed": len(parsed["duplicates"]),
                "person_boxes": parsed["class_counts"].get(0, 0),
                "face_boxes": parsed["class_counts"].get(1, 0),
                "background_empty_label": parsed["kept_box_count"] == 0,
            })

            if len(parsed["duplicates"]) > 0:
                # Deduplicate only the LOCAL copy. Source Drive annotations remain
                # untouched. No approximate boxes or overlaps are removed.
                clean_text = (
                    "\n".join(parsed["kept_lines"]) + "\n"
                    if parsed["kept_lines"] else ""
                )
                rewrite_items.append((label_path, clean_text))

            if idx % 500 == 0 or idx == len(image_paths):
                log(f"  {split}: audited {idx}/{len(image_paths)} images")

        # Apply local-only exact duplicate removal after this split has been audited.
        for label_path, clean_text in rewrite_items:
            label_path.write_text(clean_text, encoding="utf-8")
            local_label_rewrites.append(str(label_path))

        split_summary[split] = {
            "images": len(image_paths),
            "label_files": len(label_paths),
            "missing_label_files": len(missing_labels),
            "orphan_label_files": len(orphan_labels),
            "background_images": backgrounds,
            "person_instances": class_instances.get(0, 0),
            "face_instances": class_instances.get(1, 0),
            "images_with_person": images_with_class.get(0, 0),
            "images_with_face": images_with_class.get(1, 0),
            "exact_duplicate_rows": split_duplicates,
            "malformed_rows": split_malformed,
            "invalid_rows": split_invalid,
            "corrupt_images": len(corrupt_images),
            "missing_label_examples": missing_labels[:20],
            "orphan_label_examples": orphan_labels[:20],
            "corrupt_image_examples": corrupt_images[:20],
        }
        log(
            f"  {split}: images={len(image_paths)}, "
            f"backgrounds={backgrounds}, person_boxes={class_instances.get(0,0)}, "
            f"face_boxes={class_instances.get(1,0)}, "
            f"exact_duplicates={split_duplicates}"
        )

    # -------------------------- VIDEO GROUP CHECK -------------------------------
    log("\n[3/6] Checking original video-level split manifest...")
    group_audit = audit_video_groups(V7_SPLIT_MANIFEST)
    log("  Video-group audit:", group_audit["status"])
    log("  Groups:", group_audit.get("groups"))
    log("  Group counts:", group_audit.get("group_counts_by_split"))
    log("  Cross-split conflicts:", group_audit.get("conflicts"))

    # Save reports before deciding whether training can proceed.
    class_count_rows = []
    for split, stats in split_summary.items():
        class_count_rows.append({
            "split": split,
            "images": stats["images"],
            "background_images": stats["background_images"],
            "person_instances": stats["person_instances"],
            "face_instances": stats["face_instances"],
            "images_with_person": stats["images_with_person"],
            "images_with_face": stats["images_with_face"],
        })

    write_csv(
        audit_root / "v8_1_per_image_label_audit.csv",
        label_audit_rows,
        [
            "split", "image", "image_valid", "label_file", "raw_boxes",
            "kept_boxes", "exact_duplicates_removed", "person_boxes",
            "face_boxes", "background_empty_label"
        ]
    )
    write_csv(
        audit_root / "v8_1_exact_duplicate_annotations.csv",
        duplicate_rows,
        [
            "split", "image", "label_file", "class_id",
            "duplicate_line_no", "first_line_no", "box"
        ]
    )
    write_csv(
        audit_root / "v8_1_malformed_annotations.csv",
        malformed_rows,
        ["split", "image", "label_file", "line_no", "line", "reason"]
    )
    write_csv(
        audit_root / "v8_1_invalid_annotations.csv",
        invalid_rows,
        ["split", "image", "line_no", "class_id", "reason"]
    )
    write_csv(
        audit_root / "v8_1_split_class_counts.csv",
        class_count_rows,
        [
            "split", "images", "background_images", "person_instances",
            "face_instances", "images_with_person", "images_with_face"
        ]
    )
    write_json(audit_root / "v8_1_video_group_integrity.json", group_audit)

    total_images = sum(x["images"] for x in split_summary.values())
    total_missing = sum(x["missing_label_files"] for x in split_summary.values())
    total_orphan = sum(x["orphan_label_files"] for x in split_summary.values())
    total_corrupt = sum(x["corrupt_images"] for x in split_summary.values())
    total_backgrounds = sum(x["background_images"] for x in split_summary.values())
    total_person = sum(x["person_instances"] for x in split_summary.values())
    total_face = sum(x["face_instances"] for x in split_summary.values())
    total_duplicates = len(duplicate_rows)
    total_malformed = len(malformed_rows)
    total_invalid = len(invalid_rows)

    # A valid audit requires paired images/labels, decodable images, valid rows,
    # and no cross-video split leakage when the manifest can be parsed.
    group_check_failed = (
        group_audit["status"] == "conflict_or_empty"
        or bool(group_audit.get("conflicts"))
    )
    audit_pass = (
        total_images > 0
        and total_missing == 0
        and total_orphan == 0
        and total_corrupt == 0
        and total_malformed == 0
        and total_invalid == 0
        and not group_check_failed
    )

    audit_summary = {
        "version": "V8.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(source_root),
        "dataset_resolution": source_resolution,
        "local_training_copy": str(local_root),
        "class_names": CLASS_NAMES,
        "total_images": total_images,
        "split_summary": split_summary,
        "totals": {
            "person_instances": total_person,
            "face_instances": total_face,
            "background_images": total_backgrounds,
            "exact_duplicate_rows_found_and_removed_from_local_copy": total_duplicates,
            "malformed_rows": total_malformed,
            "invalid_rows": total_invalid,
            "missing_label_files": total_missing,
            "orphan_label_files": total_orphan,
            "corrupt_images": total_corrupt,
            "local_label_files_rewritten": len(local_label_rewrites),
        },
        "video_group_integrity": group_audit,
        "audit_pass": audit_pass,
        "source_drive_labels_modified": False,
        "duplicate_policy": (
            "Only exact same-class, same-coordinate duplicate rows were removed "
            "from the local Colab training copy. The original Drive dataset was "
            "not modified. Approximate overlaps were retained."
        ),
        "test_policy": "Test split was audited for file/label quality only; no model metrics or predictions were computed on test.",
    }
    write_json(audit_root / "v8_1_dataset_quality_summary.json", audit_summary)

    log("\n" + "=" * 82)
    log("V8.1 DATA QUALITY AUDIT SUMMARY")
    log("Total images:", total_images)
    log("Split counts:", {k: v["images"] for k, v in split_summary.items()})
    log("Person boxes:", total_person)
    log("Face boxes:", total_face)
    log("Background images:", total_backgrounds)
    log("Exact duplicate rows removed from LOCAL copy:", total_duplicates)
    log("Malformed rows:", total_malformed)
    log("Invalid rows:", total_invalid)
    log("Missing label files:", total_missing)
    log("Orphan label files:", total_orphan)
    log("Corrupt images:", total_corrupt)
    log("Video group integrity:", group_audit["status"])
    log("V8.1 AUDIT PASS:", audit_pass)
    log("Audit reports:", audit_root)
    log("=" * 82)

    if not audit_pass:
        raise RuntimeError(
            "V8.1 audit did not pass. Training stopped safely. "
            "Review the CSV/JSON reports in " + str(audit_root)
        )

    # Rebuild local label caches so Ultralytics scans the deduplicated local copy.
    for split in ("train", "val", "test"):
        cache_path = local_root / "labels" / f"{split}.cache"
        if cache_path.exists():
            cache_path.unlink()

    # -------------------------- GPU / LIBRARY CHECK ------------------------------
    log("\n[4/6] Checking GPU and Ultralytics version...")
    if not torch.cuda.is_available():
        log("CUDA GPU not available. V8.1 audit is complete; V9 training skipped.")
        log("In Colab select Runtime > Change runtime type > T4 GPU, then rerun.")
        return

    log("GPU:", torch.cuda.get_device_name(0))

    required_ultralytics = "8.4.212"
    try:
        installed_version = importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        installed_version = None

    if installed_version != required_ultralytics:
        log(
            f"Installing ultralytics=={required_ultralytics} "
            f"(current={installed_version}) for V8 compatibility..."
        )
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            f"ultralytics=={required_ultralytics}"
        ])

    from ultralytics import YOLO
    import ultralytics
    log("Ultralytics version:", ultralytics.__version__)

    # -------------------------- V9 TRAINING / RESUME -----------------------------
    log("\n[5/6] V9 training: up to 50 epochs, early stopping patience=12...")
    ensure_dir(V9_PROJECT)
    run_dir = Path(V9_RUN_DIR)
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    complete_marker = Path(V9_COMPLETE_MARKER)

    training_action = "skipped_existing_complete"
    if complete_marker.is_file() and best_pt.is_file():
        log("Completed V9 marker and best.pt found. Training will not repeat.")
        training_action = "reused_completed_run"

    elif last_pt.is_file():
        # An interrupted Ultralytics checkpoint retains optimizer state.
        # A normally completed checkpoint is stripped of optimizer state.
        try:
            checkpoint = torch.load(
                str(last_pt), map_location="cpu", weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(str(last_pt), map_location="cpu")
        optimizer_state = (
            checkpoint.get("optimizer")
            if isinstance(checkpoint, dict) else None
        )

        if optimizer_state is not None:
            log("Interrupted V9 checkpoint found. Resuming optimizer/state...")
            model = YOLO(str(last_pt))
            model.train(resume=True)
            training_action = "resumed_from_v9_last_pt"
        else:
            log(
                "last.pt has no optimizer state; this normally indicates that "
                "Ultralytics completed and stripped the checkpoint."
            )
            if not best_pt.is_file():
                raise RuntimeError(
                    "V9 last.pt is stripped but best.pt is missing. "
                    "Do not overwrite this run; inspect the run directory."
                )
            training_action = "detected_completed_checkpoint"
    else:
        log("Starting V9 from V8 best.pt with a NEW optimizer.")
        log("resume=False: V8 optimizer state is not resumed.")
        model = YOLO(str(v8_best))
        model.train(
            data=str(yaml_path),
            epochs=TRAIN_EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,
            device=0,
            workers=WORKERS,
            seed=SEED,
            deterministic=True,
            pretrained=True,
            resume=False,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            warmup_epochs=2.0,
            cos_lr=True,
            patience=PATIENCE,
            close_mosaic=10,
            mosaic=1.0,
            mixup=0.0,
            fliplr=0.5,
            cache=False,
            amp=True,
            plots=True,
            save=True,
            save_period=SAVE_PERIOD,
            val=True,
            project=V9_PROJECT,
            name=V9_RUN_NAME,
            exist_ok=True,
            verbose=True,
        )
        training_action = "trained_from_v8_best_with_fresh_optimizer"

    if not best_pt.is_file():
        # If the run was resumed, Ultralytics normally writes best.pt.
        # Use last.pt only as a fallback for a completed run with no best file.
        if last_pt.is_file():
            log("WARNING: best.pt absent; using last.pt for validation.")
            best_pt = last_pt
        else:
            raise FileNotFoundError(
                "V9 training ended without best.pt or last.pt. "
                "Inspect the Colab traceback and run directory."
            )

    # Mark completed only after train() returned or a stripped completed
    # checkpoint was detected.
    write_json(complete_marker, {
        "status": "completed_or_checkpoint_completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "training_action": training_action,
        "best_checkpoint": str(best_pt),
        "last_checkpoint": str(last_pt),
        "epochs_requested": TRAIN_EPOCHS,
        "patience": PATIENCE,
        "initial_weights": str(v8_best),
        "fresh_optimizer": True,
    })

    # -------------------------- FINAL VALIDATION ONLY -----------------------------
    log("\n[6/6] Evaluating V9 best checkpoint on VALIDATION split only...")
    val_model = YOLO(str(best_pt))
    val_metrics = val_model.val(
        data=str(yaml_path),
        split="val",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=0,
        workers=WORKERS,
        plots=True,
        project=V9_PROJECT,
        name=V9_BEST_VAL_DIR_NAME,
        exist_ok=True,
        verbose=True,
    )

    box_metrics = getattr(val_metrics, "box", None)

    def safe_float(value):
        try:
            return float(value)
        except Exception:
            return None

    def safe_list(value):
        try:
            return [float(x) for x in value]
        except Exception:
            return []

    overall = {}
    per_class_rows = []
    if box_metrics is not None:
        overall = {
            "precision_mean": safe_float(getattr(box_metrics, "mp", None)),
            "recall_mean": safe_float(getattr(box_metrics, "mr", None)),
            "mAP50": safe_float(getattr(box_metrics, "map50", None)),
            "mAP50_95": safe_float(getattr(box_metrics, "map", None)),
        }
        p_values = safe_list(getattr(box_metrics, "p", []))
        r_values = safe_list(getattr(box_metrics, "r", []))
        ap50_values = safe_list(getattr(box_metrics, "ap50", []))
        maps_values = safe_list(getattr(box_metrics, "maps", []))

        for cid, class_name in CLASS_NAMES.items():
            per_class_rows.append({
                "class_id": cid,
                "class_name": class_name,
                "precision": p_values[cid] if cid < len(p_values) else None,
                "recall": r_values[cid] if cid < len(r_values) else None,
                "mAP50": ap50_values[cid] if cid < len(ap50_values) else None,
                "mAP50_95": maps_values[cid] if cid < len(maps_values) else None,
            })

    write_csv(
        Path(V9_PROJECT) / "v9_per_class_validation_metrics.csv",
        per_class_rows,
        ["class_id", "class_name", "precision", "recall", "mAP50", "mAP50_95"]
    )

    results_csv = run_dir / "results.csv"
    result_rows = 0
    final_epoch = None
    if results_csv.is_file():
        with results_csv.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
            result_rows = len(rows)
            if rows:
                final_epoch = rows[-1].get("epoch")

    v9_summary = {
        "version": "V9",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_action": training_action,
        "initial_checkpoint": str(v8_best),
        "best_checkpoint": str(best_pt),
        "last_checkpoint": str(last_pt),
        "dataset_yaml": str(yaml_path),
        "dataset_audit_summary": str(audit_root / "v8_1_dataset_quality_summary.json"),
        "requested_epochs": TRAIN_EPOCHS,
        "patience": PATIENCE,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(0),
        "ultralytics_version": ultralytics.__version__,
        "training_results_rows": result_rows,
        "last_results_csv_epoch": final_epoch,
        "validation_metrics": overall,
        "per_class_validation_metrics": per_class_rows,
        "test_evaluated": False,
        "test_policy": "Held-out test videos were not evaluated or used for model selection.",
    }
    write_json(Path(V9_PROJECT) / "v9_run_summary.json", v9_summary)

    log("\n" + "=" * 82)
    log("PRESENCEIQ V9 COMPLETE")
    log("Training action:", training_action)
    log("Best checkpoint:", best_pt)
    log("Last checkpoint:", last_pt)
    log("Training results CSV:", results_csv)
    log("Validation metrics:", overall)
    log("Per-class metrics:", per_class_rows)
    log("Run summary:", Path(V9_PROJECT) / "v9_run_summary.json")
    log("V8.1 audit reports:", audit_root)
    log("TEST EVALUATION: NOT PERFORMED")
    log("Elapsed minutes:", round((time.time() - started) / 60, 2))
    log("=" * 82)

main()
