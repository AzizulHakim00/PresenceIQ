# =============================================================================
# PRESENCEIQ | V8 | PERSON + FACE YOLO11n BASELINE
# SINGLE GOOGLE COLAB CELL | DRIVE MOUNT | SAFE VIDEO SPLIT | RESUMABLE PREP
# =============================================================================
# INPUTS ALREADY IN DRIVE:
#   AIRC_SMARTCLASS/downloads/part1/part1.zip
#   AIRC_SMARTCLASS/reports/part1_preparation_v7/video_grouped_split_manifest.csv
#
# WHAT IT DOES:
#   1. Validate the 17-video split and 4,081 matched image/label pairs.
#   2. Prepare two-class (person=0, face=1) YOLO files from the existing ZIP.
#   3. Exclude eight unmatched frames; keep them in an audit CSV.
#   4. Resume Drive dataset preparation by skipping verified existing files.
#   5. Stage prepared frames in Colab's local disk for faster GPU training.
#   6. Run an INITIAL 1-epoch YOLO11n baseline when a GPU is available.
#   7. Save checkpoints, validation metrics, manifests and a summary to Drive.
#
# NO ZIP DOWNLOAD, NO VIDEO EXTRACTION, NO FACE IDENTIFICATION.
# VAL is used for model evaluation; TEST stays held out by default.
# =============================================================================

# ------------------------------ EDIT SETTINGS ---------------------------------
TASK_MODE = "person_face_2class"  # Current baseline; DO NOT change without new review
RUN_TRAINING = True               # False = prepare data only
TRAIN_EPOCHS = 1                 # Initial feasibility run; increase in a NEW run later
IMAGE_SIZE = 640
BATCH_SIZE = 8
WORKERS = 2
SEED = 42
COPY_TO_LOCAL_FOR_TRAINING = True
RUN_VALIDATION_AFTER_TRAIN = True
EVALUATE_TEST = False            # Keep untouched for final evaluation
STRICT_EXPECTED_COUNTS = True
EXPECTED_TOTAL_IMAGES = 4089
EXPECTED_MATCHED_IMAGES = 4081
EXPECTED_VIDEO_GROUPS = 17
EXPECTED_SPLIT_IMAGES = {"train": 2833, "val": 641, "test": 607}
PRINT_EVERY = 250

# Correct numeric mapping established through V7.1 class-specific visual review.
ALL_SIX_CLASS_NAMES = {
    0: "person", 1: "face", 2: "status",
    3: "mode", 4: "fan_lv", 5: "temp",
}
# This first baseline deliberately uses only IDs 0 and 1.
SELECTED_CLASSES = {0: "person", 1: "face"}

# ------------------------------ DRIVE + IMPORTS -------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from datetime import datetime, timezone
import os, sys, csv, json, math, hashlib, shutil, zipfile, traceback, time, random

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
SOURCE_ZIP = ROOT / "downloads/part1/part1.zip"
V7_MANIFEST = ROOT / "reports/part1_preparation_v7/video_grouped_split_manifest.csv"
PREPARED = ROOT / "prepared/v8_person_face_2class"
TRAIN_RUNS = ROOT / "training_runs/v8_yolo11n_personface"
RUN_NAME = f"yolo11n_personface_{TRAIN_EPOCHS}ep_seed{SEED}"
RUN_DIR = TRAIN_RUNS / RUN_NAME
LOCAL_DATA = Path("/content/presenceiq_v8_person_face")

REPORTS = PREPARED / "reports"
for directory in (PREPARED, TRAIN_RUNS, REPORTS):
    directory.mkdir(parents=True, exist_ok=True)

DATA_YAML_DRIVE = PREPARED / "data.yaml"
DATA_YAML_LOCAL = LOCAL_DATA / "data.yaml"
BUILD_STATE = PREPARED / "build_state.json"
DATASET_MANIFEST = REPORTS / "prepared_image_manifest.csv"
QUARANTINE_MANIFEST = REPORTS / "excluded_unmatched_images.csv"
CLASS_COUNTS_CSV = REPORTS / "split_class_counts.csv"
TRAIN_SUMMARY_JSON = REPORTS / "v8_run_summary.json"

SPLITS = ("train", "val", "test")
assert set(SELECTED_CLASSES) == {0, 1}, "This baseline is intentionally person+face only."
assert not EVALUATE_TEST, "Keep EVALUATE_TEST=False for the initial baseline."


def log(*values):
    print(*values, flush=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)
    os.replace(temp, path)


def write_csv_atomic(path, records, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, path)


def sha256_path(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_split_manifest():
    if not SOURCE_ZIP.is_file():
        raise FileNotFoundError(f"Part 1 ZIP does not exist: {SOURCE_ZIP}")
    if not V7_MANIFEST.is_file():
        raise FileNotFoundError(f"V7 video split manifest not found: {V7_MANIFEST}")

    with open(V7_MANIFEST, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "label_path", "clip_group", "pair_status", "split"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"V7 manifest missing columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)

    statuses = Counter(row["pair_status"] for row in rows)
    if STRICT_EXPECTED_COUNTS and len(rows) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected {EXPECTED_TOTAL_IMAGES} images, found {len(rows)}. STOP.")
    if STRICT_EXPECTED_COUNTS and statuses.get("matched", 0) != EXPECTED_MATCHED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_MATCHED_IMAGES} matched images, found {statuses}. STOP.")

    usable, quarantined = [], []
    image_paths = set()
    label_paths = set()
    group_splits = defaultdict(set)
    split_counts = Counter()
    for row in rows:
        image_member = row["image_path"].strip()
        label_member = row["label_path"].strip()
        group = row["clip_group"].strip()
        split = row["split"].strip()
        if not image_member or image_member in image_paths:
            raise ValueError(f"Empty/duplicate image member in manifest: {image_member!r}")
        image_paths.add(image_member)

        if row["pair_status"] != "matched":
            quarantined.append({
                "image_path": image_member,
                "clip_group": group,
                "pair_status": row["pair_status"],
                "reason": "Unmatched image excluded; never create labels automatically",
            })
            continue

        if not label_member or label_member in label_paths:
            raise ValueError(f"Duplicate/empty label member for {image_member}: {label_member}")
        label_paths.add(label_member)
        if split not in SPLITS:
            raise ValueError(f"Matched image has invalid split {split}: {image_member}")
        if not group or group == "UNASSIGNED":
            raise ValueError(f"Matched image has unverified video group: {image_member}")
        split_counts[split] += 1
        group_splits[group].add(split)
        usable.append({"image_path": image_member, "label_path": label_member,
                       "clip_group": group, "split": split})

    conflicts = {g: sorted(s) for g, s in group_splits.items() if len(s) != 1}
    if conflicts:
        raise ValueError(f"VIDEO DATA LEAKAGE: clip groups appear in multiple splits: {conflicts}")
    if STRICT_EXPECTED_COUNTS and len(group_splits) != EXPECTED_VIDEO_GROUPS:
        raise ValueError(f"Expected {EXPECTED_VIDEO_GROUPS} video groups; found {len(group_splits)}")
    if STRICT_EXPECTED_COUNTS and dict(split_counts) != EXPECTED_SPLIT_IMAGES:
        raise ValueError(f"Unexpected split counts: {dict(split_counts)}, expected {EXPECTED_SPLIT_IMAGES}")

    log("V7 manifest checked:", len(rows), "images,", len(usable), "usable,",
        len(quarantined), "excluded")
    log("Whole-video split:", dict(split_counts), "| groups:", len(group_splits))
    log("Train clip IDs:", sorted(g for g, s in group_splits.items() if "train" in s))
    log("Val clip IDs:", sorted(g for g, s in group_splits.items() if "val" in s))
    log("Test clip IDs:", sorted(g for g, s in group_splits.items() if "test" in s))
    return sorted(usable, key=lambda r: (r["split"], r["image_path"])), quarantined, group_splits


def preflight_yolo_labels(text, source_member):
    """Validate original six-class labels, return only person/face boxes."""
    selected = []
    present_classes = Counter()
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Malformed YOLO row in {source_member}:{lineno}: {line[:100]}")
        try:
            cfloat = float(fields[0])
            cid = int(cfloat)
            x, y, w, h = [float(v) for v in fields[1:]]
        except Exception as exc:
            raise ValueError(f"Non-numeric YOLO row {source_member}:{lineno}") from exc
        if cid != cfloat or cid not in ALL_SIX_CLASS_NAMES:
            raise ValueError(f"Unexpected class ID in {source_member}:{lineno}: {fields[0]}")
        vals = (x, y, w, h)
        valid = (
            all(math.isfinite(v) for v in vals)
            and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
            and x - w / 2 >= -1e-5 and y - h / 2 >= -1e-5
            and x + w / 2 <= 1 + 1e-5 and y + h / 2 <= 1 + 1e-5
        )
        if not valid:
            raise ValueError(f"Invalid YOLO box in {source_member}:{lineno}: {line[:100]}")
        if cid in SELECTED_CLASSES:
            # Compact, standard normalized YOLO label row.
            selected.append(f"{cid} {x:.8f} {y:.8f} {w:.8f} {h:.8f}")
            present_classes[cid] += 1
    output = "\n".join(selected) + ("\n" if selected else "")
    return output, present_classes


def build_namespaced_name(row):
    p = PurePosixPath(row["image_path"])
    extension = p.suffix.lower()
    if extension not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        raise ValueError(f"Unsupported image format {p.suffix}: {row['image_path']}")
    name_part = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in p.stem)[:65]
    suffix = hashlib.sha1(row["image_path"].encode("utf-8")).hexdigest()[:10]
    return f"{row['clip_group']}__{name_part}__{suffix}{extension}"


def yaml_text(root):
    names = "\n".join(f"  {index}: {SELECTED_CLASSES[index]}" for index in sorted(SELECTED_CLASSES))
    return (
        f"path: '{str(root)}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(SELECTED_CLASSES)}\n"
        "names:\n" + names + "\n"
    )


def create_dataset():
    usable, quarantined, group_splits = read_split_manifest()
    signature = {
        "version": "v8_person_face_2class",
        "zip_size_bytes": SOURCE_ZIP.stat().st_size,
        "zip_mtime_ns": SOURCE_ZIP.stat().st_mtime_ns,
        "manifest_sha256": sha256_path(V7_MANIFEST),
        "class_mapping": {str(k): v for k, v in ALL_SIX_CLASS_NAMES.items()},
        "selected_class_ids": [0, 1],
        "expected_split_counts": EXPECTED_SPLIT_IMAGES,
    }

    if BUILD_STATE.exists():
        old = json.loads(BUILD_STATE.read_text(encoding="utf-8"))
        if old.get("signature") != signature:
            raise RuntimeError(
                "Existing prepared dataset has a different ZIP/manifest/configuration. "
                f"Use a NEW prepared folder instead of overwriting: {PREPARED}"
            )

    manifest_rows = []
    split_boxes = {split: Counter() for split in SPLITS}
    file_counts = Counter()
    duplicate_names = set()
    expected_sizes = {}

    # Validate ALL source members and labels before writing any training data.
    log("Preflight: checking source ZIP entries and all person/face label rows...")
    with zipfile.ZipFile(SOURCE_ZIP, "r") as zf:
        names = set(zf.namelist())
        for idx, row in enumerate(usable, 1):
            if row["image_path"] not in names or row["label_path"] not in names:
                raise FileNotFoundError(f"Missing ZIP member for {row['image_path']}")
            name = build_namespaced_name(row)
            if name in duplicate_names:
                raise RuntimeError(f"Generated duplicate image name: {name}")
            duplicate_names.add(name)
            label_source = zf.read(row["label_path"]).decode("utf-8-sig", errors="replace")
            filtered_label, label_counts = preflight_yolo_labels(label_source, row["label_path"])
            image_size = zf.getinfo(row["image_path"]).file_size
            if image_size <= 0:
                raise RuntimeError(f"Zero-byte image in ZIP: {row['image_path']}")
            split = row["split"]
            image_dest = PREPARED / "images" / split / name
            label_dest = PREPARED / "labels" / split / f"{Path(name).stem}.txt"
            manifest_rows.append({
                **row,
                "image_dest": str(image_dest),
                "label_dest": str(label_dest),
                "image_size_bytes": image_size,
                "filtered_label": filtered_label,
                "person_boxes": label_counts[0],
                "face_boxes": label_counts[1],
                "negative_after_filter": int(not filtered_label.strip()),
            })
            expected_sizes[str(image_dest)] = image_size
            split_boxes[split].update(label_counts)
            file_counts[split] += 1
            if idx % 1000 == 0:
                log(f"  Preflight {idx:,}/{len(usable):,} pairs checked")

    if dict(file_counts) != EXPECTED_SPLIT_IMAGES and STRICT_EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected prepared split totals: {dict(file_counts)}")
    if any(split_boxes[split][cid] == 0 for split in SPLITS for cid in SELECTED_CLASSES):
        raise RuntimeError("At least one split lacks person or face boxes; do not train.")

    for split in SPLITS:
        (PREPARED / "images" / split).mkdir(parents=True, exist_ok=True)
        (PREPARED / "labels" / split).mkdir(parents=True, exist_ok=True)

    log("Preparing image bytes and filtered labels directly from ZIP -> Drive...")
    copied, skipped, labels_updated = 0, 0, 0
    with zipfile.ZipFile(SOURCE_ZIP, "r") as zf:
        for idx, row in enumerate(manifest_rows, 1):
            image_dest = Path(row["image_dest"])
            label_dest = Path(row["label_dest"])
            source_size = row["image_size_bytes"]
            if image_dest.is_file() and image_dest.stat().st_size == source_size:
                skipped += 1
            else:
                temporary = image_dest.with_name(image_dest.name + ".partial")
                # On resume overwrite a stale incomplete staging file safely.
                with zf.open(row["image_path"], "r") as source, open(temporary, "wb") as target:
                    shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
                if temporary.stat().st_size != source_size:
                    raise IOError(f"Image copy size mismatch: {row['image_path']}")
                os.replace(temporary, image_dest)
                copied += 1

            filtered = row["filtered_label"]
            if not label_dest.exists() or label_dest.read_text(encoding="utf-8") != filtered:
                tmp_label = label_dest.with_suffix(".txt.partial")
                tmp_label.write_text(filtered, encoding="utf-8")
                os.replace(tmp_label, label_dest)
                labels_updated += 1

            if idx % PRINT_EVERY == 0 or idx == len(manifest_rows):
                log(f"  Prepared {idx:,}/{len(manifest_rows):,} pairs | "
                    f"new images={copied} | skipped existing={skipped}")

    DATA_YAML_DRIVE.write_text(yaml_text(PREPARED), encoding="utf-8")
    fields = [
        "split", "clip_group", "image_path", "label_path", "image_dest", "label_dest",
        "image_size_bytes", "person_boxes", "face_boxes", "negative_after_filter"
    ]
    write_csv_atomic(DATASET_MANIFEST, manifest_rows, fields)
    write_csv_atomic(QUARANTINE_MANIFEST, quarantined,
                     ["image_path", "clip_group", "pair_status", "reason"])
    count_rows = [
        {"split": split, "images": file_counts[split],
         "person_boxes": split_boxes[split][0], "face_boxes": split_boxes[split][1],
         "groups": "|".join(sorted(g for g, s in group_splits.items() if split in s))}
        for split in SPLITS
    ]
    write_csv_atomic(CLASS_COUNTS_CSV, count_rows,
                     ["split", "images", "person_boxes", "face_boxes", "groups"])

    audit = {
        "created_utc": utc_now(), "signature": signature,
        "complete": True, "images": dict(file_counts),
        "boxes": {k: dict(v) for k, v in split_boxes.items()},
        "quarantined_images": len(quarantined),
        "zero_person_face_label_images": sum(r["negative_after_filter"] for r in manifest_rows),
        "new_images_copied": copied, "existing_images_reused": skipped,
        "labels_written_or_corrected": labels_updated,
        "data_yaml": str(DATA_YAML_DRIVE),
        "notes": [
            "YOLO class 0=person, 1=face, backed by V7.1 visual review.",
            "AC row classes 2-5 were excluded from this first baseline.",
            "The eight unmatched images were excluded, not assigned empty labels.",
            "A filtered empty label is legitimate when a matched frame contains only AC classes.",
            "Original 17-video group split retained without group overlap.",
        ],
    }
    write_json_atomic(BUILD_STATE, audit)
    log("Dataset prepared:", dict(file_counts), "| boxes:", audit["boxes"])
    log("Quarantined unmatched images:", len(quarantined))
    log("Drive YAML:", DATA_YAML_DRIVE)
    return audit


def stage_to_colab():
    """Local staging avoids very slow GPU dataloading over the Drive mount."""
    if not COPY_TO_LOCAL_FOR_TRAINING:
        return DATA_YAML_DRIVE
    log("Staging prepared dataset into Colab local storage (incremental)...")
    required_bytes = 0
    for split in SPLITS:
        required_bytes += sum(p.stat().st_size for p in (PREPARED / "images" / split).iterdir()
                              if p.is_file() and not p.name.endswith(".partial"))
    usage = shutil.disk_usage("/content")
    if usage.free < required_bytes * 1.08:
        raise RuntimeError(
            f"Not enough Colab LOCAL disk for staging: need ~{required_bytes/1024**3:.2f} GiB, "
            f"available ~{usage.free/1024**3:.2f} GiB. "
            "Free local space or set COPY_TO_LOCAL_FOR_TRAINING=False."
        )

    copied, skipped = 0, 0
    for split in SPLITS:
        for data_kind in ("images", "labels"):
            source_folder = PREPARED / data_kind / split
            destination_folder = LOCAL_DATA / data_kind / split
            destination_folder.mkdir(parents=True, exist_ok=True)
            for fp in sorted(source_folder.iterdir()):
                if not fp.is_file() or fp.name.endswith(".partial"):
                    continue
                dest = destination_folder / fp.name
                if dest.exists() and dest.stat().st_size == fp.stat().st_size:
                    skipped += 1
                else:
                    temp = dest.with_name(dest.name + ".partial")
                    shutil.copy2(fp, temp)
                    os.replace(temp, dest)
                    copied += 1
    DATA_YAML_LOCAL.write_text(yaml_text(LOCAL_DATA), encoding="utf-8")
    log(f"Local staging: {copied} new, {skipped} reused. YAML: {DATA_YAML_LOCAL}")
    return DATA_YAML_LOCAL


def csv_epoch_count(path):
    path = Path(path)
    if not path.is_file():
        return 0
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return len(rows)


def dict_safe(value):
    try:
        return float(value)
    except Exception:
        return None


def train_and_evaluate(data_yaml, summary):
    log("\n" + "=" * 78)
    log("YOLO11n TRAINING | PERSON+FACE | FIRST BASELINE")
    log("Dataset:", data_yaml)
    log("Epochs:", TRAIN_EPOCHS, "| image size:", IMAGE_SIZE,
        "| batch:", BATCH_SIZE, "| seed:", SEED)

    try:
        import torch
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch"])
        import torch

    if not torch.cuda.is_available():
        log("GPU NOT AVAILABLE. Dataset is prepared; training skipped safely.")
        log("Colab: Runtime > Change runtime type > T4 GPU (when available).")
        summary["training_status"] = "skipped_no_gpu"
        write_json_atomic(TRAIN_SUMMARY_JSON, summary)
        return

    gpu = torch.cuda.get_device_name(0)
    log("Training device:", gpu)
    summary["gpu"] = gpu

    try:
        from ultralytics import YOLO
    except ImportError:
        import subprocess
        log("Installing Ultralytics...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])
        from ultralytics import YOLO

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    best_pt = RUN_DIR / "weights/best.pt"
    last_pt = RUN_DIR / "weights/last.pt"
    results_csv = RUN_DIR / "results.csv"
    finished = best_pt.is_file() and csv_epoch_count(results_csv) >= TRAIN_EPOCHS

    if finished:
        log("RESUME SKIP: existing completed baseline found:", best_pt)
        summary["training_status"] = "already_completed"
    else:
        try:
            if last_pt.is_file() and csv_epoch_count(results_csv) < TRAIN_EPOCHS:
                log("Resuming training from saved last.pt (epoch-boundary checkpoints).")
                model = YOLO(str(last_pt))
                model.train(resume=True)
            else:
                log("Loading pretrained YOLO11n detection model...")
                model = YOLO("yolo11n.pt")
                model.train(
                    data=str(data_yaml), epochs=TRAIN_EPOCHS, imgsz=IMAGE_SIZE,
                    batch=BATCH_SIZE, device=0, workers=WORKERS,
                    project=str(TRAIN_RUNS), name=RUN_NAME, exist_ok=True,
                    save=True, save_period=1, cache=False, seed=SEED,
                    deterministic=True, amp=True, plots=True, verbose=True,
                )
            if not best_pt.is_file():
                raise RuntimeError(f"Training exited but best.pt is missing: {best_pt}")
            summary["training_status"] = "completed"
        except Exception as exc:
            summary["training_status"] = "failed"
            summary["training_error"] = repr(exc)
            summary["training_traceback"] = traceback.format_exc()[-12000:]
            write_json_atomic(TRAIN_SUMMARY_JSON, summary)
            raise

    summary["model_best_pt"] = str(best_pt)
    summary["model_last_pt"] = str(last_pt) if last_pt.exists() else None
    summary["results_csv"] = str(results_csv) if results_csv.exists() else None
    summary["epochs_in_results_csv"] = csv_epoch_count(results_csv)

    if RUN_VALIDATION_AFTER_TRAIN:
        val_json = RUN_DIR / "v8_validation_metrics.json"
        class_csv = RUN_DIR / "v8_validation_per_class.csv"
        if val_json.exists() and class_csv.exists():
            log("RESUME SKIP: validation metrics already saved:", val_json)
            summary["validation_metrics_path"] = str(val_json)
        else:
            log("Validating on held-out VAL video groups (not TEST)...")
            detector = YOLO(str(best_pt))
            metrics = detector.val(
                data=str(data_yaml), split="val", imgsz=IMAGE_SIZE,
                batch=BATCH_SIZE, device=0, workers=WORKERS,
                project=str(TRAIN_RUNS), name=RUN_NAME + "_val",
                exist_ok=True, plots=True, verbose=True,
            )
            box_metrics = metrics.box
            metrics_json = {
                "evaluated_utc": utc_now(), "split": "val",
                "model": str(best_pt), "classes": SELECTED_CLASSES,
                "mAP50": dict_safe(box_metrics.map50),
                "mAP50_95": dict_safe(box_metrics.map),
                "precision_mean": dict_safe(box_metrics.mp),
                "recall_mean": dict_safe(box_metrics.mr),
                "test_split_evaluated": False,
            }
            rows = []
            ap50 = getattr(box_metrics, "ap50", [])
            ap = getattr(box_metrics, "ap", [])
            ap_idx = getattr(box_metrics, "ap_class_index", [])
            for idx, cid in enumerate(ap_idx):
                cid = int(cid)
                rows.append({
                    "class_id": cid,
                    "class_name": SELECTED_CLASSES.get(cid, f"class_{cid}"),
                    "AP50": dict_safe(ap50[idx]) if idx < len(ap50) else None,
                    "AP50_95": dict_safe(ap[idx]) if idx < len(ap) else None,
                })
            write_json_atomic(val_json, metrics_json)
            write_csv_atomic(class_csv, rows,
                             ["class_id", "class_name", "AP50", "AP50_95"])
            log("VALIDATION METRICS:", metrics_json)
            log("PER-CLASS METRICS:", rows)
            summary["validation_metrics_path"] = str(val_json)
            summary["validation_per_class_csv"] = str(class_csv)

    write_json_atomic(TRAIN_SUMMARY_JSON, summary)
    log("Best checkpoint:", best_pt)
    log("Training results CSV:", results_csv)
    log("Validation saved under:", RUN_DIR)
    log("TEST evaluation intentionally NOT performed yet.")


def main():
    started = time.time()
    log("=" * 78)
    log("PRESENCEIQ | V8 | PERSON+FACE DATASET + YOLO11n BASELINE")
    log("Part 1 ZIP:", SOURCE_ZIP)
    log("V7 split:", V7_MANIFEST)
    log("Output Drive dataset:", PREPARED)
    log("Model output:", RUN_DIR)
    log("Mapping (all 6):", ALL_SIX_CLASS_NAMES)
    log("Training classes:", SELECTED_CLASSES)
    log("=" * 78)

    audit = create_dataset()
    summary = {
        "created_utc": utc_now(),
        "pipeline": "PresenceIQ_v8_person_face_yolo11n",
        "class_mapping_all_six": ALL_SIX_CLASS_NAMES,
        "training_class_mapping": SELECTED_CLASSES,
        "source_zip": str(SOURCE_ZIP), "v7_manifest": str(V7_MANIFEST),
        "prepared_dataset": str(PREPARED),
        "train_run": str(RUN_DIR),
        "prepared_counts": audit["images"],
        "prepared_boxes": audit["boxes"],
        "quarantined_unmatched_images": audit["quarantined_images"],
        "negative_after_filter": audit["zero_person_face_label_images"],
        "train_epochs": TRAIN_EPOCHS,
        "test_split_evaluated": False,
        "training_status": "not_requested" if not RUN_TRAINING else "pending",
    }
    write_json_atomic(TRAIN_SUMMARY_JSON, summary)

    if RUN_TRAINING:
        import importlib.util
        # No GPU -> do not make an unnecessary additional local copy.
        if importlib.util.find_spec("torch") is not None:
            import torch
            cuda = torch.cuda.is_available()
        else:
            cuda = False
        if cuda:
            yaml_used = stage_to_colab()
        else:
            yaml_used = DATA_YAML_DRIVE
        train_and_evaluate(yaml_used, summary)

    log("=" * 78)
    log("V8 COMPLETE | dataset prepared and audited")
    log("Dataset YAML:", DATA_YAML_DRIVE)
    log("Data manifest:", DATASET_MANIFEST)
    log("Excluded images:", QUARANTINE_MANIFEST)
    log("Split class counts:", CLASS_COUNTS_CSV)
    log("Run summary:", TRAIN_SUMMARY_JSON)
    log("Training status:", summary["training_status"])
    log("Elapsed seconds:", round(time.time() - started, 2))
    log("No original ZIP files were modified.")
    log("=" * 78)

main()
