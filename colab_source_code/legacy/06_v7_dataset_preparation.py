# =============================================================================
# PRESENCEIQ | AIRC-SMARTCLASS PART 1 | V7 DATASET PREPARATION AUDIT
# ONE CELL | GOOGLE DRIVE | RESUMABLE | NO RE-DOWNLOAD | NO FULL EXTRACTION
#
# V7 tasks:
# 1) Read the six class names from Metadata/labels_list.csv.
# 2) Re-check image <-> YOLO TXT matching and list every missing/ambiguous pair.
# 3) Validate YOLO rows, class IDs, and normalized bounding-box coordinates.
# 4) Create annotated image contact sheets from ZIP members (no full extraction).
# 5) Infer 17 video/clip groups and prepare a deterministic group-level split.
# 6) Save CSV/JSON reports and a reusable scan cache in Google Drive.
#
# IMPORTANT:
# - Uses the already-downloaded Part 1 archive; does not download it again.
# - Does not create empty label files for the 8 images with no matched TXT.
# - Missing/ambiguous-label images are quarantined from train/val/test manifests.
# - Split is only produced if image clip groups can be mapped safely to videos.
# - No model training is performed.
# =============================================================================

# ------------------------------ EDITABLE SETTINGS -----------------------------
ARCHIVE_PATH = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "downloads/part1/part1.zip"
)
OUTPUT_DIR = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "reports/part1_preparation_v7"
)

RANDOM_SEED = 42
N_VISUAL_SAMPLES = 36
MAX_MISSING_THUMBNAILS = 16
SPLIT_TRIALS = 20000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

REUSE_SCAN_CACHE = True
FORCE_RESCAN = False
CREATE_VISUAL_SAMPLES = True
CREATE_VIDEO_GROUP_SPLIT = True
EXPECTED_CLASS_COUNT = 6
EXPECTED_VIDEO_COUNT = 17

# ------------------------------ GOOGLE DRIVE ----------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

# ------------------------------ IMPORTS ----------------------------------------
import os, re, csv, json, math, time, random, hashlib, traceback, zipfile
from pathlib import PurePosixPath, Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError:
    import sys, subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pillow"])
    from PIL import Image, ImageDraw, ImageFont, ImageOps

ARCHIVE_PATH = str(Path(ARCHIVE_PATH))
OUTPUT_DIR = Path(OUTPUT_DIR)
VISUAL_DIR = OUTPUT_DIR / "visual_samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = OUTPUT_DIR / "v7_scan_cache.json"
SUMMARY_PATH = OUTPUT_DIR / "v7_summary.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
LABEL_EXT = ".txt"

IMAGE_DIR_NAMES = {
    "image", "images", "frame", "frames", "jpg", "jpeg",
    "jpegimages", "rgb", "pictures", "picture"
}
LABEL_DIR_NAMES = {
    "label", "labels", "annotation", "annotations", "yolo",
    "txt", "groundtruth", "ground_truth"
}
META_DIR_NAMES = {"metadata", "meta"}

def log(*args):
    print(*args, flush=True)

def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)

def write_csv(path, rows, fieldnames):
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()

def archive_signature(path):
    stat = os.stat(path)
    return {
        "archive_path": os.path.abspath(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }

def human_size(value):
    value = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024

def parse_class_id(value):
    raw = normalize_text(value)
    try:
        return int(raw)
    except Exception:
        match = re.search(r"-?\d+", raw)
        return int(match.group(0)) if match else None

def class_map_from_csv(zf, csv_member):
    mapping = {}
    detail_rows = []
    try:
        raw = zf.read(csv_member).decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(raw.splitlines())
        for row in reader:
            lowered = {normalize_text(k).casefold(): normalize_text(v) for k, v in row.items()}
            class_id = parse_class_id(
                lowered.get("label id") or lowered.get("class id") or
                lowered.get("id") or lowered.get("label_id")
            )
            label_type = (
                lowered.get("label type") or lowered.get("class name") or
                lowered.get("name") or lowered.get("label") or ""
            )
            description = lowered.get("description", "")
            note = lowered.get("note", "")
            display_name = label_type or description or f"class_{class_id}"
            if class_id is not None:
                mapping[class_id] = display_name
            detail_rows.append({
                "class_id": class_id,
                "label_type": label_type,
                "description": description,
                "note": note,
                "display_name": display_name,
            })
    except Exception as exc:
        log("WARNING: Could not parse labels_list.csv:", repr(exc))
    return mapping, detail_rows

def pair_key(member, kind):
    """Normalize paths so Images/ and Labels/ directory names do not block matching."""
    p = PurePosixPath(member)
    parts = list(p.parts)
    if parts:
        parts[-1] = Path(parts[-1]).stem
    remove = IMAGE_DIR_NAMES if kind == "image" else LABEL_DIR_NAMES
    kept = []
    for part in parts:
        token = part.casefold()
        if token in remove:
            continue
        kept.append(token)
    return "/".join(kept)

def basename_stem(member):
    return PurePosixPath(member).stem.casefold()

def group_token_from_text(text):
    text = str(text).replace("\\", "/")
    # Prefer explicit clip/video/session identifiers.
    match = re.search(
        r"(?:clip|video|session|recording|camera|cam)[_\-\s]*0*(\d+)",
        text, flags=re.I
    )
    if match:
        return str(int(match.group(1))).zfill(3)
    return None

def infer_video_group(video_member):
    stem = PurePosixPath(video_member).stem
    explicit = group_token_from_text(stem)
    if explicit:
        return explicit
    nums = re.findall(r"(?<!\d)(\d{1,4})(?!\d)", stem)
    if nums:
        return str(int(nums[-1])).zfill(3)
    return re.sub(r"[^a-z0-9]+", "_", stem.casefold()).strip("_") or "VIDEO_UNKNOWN"

def infer_image_group(image_member, video_stem_to_group):
    p = PurePosixPath(image_member)
    parent_parts = list(p.parts[:-1])

    # Match a directory component directly to a known video stem.
    for component in parent_parts:
        cstem = PurePosixPath(component).stem.casefold()
        if cstem in video_stem_to_group:
            return video_stem_to_group[cstem]

    # Match explicit video/clip/session tokens in the path.
    explicit = group_token_from_text(image_member)
    if explicit:
        return explicit

    # A clip folder such as .../Images/008/frame_0001.jpg.
    numeric_dirs = []
    for component in parent_parts:
        if component.casefold() in IMAGE_DIR_NAMES:
            continue
        if re.fullmatch(r"\d{1,4}", component):
            numeric_dirs.append(component)
    if numeric_dirs:
        return str(int(numeric_dirs[-1])).zfill(3)

    # Try matching video stems as substrings of parent directories.
    for component in parent_parts:
        c = component.casefold()
        for stem, group in video_stem_to_group.items():
            if stem and (c == stem or stem in c):
                return group

    return "UNASSIGNED"

def validate_yolo_text(text, class_map):
    class_counts = Counter()
    box_count = 0
    malformed_lines = 0
    invalid_boxes = 0
    unknown_classes = 0
    empty_file = not bool(text.strip())
    line_count = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line_count += 1
        parts = line.split()
        if len(parts) != 5:
            malformed_lines += 1
            continue
        try:
            class_float = float(parts[0])
            class_id = int(class_float)
            if class_float != class_id:
                raise ValueError("non-integer class id")
            x, y, w, h = map(float, parts[1:])
        except Exception:
            malformed_lines += 1
            continue

        if class_id < 0 or (class_map and class_id not in class_map):
            unknown_classes += 1

        values_ok = all(math.isfinite(v) for v in (x, y, w, h))
        normalized_ok = (
            values_ok and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
            and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
        )
        bounds_ok = (
            normalized_ok and x - w / 2 >= -1e-6
            and y - h / 2 >= -1e-6
            and x + w / 2 <= 1.000001
            and y + h / 2 <= 1.000001
        )
        if not bounds_ok:
            invalid_boxes += 1
            continue

        box_count += 1
        class_counts[class_id] += 1

    return {
        "box_count": box_count,
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "malformed_lines": malformed_lines,
        "invalid_boxes": invalid_boxes,
        "unknown_classes": unknown_classes,
        "empty_file": empty_file,
        "nonempty_lines": line_count,
    }

def scan_archive(path):
    started = time.time()
    image_members = []
    label_members = []
    video_members = []
    metadata_csv = None
    metadata_json = None

    with zipfile.ZipFile(path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        for info in infos:
            name = info.filename
            ext = PurePosixPath(name).suffix.casefold()
            lower_parts = {p.casefold() for p in PurePosixPath(name).parts}

            if ext in IMAGE_EXTS:
                image_members.append(name)
            elif ext in VIDEO_EXTS:
                video_members.append(name)
            elif ext == LABEL_EXT and not (lower_parts & META_DIR_NAMES):
                label_members.append(name)
            elif PurePosixPath(name).name.casefold() == "labels_list.csv":
                metadata_csv = name
            elif PurePosixPath(name).name.casefold() == "metadata.json":
                metadata_json = name

        class_map, class_details = (
            class_map_from_csv(zf, metadata_csv) if metadata_csv else ({}, [])
        )

        log("Archive entries:", len(infos))
        log("Images:", len(image_members), "| Videos:", len(video_members),
            "| TXT labels:", len(label_members))
        log("Class map:", class_map if class_map else "NOT RESOLVED")

        # Validate each candidate label file once.
        label_stats = {}
        label_validation_rows = []
        for idx, label_path in enumerate(label_members, 1):
            try:
                text = zf.read(label_path).decode("utf-8-sig", errors="replace")
                stats = validate_yolo_text(text, class_map)
            except Exception as exc:
                stats = {
                    "box_count": 0, "class_counts": {},
                    "malformed_lines": 1, "invalid_boxes": 0,
                    "unknown_classes": 0, "empty_file": False,
                    "nonempty_lines": 0, "read_error": repr(exc),
                }
            label_stats[label_path] = stats
            label_validation_rows.append({
                "label_path": label_path,
                "box_count": stats["box_count"],
                "malformed_lines": stats["malformed_lines"],
                "invalid_boxes": stats["invalid_boxes"],
                "unknown_classes": stats["unknown_classes"],
                "empty_file": stats["empty_file"],
                "nonempty_lines": stats["nonempty_lines"],
                "read_error": stats.get("read_error", ""),
            })
            if idx % 1000 == 0:
                log(f"Validated {idx:,}/{len(label_members):,} TXT labels...")

        # Match by normalized relative path first, then unique basename.
        labels_by_key = defaultdict(list)
        labels_by_stem = defaultdict(list)
        for label_path in label_members:
            labels_by_key[pair_key(label_path, "label")].append(label_path)
            labels_by_stem[basename_stem(label_path)].append(label_path)

        used_labels = set()
        image_records = []
        missing_records = []
        ambiguous_records = []
        matched_count = 0

        # Video stem lookup for group inference.
        video_stem_to_group = {}
        video_records = []
        for video_path in video_members:
            stem = PurePosixPath(video_path).stem.casefold()
            group = infer_video_group(video_path)
            video_stem_to_group[stem] = group
            video_records.append({"video_path": video_path, "group_id": group})

        for idx, image_path in enumerate(image_members, 1):
            key = pair_key(image_path, "image")
            stem = basename_stem(image_path)
            candidates = labels_by_key.get(key, [])
            candidates = [x for x in candidates if x not in used_labels]

            if len(candidates) == 1:
                label_path = candidates[0]
                status = "matched"
            elif len(candidates) > 1:
                label_path = ""
                status = "ambiguous"
            else:
                stem_candidates = [x for x in labels_by_stem.get(stem, []) if x not in used_labels]
                if len(stem_candidates) == 1:
                    label_path = stem_candidates[0]
                    status = "matched"
                elif len(stem_candidates) > 1:
                    label_path = ""
                    status = "ambiguous"
                else:
                    label_path = ""
                    status = "missing"

            if status == "matched":
                used_labels.add(label_path)
                matched_count += 1
            elif status == "missing":
                missing_records.append({
                    "image_path": image_path,
                    "image_stem": stem,
                    "clip_group": infer_image_group(image_path, video_stem_to_group),
                    "reason": "No unique matching TXT annotation found",
                })
            else:
                ambiguous_records.append({
                    "image_path": image_path,
                    "image_stem": stem,
                    "clip_group": infer_image_group(image_path, video_stem_to_group),
                    "candidate_labels": "|".join(candidates or labels_by_stem.get(stem, [])),
                })

            group_id = infer_image_group(image_path, video_stem_to_group)
            stats = label_stats.get(label_path, {}) if label_path else {}
            record = {
                "image_path": image_path,
                "label_path": label_path,
                "pair_status": status,
                "clip_group": group_id,
                "box_count": int(stats.get("box_count", 0)),
                "class_counts": stats.get("class_counts", {}),
            }
            image_records.append(record)

            if idx % 1000 == 0:
                log(f"Matched {idx:,}/{len(image_members):,} images...")

        unused_labels = sorted(set(label_members) - used_labels)
        unused_label_rows = [{"label_path": p} for p in unused_labels]

        metadata_overview = {}
        if metadata_json:
            try:
                meta = json.loads(zf.read(metadata_json).decode("utf-8-sig", errors="replace"))
                metadata_overview = {
                    "path": metadata_json,
                    "top_level_keys": list(meta.keys()) if isinstance(meta, dict) else [],
                    "dataset_name": meta.get("dataset_name", "") if isinstance(meta, dict) else "",
                    "description": meta.get("description", "") if isinstance(meta, dict) else "",
                }
            except Exception as exc:
                metadata_overview = {"path": metadata_json, "read_error": repr(exc)}

    class_totals = Counter()
    for rec in image_records:
        if rec["pair_status"] != "matched":
            continue
        for class_id, count in rec["class_counts"].items():
            class_totals[int(class_id)] += int(count)

    elapsed = time.time() - started
    return {
        "image_records": image_records,
        "label_validation_rows": label_validation_rows,
        "missing_records": missing_records,
        "ambiguous_records": ambiguous_records,
        "unused_label_rows": unused_label_rows,
        "video_records": video_records,
        "class_map": {str(k): v for k, v in class_map.items()},
        "class_details": class_details,
        "class_totals": {str(k): int(v) for k, v in class_totals.items()},
        "metadata_overview": metadata_overview,
        "counts": {
            "images": len(image_members),
            "videos": len(video_members),
            "txt_labels": len(label_members),
            "matched": matched_count,
            "missing": len(missing_records),
            "ambiguous": len(ambiguous_records),
            "unused_labels": len(unused_label_rows),
        },
        "scan_seconds": round(elapsed, 3),
    }

def load_or_scan(path):
    signature = archive_signature(path)
    if REUSE_SCAN_CACHE and not FORCE_RESCAN and CACHE_PATH.exists():
        try:
            cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            if cached.get("cache_version") == 1 and cached.get("signature") == signature:
                log("RESUME: Reusing scan cache; archive signature matches.")
                return cached["scan"], "cache"
            log("Cache exists but archive signature/version differs; rescanning.")
        except Exception as exc:
            log("Cache could not be reused; rescanning:", repr(exc))

    log("Starting ZIP index and annotation scan...")
    scan = scan_archive(path)
    cache_obj = {
        "cache_version": 1,
        "signature": signature,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scan": scan,
    }
    write_json(CACHE_PATH, cache_obj)
    log("Saved reusable scan cache:", CACHE_PATH)
    return scan, "fresh_scan"

def optimize_group_split(group_features, trials=20000, seed=42):
    """
    Randomized deterministic search over whole-video assignments.
    For 17 groups, test 12/2/3 and 12/3/2 group counts.
    Objective balances usable image counts and per-class box counts.
    """
    groups = sorted(group_features)
    n = len(groups)
    if n < 5:
        return None, {"reason": f"Only {n} groups; too few for a safe 3-way split."}

    n_train = int(round(0.70 * n))
    remaining = n - n_train
    if remaining < 2:
        n_train = n - 2
        remaining = 2
    count_options = []
    a = remaining // 2
    b = remaining - a
    count_options.append((n_train, a, b))
    if a != b:
        count_options.append((n_train, b, a))

    dimensions = len(next(iter(group_features.values())))
    total = [sum(group_features[g][d] for g in groups) for d in range(dimensions)]
    ratios = [TRAIN_RATIO, VAL_RATIO, TEST_RATIO]

    def score_assignment(assignments):
        split_vectors = {
            "train": [0] * dimensions,
            "val": [0] * dimensions,
            "test": [0] * dimensions,
        }
        for group, split in assignments.items():
            vec = group_features[group]
            for d in range(dimensions):
                split_vectors[split][d] += vec[d]

        score = 0.0
        # Dimension 0 is image count; subsequent dimensions are class box counts.
        for split_name, ratio in zip(("train", "val", "test"), ratios):
            vec = split_vectors[split_name]
            for d, actual in enumerate(vec):
                target = max(total[d] * ratio, 1.0)
                weight = 2.0 if d == 0 else 1.0
                score += weight * ((actual - target) / target) ** 2

        # Prefer class coverage in validation/test whenever the data permits it.
        for split_name in ("val", "test"):
            vec = split_vectors[split_name]
            for d in range(1, dimensions):
                if total[d] > 0 and vec[d] == 0:
                    score += 2.0
        return score, split_vectors

    rng = random.Random(seed)
    best = None
    for count_tuple in count_options:
        nt, nv, nte = count_tuple
        for _ in range(max(1000, trials // len(count_options))):
            perm = groups[:]
            rng.shuffle(perm)
            assignments = {}
            for group in perm[:nt]:
                assignments[group] = "train"
            for group in perm[nt:nt + nv]:
                assignments[group] = "val"
            for group in perm[nt + nv:nt + nv + nte]:
                assignments[group] = "test"
            score, vectors = score_assignment(assignments)
            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "assignments": assignments,
                    "vectors": vectors,
                    "group_counts": {
                        "train": nt, "val": nv, "test": nte
                    },
                }

    return best["assignments"], {
        "score": round(best["score"], 6),
        "group_counts": best["group_counts"],
        "split_vectors": best["vectors"],
        "search_trials_per_option": max(1000, trials // len(count_options)),
        "seed": seed,
    }

def create_contact_sheet(zf, records, class_map, output_path,
                         n_samples=36, seed=42, include_boxes=True,
                         columns=4, cell_w=360, cell_h=290):
    if not records:
        return {"status": "no_records"}
    rng = random.Random(seed)
    selected = records[:]
    if len(selected) > n_samples:
        selected = rng.sample(selected, n_samples)

    rows = math.ceil(len(selected) / columns)
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    sheet_draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
        small_font = ImageFont.truetype("DejaVuSans.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    palette = [
        (230, 25, 75), (60, 180, 75), (0, 130, 200),
        (245, 130, 48), (145, 30, 180), (70, 70, 70),
        (240, 50, 180), (0, 160, 160),
    ]

    sample_rows = []
    for i, rec in enumerate(selected):
        col = i % columns
        row = i // columns
        x0, y0 = col * cell_w, row * cell_h
        image_path = rec["image_path"]

        try:
            raw = zf.read(image_path)
            original = Image.open(BytesIO(raw)).convert("RGB")
            original_size = original.size
            original.thumbnail((cell_w - 16, cell_h - 54))
            display = original
            dx = x0 + (cell_w - display.width) // 2
            dy = y0 + 30 + (cell_h - 54 - display.height) // 2
            sheet.paste(display, (dx, dy))

            if include_boxes and rec.get("label_path"):
                label_text = zf.read(rec["label_path"]).decode(
                    "utf-8-sig", errors="replace"
                )
                scale_x = display.width / original_size[0]
                scale_y = display.height / original_size[1]
                draw = ImageDraw.Draw(sheet)
                for line in label_text.splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    try:
                        cls = int(float(parts[0]))
                        cx, cy, bw, bh = map(float, parts[1:])
                        left = dx + (cx - bw / 2) * original_size[0] * scale_x
                        top = dy + (cy - bh / 2) * original_size[1] * scale_y
                        right = dx + (cx + bw / 2) * original_size[0] * scale_x
                        bottom = dy + (cy + bh / 2) * original_size[1] * scale_y
                        color = palette[cls % len(palette)]
                        draw.rectangle((left, top, right, bottom), outline=color, width=2)
                        name = class_map.get(str(cls), f"class_{cls}")
                        draw.text((left + 2, max(dy, top - 13)), name[:24],
                                  fill=color, font=small_font)
                    except Exception:
                        continue

            title = f"{i+1:02d} | clip {rec.get('clip_group','?')} | boxes {rec.get('box_count',0)}"
            sheet_draw.text((x0 + 6, y0 + 5), title[:48], fill="black", font=font)
            short_path = PurePosixPath(image_path).name
            sheet_draw.text((x0 + 6, y0 + cell_h - 20), short_path[:52],
                            fill="black", font=small_font)
            sample_rows.append({
                "sample_index": i + 1,
                "image_path": image_path,
                "label_path": rec.get("label_path", ""),
                "clip_group": rec.get("clip_group", ""),
                "box_count": rec.get("box_count", 0),
            })
        except Exception as exc:
            sheet_draw.text((x0 + 8, y0 + 40), f"Could not render: {str(exc)[:45]}",
                            fill="red", font=small_font)
            sample_rows.append({
                "sample_index": i + 1, "image_path": image_path,
                "render_error": repr(exc),
            })

    sheet.save(output_path, quality=92)
    return {
        "status": "created",
        "path": str(output_path),
        "samples": len(selected),
        "sample_rows": sample_rows,
    }

# ------------------------------ MAIN -------------------------------------------
def main():
    start = time.time()
    log("=" * 78)
    log("PRESENCEIQ | PART 1 DATASET PREPARATION AUDIT V7")
    log("Archive:", ARCHIVE_PATH)
    log("Output:", OUTPUT_DIR)
    log("=" * 78)

    if not os.path.isfile(ARCHIVE_PATH):
        raise FileNotFoundError(
            "Part 1 ZIP not found. Expected existing archive at: " + ARCHIVE_PATH
        )

    archive_bytes = os.path.getsize(ARCHIVE_PATH)
    log("Archive size:", human_size(archive_bytes))

    scan, scan_mode = load_or_scan(ARCHIVE_PATH)
    image_records = scan["image_records"]
    class_map = scan["class_map"]
    counts = scan["counts"]

    # 1) Class mapping report.
    class_rows = []
    class_details_by_id = {
        str(row.get("class_id")): row for row in scan.get("class_details", [])
        if row.get("class_id") is not None
    }
    class_ids_seen = sorted(
        {int(k) for k in scan.get("class_totals", {}).keys()}
        | {int(k) for k in class_map.keys()}
    )
    for class_id in class_ids_seen:
        detail = class_details_by_id.get(str(class_id), {})
        class_rows.append({
            "class_id": class_id,
            "class_name": class_map.get(str(class_id), "UNRESOLVED"),
            "description": detail.get("description", ""),
            "note": detail.get("note", ""),
            "bounding_boxes": scan.get("class_totals", {}).get(str(class_id), 0),
        })
    write_csv(
        OUTPUT_DIR / "class_mapping_and_counts.csv",
        class_rows,
        ["class_id", "class_name", "description", "note", "bounding_boxes"]
    )

    # 2) Image-label manifest and missing-label review.
    manifest_rows = []
    for rec in image_records:
        row = {
            "image_path": rec["image_path"],
            "label_path": rec["label_path"],
            "pair_status": rec["pair_status"],
            "clip_group": rec["clip_group"],
            "box_count": rec["box_count"],
        }
        for cid in range(EXPECTED_CLASS_COUNT):
            row[f"class_{cid}_boxes"] = rec["class_counts"].get(str(cid), 0)
        manifest_rows.append(row)

    write_csv(
        OUTPUT_DIR / "image_label_manifest.csv",
        manifest_rows,
        ["image_path", "label_path", "pair_status", "clip_group",
         "box_count"] + [f"class_{i}_boxes" for i in range(EXPECTED_CLASS_COUNT)]
    )
    write_csv(
        OUTPUT_DIR / "missing_labels_review.csv",
        scan["missing_records"],
        ["image_path", "image_stem", "clip_group", "reason"]
    )
    write_csv(
        OUTPUT_DIR / "ambiguous_image_label_pairs.csv",
        scan["ambiguous_records"],
        ["image_path", "image_stem", "clip_group", "candidate_labels"]
    )
    write_csv(
        OUTPUT_DIR / "unused_label_files.csv",
        scan["unused_label_rows"],
        ["label_path"]
    )
    write_csv(
        OUTPUT_DIR / "annotation_validation.csv",
        scan["label_validation_rows"],
        ["label_path", "box_count", "malformed_lines", "invalid_boxes",
         "unknown_classes", "empty_file", "nonempty_lines", "read_error"]
    )

    # 3) Group summaries and strict group-to-video consistency checks.
    matched_records = [r for r in image_records if r["pair_status"] == "matched"]
    groups = sorted({
        r["clip_group"] for r in matched_records
        if r["clip_group"] and r["clip_group"] != "UNASSIGNED"
    })
    unassigned_matched = [
        r for r in matched_records if r["clip_group"] == "UNASSIGNED"
    ]
    video_records = scan["video_records"]
    video_groups = sorted({v["group_id"] for v in video_records})
    group_features = {}
    group_summary_rows = []

    for group in groups:
        members = [r for r in matched_records if r["clip_group"] == group]
        class_box_counts = Counter()
        for rec in members:
            for cid, val in rec["class_counts"].items():
                class_box_counts[int(cid)] += int(val)
        feature = [len(members)] + [
            int(class_box_counts.get(cid, 0))
            for cid in range(EXPECTED_CLASS_COUNT)
        ]
        group_features[group] = feature
        group_summary_rows.append({
            "clip_group": group,
            "matched_images": len(members),
            "bounding_boxes": sum(class_box_counts.values()),
            **{f"class_{cid}_boxes": class_box_counts.get(cid, 0)
               for cid in range(EXPECTED_CLASS_COUNT)},
        })

    write_csv(
        OUTPUT_DIR / "video_group_summary.csv",
        group_summary_rows,
        ["clip_group", "matched_images", "bounding_boxes"] +
        [f"class_{i}_boxes" for i in range(EXPECTED_CLASS_COUNT)]
    )

    split_assignments = None
    split_diagnostics = {
        "created": False,
        "reason": "",
        "image_group_count": len(groups),
        "video_count": len(video_records),
        "unique_video_group_count": len(video_groups),
        "unassigned_matched_images": len(unassigned_matched),
        "image_groups": groups,
        "video_groups": video_groups,
    }

    if CREATE_VIDEO_GROUP_SPLIT:
        if len(video_records) != EXPECTED_VIDEO_COUNT:
            split_diagnostics["reason"] = (
                f"Expected {EXPECTED_VIDEO_COUNT} videos but found {len(video_records)}."
            )
        elif unassigned_matched:
            split_diagnostics["reason"] = (
                f"{len(unassigned_matched)} matched images have no reliable clip group."
            )
        elif len(groups) != len(video_groups):
            split_diagnostics["reason"] = (
                "Image clip-group count does not equal unique video-group count."
            )
        elif set(groups) != set(video_groups):
            split_diagnostics["reason"] = (
                "Image clip IDs do not match the video-derived group IDs. "
                "Refusing a potentially leaky split."
            )
        elif len(groups) < 5:
            split_diagnostics["reason"] = "Fewer than five groups; refusing 3-way split."
        else:
            split_assignments, split_info = optimize_group_split(
                group_features, trials=SPLIT_TRIALS, seed=RANDOM_SEED
            )
            if split_assignments:
                split_diagnostics.update(split_info)
                split_diagnostics["created"] = True
                split_diagnostics["reason"] = "Whole-video group split created."
            else:
                split_diagnostics["reason"] = split_info.get("reason", "Split optimizer failed.")

    # 4) Split manifest. Missing/ambiguous items are always quarantined.
    split_manifest_rows = []
    for rec in image_records:
        if rec["pair_status"] != "matched":
            split_name = (
                "quarantine_missing_label" if rec["pair_status"] == "missing"
                else "quarantine_ambiguous_pair"
            )
        elif split_assignments:
            split_name = split_assignments.get(rec["clip_group"], "unassigned_group")
        else:
            split_name = "not_split_group_mapping_unverified"

        row = {
            "image_path": rec["image_path"],
            "label_path": rec["label_path"],
            "clip_group": rec["clip_group"],
            "pair_status": rec["pair_status"],
            "split": split_name,
            "box_count": rec["box_count"],
        }
        for cid in range(EXPECTED_CLASS_COUNT):
            row[f"class_{cid}_boxes"] = rec["class_counts"].get(str(cid), 0)
        split_manifest_rows.append(row)

    write_csv(
        OUTPUT_DIR / "video_grouped_split_manifest.csv",
        split_manifest_rows,
        ["image_path", "label_path", "clip_group", "pair_status", "split",
         "box_count"] + [f"class_{i}_boxes" for i in range(EXPECTED_CLASS_COUNT)]
    )

    split_summary_rows = []
    if split_assignments:
        for split_name in ("train", "val", "test"):
            assigned_groups = [
                g for g, split in split_assignments.items() if split == split_name
            ]
            assigned_records = [
                r for r in matched_records if r["clip_group"] in assigned_groups
            ]
            class_counts = Counter()
            for rec in assigned_records:
                for cid, val in rec["class_counts"].items():
                    class_counts[int(cid)] += int(val)
            split_summary_rows.append({
                "split": split_name,
                "group_count": len(assigned_groups),
                "groups": "|".join(sorted(assigned_groups)),
                "image_count": len(assigned_records),
                "box_count": sum(class_counts.values()),
                **{f"class_{cid}_boxes": class_counts.get(cid, 0)
                   for cid in range(EXPECTED_CLASS_COUNT)},
            })
    write_csv(
        OUTPUT_DIR / "video_grouped_split_summary.csv",
        split_summary_rows,
        ["split", "group_count", "groups", "image_count", "box_count"] +
        [f"class_{i}_boxes" for i in range(EXPECTED_CLASS_COUNT)]
    )

    # 5) Visual annotation samples (only a small deterministic sample is read).
    visual_result = {"status": "disabled"}
    missing_visual_result = {"status": "disabled"}
    if CREATE_VISUAL_SAMPLES:
        log("\nCreating visual annotation contact sheet...")
        with zipfile.ZipFile(ARCHIVE_PATH, "r") as zf:
            visual_result = create_contact_sheet(
                zf, matched_records, class_map,
                VISUAL_DIR / "annotated_frame_contact_sheet.jpg",
                n_samples=N_VISUAL_SAMPLES, seed=RANDOM_SEED,
                include_boxes=True
            )
            missing_records = scan["missing_records"][:MAX_MISSING_THUMBNAILS]
            # Render missing-label frames without boxes for manual inspection.
            missing_as_records = [
                {
                    "image_path": r["image_path"],
                    "label_path": "",
                    "clip_group": r["clip_group"],
                    "box_count": 0,
                }
                for r in missing_records
            ]
            missing_visual_result = create_contact_sheet(
                zf, missing_as_records, class_map,
                VISUAL_DIR / "missing_label_frames_contact_sheet.jpg",
                n_samples=MAX_MISSING_THUMBNAILS, seed=RANDOM_SEED,
                include_boxes=False, columns=4, cell_w=360, cell_h=290
            )
        if visual_result.get("sample_rows"):
            write_csv(
                VISUAL_DIR / "visual_sample_manifest.csv",
                visual_result["sample_rows"],
                ["sample_index", "image_path", "label_path", "clip_group",
                 "box_count", "render_error"]
            )

    # 6) Summary and explicit readiness gates.
    label_rows = scan["label_validation_rows"]
    malformed_total = sum(int(r.get("malformed_lines", 0)) for r in label_rows)
    invalid_total = sum(int(r.get("invalid_boxes", 0)) for r in label_rows)
    unknown_total = sum(int(r.get("unknown_classes", 0)) for r in label_rows)
    empty_files = sum(1 for r in label_rows if r.get("empty_file"))
    class_map_complete = (
        len(class_map) == EXPECTED_CLASS_COUNT
        and set(int(k) for k in class_map.keys()) == set(range(EXPECTED_CLASS_COUNT))
    )

    summary = {
        "version": "V7",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive_path": ARCHIVE_PATH,
        "archive_size_bytes": archive_bytes,
        "scan_mode": scan_mode,
        "scan_seconds": scan.get("scan_seconds"),
        "counts": counts,
        "class_mapping": class_map,
        "class_totals": scan["class_totals"],
        "class_map_complete_0_to_5": class_map_complete,
        "annotation_validation": {
            "malformed_lines": malformed_total,
            "invalid_boxes": invalid_total,
            "unknown_class_annotations": unknown_total,
            "empty_label_files": empty_files,
        },
        "group_split": split_diagnostics,
        "visual_samples": visual_result,
        "missing_label_visuals": missing_visual_result,
        "metadata_overview": scan.get("metadata_overview", {}),
        "readiness": {
            "class_names_verified": class_map_complete,
            "image_label_pairs_reviewed": True,
            "missing_labels_identified": len(scan["missing_records"]),
            "annotation_format_valid": (
                malformed_total == 0 and invalid_total == 0 and unknown_total == 0
            ),
            "visual_samples_created": visual_result.get("status") == "created",
            "video_group_split_created": bool(split_assignments),
            "training_ready": bool(
                class_map_complete
                and malformed_total == 0
                and invalid_total == 0
                and unknown_total == 0
                and not scan["ambiguous_records"]
                and split_assignments
            ),
        },
        "outputs": {
            "class_mapping": str(OUTPUT_DIR / "class_mapping_and_counts.csv"),
            "image_label_manifest": str(OUTPUT_DIR / "image_label_manifest.csv"),
            "missing_labels": str(OUTPUT_DIR / "missing_labels_review.csv"),
            "ambiguous_pairs": str(OUTPUT_DIR / "ambiguous_image_label_pairs.csv"),
            "unused_labels": str(OUTPUT_DIR / "unused_label_files.csv"),
            "annotation_validation": str(OUTPUT_DIR / "annotation_validation.csv"),
            "video_group_summary": str(OUTPUT_DIR / "video_group_summary.csv"),
            "split_manifest": str(OUTPUT_DIR / "video_grouped_split_manifest.csv"),
            "split_summary": str(OUTPUT_DIR / "video_grouped_split_summary.csv"),
            "annotated_contact_sheet": str(VISUAL_DIR / "annotated_frame_contact_sheet.jpg"),
            "missing_contact_sheet": str(VISUAL_DIR / "missing_label_frames_contact_sheet.jpg"),
            "scan_cache": str(CACHE_PATH),
        },
        "notes": [
            "No images/videos were fully extracted from the ZIP.",
            "No missing annotation files were fabricated.",
            "Missing/ambiguous pairs are quarantined from train/val/test.",
            "Video-level split is refused if image groups cannot be mapped exactly to video groups.",
            "This V7 pipeline does not train a model.",
        ],
    }
    write_json(SUMMARY_PATH, summary)

    elapsed = time.time() - start
    log("\n" + "=" * 78)
    log("PRESENCEIQ V7 SUMMARY")
    log("Images:", counts["images"], "| Videos:", counts["videos"],
        "| TXT:", counts["txt_labels"])
    log("Matched:", counts["matched"], "| Missing:", counts["missing"],
        "| Ambiguous:", counts["ambiguous"])
    log("Class mapping:", class_map)
    log("Class map complete:", class_map_complete)
    log("Malformed lines:", malformed_total,
        "| Invalid boxes:", invalid_total,
        "| Unknown classes:", unknown_total,
        "| Empty label files:", empty_files)
    log("Image groups:", len(groups), "| Video groups:", len(video_groups),
        "| Unassigned matched images:", len(unassigned_matched))
    log("VIDEO GROUP SPLIT:", split_diagnostics.get("created"),
        "|", split_diagnostics.get("reason"))
    if split_assignments:
        for row in split_summary_rows:
            log(
                f"  {row['split'].upper()}: {row['image_count']} images, "
                f"{row['group_count']} whole video groups: {row['groups']}"
            )
    log("Annotated contact sheet:", visual_result.get("path", visual_result.get("status")))
    log("Missing-frame contact sheet:",
        missing_visual_result.get("path", missing_visual_result.get("status")))
    log("TRAINING READY:", summary["readiness"]["training_ready"])
    log("Summary JSON:", SUMMARY_PATH)
    log("Reports folder:", OUTPUT_DIR)
    log("Elapsed seconds:", round(elapsed, 2))
    log("No extraction, download, or model training performed.")
    log("=" * 78)

main()
