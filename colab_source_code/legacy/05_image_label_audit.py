# ============================================================================
# PRESENCEIQ | AIRC-SMARTCLASS PART 1 | IMAGE + YOLO LABEL AUDIT
# ONE GOOGLE COLAB CELL | GOOGLE DRIVE | RE-RUN SAFE | NO EXTRACTION/TRAINING
# ============================================================================

# -------------------- EASY-TO-EDIT SETTINGS ----------------------------------
PART = "part1"
PROJECT = "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS"
ZIP_PATH = f"{PROJECT}/downloads/{PART}/{PART}.zip"
REPORT_FOLDER = f"{PROJECT}/reports/part1_annotation_audit"
MAX_TEXT_BYTES = 2 * 1024 * 1024   # Per annotation file: 2 MB
CHECK_FULL_CRC = False             # True rereads entire 9.31 GB archive; slow
PRINT_MAX_EXAMPLES = 12
# -----------------------------------------------------------------------------

import csv, json, re, zipfile, collections, io, time
from pathlib import Path
from datetime import datetime, timezone
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

archive_path = Path(ZIP_PATH)
output_dir = Path(REPORT_FOLDER)
output_dir.mkdir(parents=True, exist_ok=True)
if not archive_path.is_file():
    raise FileNotFoundError(f"Part 1 ZIP not found: {archive_path}")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".avi", ".mp4", ".mov", ".mkv", ".webm"}

def clip_id(path):
    p = Path(path)
    if re.fullmatch(r"\d{3}", p.stem):
        return p.stem  # e.g. Data/Videos/001.avi
    head = re.match(r"^(\d{3})[_-]", p.stem)
    if head:
        return head.group(1)
    for parent in reversed(p.parts[:-1]):
        if re.fullmatch(r"\d{3}", parent):
            return parent
    return "unknown"

def dump_csv(filename, rows, fields):
    with (output_dir / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

started = time.time()
print("=" * 74)
print("PRESENCEIQ | PART 1 ANNOTATION AUDIT")
print("Archive:", archive_path)
print("Reports:", output_dir)
print("=" * 74)

with zipfile.ZipFile(archive_path, "r") as z:
    infos = [item for item in z.infolist() if not item.is_dir()]
    images = [i for i in infos if Path(i.filename).suffix.lower() in IMAGE_EXT]
    videos = [i for i in infos if Path(i.filename).suffix.lower() in VIDEO_EXT]
    txt = [i for i in infos if Path(i.filename).suffix.lower() == ".txt"]
    json_metadata = [i for i in infos if i.filename.lower().endswith("metadata.json")]
    csv_metadata = [i for i in infos if i.filename.lower().endswith("labels_list.csv")]

    image_stems = collections.defaultdict(list)
    for i in images:
        image_stems[Path(i.filename).stem].append(i)

    # A label candidate should share an image filename, or be located in a
    # Labels/Annotations directory. Other documents are not assumed to be YOLO.
    labels = []
    for item in txt:
        p = Path(item.filename)
        normalized = "/" + item.filename.lower() + "/"
        if p.stem in image_stems or any(
            marker in normalized for marker in ("/labels/", "/annotations/", "/annotation/")
        ):
            labels.append(item)

    label_stems = collections.defaultdict(list)
    for item in labels:
        label_stems[Path(item.filename).stem].append(item)

    image_rows = []
    match_counts = collections.Counter()
    clip_counts = collections.defaultdict(lambda: collections.Counter())
    for item in images:
        stem, clip = Path(item.filename).stem, clip_id(item.filename)
        candidates = label_stems.get(stem, [])
        same_clip = [p for p in candidates if clip_id(p.filename) == clip]
        if len(same_clip) == 1:
            matches = same_clip
        elif len(same_clip) > 1:
            matches = same_clip
        else:
            matches = candidates
        status = "matched" if len(matches) == 1 else ("missing" if not matches else "ambiguous")
        match_counts[status] += 1
        clip_counts[clip]["images"] += 1
        clip_counts[clip][status] += 1
        image_rows.append({
            "clip": clip, "image_path": item.filename,
            "image_size_bytes": item.file_size,
            "status": status,
            "candidate_label_count": len(matches),
            "label_path": matches[0].filename if len(matches) == 1 else ""
        })

    for item in videos:
        clip_counts[clip_id(item.filename)]["videos"] += 1

    label_rows = []
    class_counts = collections.Counter()
    bbox_row_counts = collections.Counter()
    invalid_samples = []
    seen_label_names = set()
    for n, item in enumerate(labels, 1):
        label_path = item.filename
        seen_label_names.add(label_path)
        kind = "empty"
        bbox_count, polygon_count, bad_count = 0, 0, 0
        class_in_file = collections.Counter()
        if item.file_size > MAX_TEXT_BYTES:
            kind = "too_large_to_parse"
        else:
            try:
                raw = z.read(item).decode("utf-8-sig", errors="replace")
                lines = [line.strip() for line in raw.splitlines() if line.strip()]
                for line_number, line in enumerate(lines, 1):
                    fields = line.split()
                    try:
                        values = [float(x) for x in fields]
                        cls = values[0]
                        if len(values) < 5 or not cls.is_integer() or cls < 0:
                            raise ValueError("incorrect number of columns or class ID")
                        if any(not (-float('inf') < x < float('inf')) for x in values):
                            raise ValueError("NaN/Infinity coordinate")
                        klass = int(cls)
                        if len(values) == 5:
                            # YOLO bounding box: class x_center y_center width height
                            x, y, w, h = values[1:5]
                            if not (0 <= x <= 1 and 0 <= y <= 1 and
                                    0 < w <= 1 and 0 < h <= 1 and
                                    x-w/2 >= -1e-4 and x+w/2 <= 1+1e-4 and
                                    y-h/2 >= -1e-4 and y+h/2 <= 1+1e-4):
                                raise ValueError("bbox outside normalized image bounds")
                            bbox_count += 1
                            class_counts[klass] += 1
                            class_in_file[klass] += 1
                        elif len(values) >= 7 and (len(values)-1) % 2 == 0:
                            # Distinct format: segmentation polygon, not detection box.
                            coords = values[1:]
                            if not all(0 <= c <= 1 for c in coords):
                                raise ValueError("polygon coordinates outside 0..1")
                            polygon_count += 1
                        else:
                            raise ValueError("unsupported YOLO row format")
                    except Exception as exc:
                        bad_count += 1
                        if len(invalid_samples) < PRINT_MAX_EXAMPLES:
                            invalid_samples.append({
                                "label": label_path, "line_number": line_number,
                                "problem": str(exc)
                            })
                if bad_count:
                    kind = "invalid_or_mixed"
                elif bbox_count and polygon_count:
                    kind = "mixed_bbox_polygon"
                elif bbox_count:
                    kind = "bbox_yolo"
                elif polygon_count:
                    kind = "polygon_yolo"
            except Exception as exc:
                kind = "read_error"
                bad_count += 1
                if len(invalid_samples) < PRINT_MAX_EXAMPLES:
                    invalid_samples.append({"label": label_path, "problem": str(exc)})

        bbox_row_counts[kind] += 1
        label_rows.append({
            "clip": clip_id(label_path), "label_path": label_path,
            "label_bytes": item.file_size,
            "format": kind, "bbox_rows": bbox_count,
            "polygon_rows": polygon_count, "invalid_rows": bad_count,
            "classes_seen": ";".join(map(str, sorted(class_in_file)))
        })
        if n % 1000 == 0:
            print(f"Audited {n:,}/{len(labels):,} candidate annotation files...")

    metadata_preview = []
    for item in (json_metadata + csv_metadata)[:8]:
        detail = {"path": item.filename, "bytes": item.file_size}
        if item.file_size <= MAX_TEXT_BYTES:
            try:
                content = z.read(item).decode("utf-8-sig", errors="replace")
                if item.filename.lower().endswith(".json"):
                    parsed = json.loads(content)
                    detail["type"] = type(parsed).__name__
                    detail["top_level_keys"] = list(parsed.keys()) if isinstance(parsed, dict) else []
                else:
                    reader = csv.reader(io.StringIO(content))
                    detail["first_row"] = next(reader, [])
                    detail["total_lines"] = len(content.splitlines())
            except Exception as exc:
                detail["read_error"] = str(exc)
        metadata_preview.append(detail)

    if CHECK_FULL_CRC:
        print("Running full ZIP CRC verification; this reads/decompresses all archive members...")
        bad_member = z.testzip()
        print("Full CRC:", "PASS" if bad_member is None else f"FAIL: {bad_member}")

clips = []
for c, values in sorted(clip_counts.items()):
    clips.append({"clip": c, "images": values["images"], "videos": values["videos"],
                  "matched": values["matched"], "missing": values["missing"],
                  "ambiguous": values["ambiguous"]})

class_rows = [{"class_id": cls, "bbox_count": count}
              for cls, count in sorted(class_counts.items())]
summary = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "source_zip": str(archive_path),
    "archive_bytes": archive_path.stat().st_size,
    "total_archive_entries": len(infos),
    "images": len(images), "videos": len(videos),
    "txt_files_total": len(txt), "candidate_yolo_labels": len(labels),
    "image_label_matches": dict(match_counts),
    "annotation_formats": dict(bbox_row_counts),
    "bbox_class_counts": dict(sorted(class_counts.items())),
    "invalid_samples": invalid_samples,
    "metadata_overview": metadata_preview,
    "clip_count": len(clips),
    "full_crc_checked": CHECK_FULL_CRC,
    "elapsed_seconds": round(time.time() - started, 1),
    "note": "Archive audit only; images/videos were not extracted and no GPU training occurred."
}

dump_csv("image_label_matches.csv", image_rows,
         ["clip", "image_path", "image_size_bytes", "status", "candidate_label_count", "label_path"])
dump_csv("label_quality.csv", label_rows,
         ["clip", "label_path", "label_bytes", "format", "bbox_rows", "polygon_rows", "invalid_rows", "classes_seen"])
dump_csv("clip_summary.csv", clips,
         ["clip", "images", "videos", "matched", "missing", "ambiguous"])
dump_csv("class_distribution.csv", class_rows, ["class_id", "bbox_count"])
(output_dir / "audit_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
)

print("\n" + "=" * 74)
print("PART 1 ANNOTATION AUDIT SUMMARY")
print(f"Images: {len(images):,} | Videos: {len(videos)} | TXT files: {len(txt):,}")
print("Image-label matches:", dict(match_counts))
print("YOLO annotation formats:", dict(bbox_row_counts))
print("YOLO class-ID counts:", dict(sorted(class_counts.items())))
print("Unique clip groups:", len(clips))
print("Metadata overview:", metadata_preview)
print("First clip summaries:", clips[:PRINT_MAX_EXAMPLES])
print("Invalid example diagnostics:", invalid_samples)
print("Saved 4 CSVs and audit_summary.json to:", output_dir)
print("Time (seconds):", summary["elapsed_seconds"])
print("No extraction, training or dataset splitting performed.")
print("=" * 74)
