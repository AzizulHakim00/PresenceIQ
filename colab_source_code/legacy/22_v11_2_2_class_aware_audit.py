
# =============================================================================
# PRESENCEIQ V11.2.2 | CANDIDATE CLASS-AWARE TRACK AUDIT
# ONE CELL | DRIVE MOUNTED | NO GPU | NO MODEL INFERENCE
# =============================================================================

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

from pathlib import Path
import csv, json, statistics
from collections import Counter, defaultdict

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")

V10 = ROOT / "training_runs/v10_yolo11n_bytetrack_demo/sample_video_00"
V11 = ROOT / "training_runs/v11_1_tracking_reliability_audit/sample_video_00"

DET = V10 / "v10_track_detections.csv"
CAND = V11 / "v11_1_possible_id_fragmentation_candidates.csv"

OUT = ROOT / "reports/v11_2_2_candidate_class_audit"
OUT.mkdir(parents=True, exist_ok=True)

assert DET.exists(), f"Missing: {DET}"
assert CAND.exists(), f"Missing: {CAND}"

def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

def integer(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None

# Read candidate IDs
with CAND.open(encoding="utf-8-sig", newline="") as f:
    candidates = list(csv.DictReader(f))

candidate_ids = set()
for c in candidates:
    candidate_ids.add(str(c["earlier_track_id"]))
    candidate_ids.add(str(c["later_track_id"]))

records = defaultdict(list)

# Read only relevant detections from V10
with DET.open(encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        tid = str(r.get("track_id", "")).strip()
        if tid not in candidate_ids:
            continue

        records[tid].append({
            "track_id": tid,
            "class_id": r.get("class_id", ""),
            "class_name": r.get("class_name", ""),
            "confidence": number(r.get("confidence")),
            "processed_frame": integer(r.get("processed_frame")),
            "source_frame": integer(r.get("source_frame")),
            "timestamp_sec": number(r.get("timestamp_sec")),
            "x1": number(r.get("x1")),
            "y1": number(r.get("y1")),
            "x2": number(r.get("x2")),
            "y2": number(r.get("y2"))
        })

summary_rows = []
detail_rows = []

for tid in sorted(candidate_ids, key=lambda x: int(x) if x.isdigit() else x):
    rows = records.get(tid, [])

    classes = Counter(
        (str(r["class_id"]), str(r["class_name"]))
        for r in rows
    )

    confidences = [
        r["confidence"] for r in rows
        if r["confidence"] is not None
    ]

    frames = [
        r["processed_frame"] for r in rows
        if r["processed_frame"] is not None
    ]

    areas = []
    for r in rows:
        if all(r[k] is not None for k in ("x1", "y1", "x2", "y2")):
            areas.append(
                max(0, r["x2"] - r["x1"]) *
                max(0, r["y2"] - r["y1"])
            )

    summary_rows.append({
        "track_id": tid,
        "detection_count": len(rows),
        "class_distribution": json.dumps(
            {f"{a}:{b}": n for (a, b), n in classes.items()}
        ),
        "unique_classes": len(classes),
        "mean_confidence": round(statistics.mean(confidences), 5)
            if confidences else "",
        "min_confidence": round(min(confidences), 5)
            if confidences else "",
        "max_confidence": round(max(confidences), 5)
            if confidences else "",
        "first_processed_frame": min(frames) if frames else "",
        "last_processed_frame": max(frames) if frames else "",
        "median_bbox_area_pixels": round(statistics.median(areas), 2)
            if areas else "",
        "class_consistency": "CONSISTENT" if len(classes) <= 1 else "MIXED"
    })

    detail_rows.extend(rows)

# Save track-level summary
summary_path = OUT / "candidate_track_class_summary.csv"
with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)

# Save original detection records for these IDs
detail_path = OUT / "candidate_track_detection_details.csv"
with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
    writer.writeheader()
    writer.writerows(detail_rows)

# Compare candidate pairs
pair_rows = []
for c in candidates:
    a = str(c["earlier_track_id"])
    b = str(c["later_track_id"])

    sa = next((r for r in summary_rows if r["track_id"] == a), {})
    sb = next((r for r in summary_rows if r["track_id"] == b), {})

    pair_rows.append({
        "earlier_track": a,
        "later_track": b,
        "earlier_class": sa.get("class_distribution", ""),
        "later_class": sb.get("class_distribution", ""),
        "earlier_observations": sa.get("detection_count", 0),
        "later_observations": sb.get("detection_count", 0),
        "earlier_mean_confidence": sa.get("mean_confidence", ""),
        "later_mean_confidence": sb.get("mean_confidence", ""),
        "same_class_distribution": (
            sa.get("class_distribution") == sb.get("class_distribution")
        ),
        "manual_visual_review": "PENDING"
    })

pair_path = OUT / "candidate_pair_comparison.csv"
with pair_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
    writer.writeheader()
    writer.writerows(pair_rows)

report = {
    "version": "V11.2.2",
    "candidate_track_ids": sorted(candidate_ids),
    "candidate_tracks_found": len(summary_rows),
    "candidate_pairs": pair_rows,
    "interpretation": (
        "Class and confidence audit only. Class labels must be interpreted "
        "using the model's verified class mapping. No IDs are merged."
    ),
    "outputs": {
        "track_summary": str(summary_path),
        "detection_details": str(detail_path),
        "pair_comparison": str(pair_path)
    }
}

json_path = OUT / "v11_2_2_audit_summary.json"
json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n" + "=" * 70)
print("PRESENCEIQ V11.2.2 | CLASS-AWARE AUDIT COMPLETE")
print("=" * 70)

for r in summary_rows:
    print(
        f"ID {r['track_id']} | "
        f"Detections: {r['detection_count']} | "
        f"Classes: {r['class_distribution']} | "
        f"Mean confidence: {r['mean_confidence']}"
    )

print("\nCANDIDATE PAIR COMPARISON")
for r in pair_rows:
    print(r)

print("\nSaved reports:", OUT)
print("No ID merging or retraining performed.")
