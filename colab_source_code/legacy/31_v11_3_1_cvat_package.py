
# PRESENCEIQ V11.3.1 | W1 CVAT ANNOTATION PACKAGE
# Single cell | Drive mounted | ZIP download

from google.colab import drive, files
from pathlib import Path
import csv, zipfile, shutil

drive.mount('/content/drive', force_remount=False)

BASE = Path(
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "reports/v11_3_1_manual_tracking_benchmark"
)

OUT = Path("/content/PresenceIQ_W1_CVAT_Task_Pack")
OUT.mkdir(parents=True, exist_ok=True)

# Required source files
video = BASE / "annotation_videos/W1_annotation_clip.mp4"
sheet = BASE / "contact_sheets/W1_contact_sheet.jpg"
manifest = BASE / "frame_manifest.csv"
template = BASE / "manual_annotations_template.csv"

for p in [video, sheet, manifest, template]:
    if not p.is_file():
        raise FileNotFoundError(f"Missing required file: {p}")

# Copy W1 video and contact sheet
shutil.copy2(video, OUT / video.name)
shutil.copy2(sheet, OUT / sheet.name)

# Keep only W1 manifest rows
with open(manifest, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
    fields = list(rows[0].keys()) if rows else []

w1_rows = [r for r in rows if r["window_id"] == "W1"]

with open(OUT / "W1_frame_manifest.csv", "w",
          newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(w1_rows)

# Keep only W1 blank annotation rows
with open(template, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
    fields = list(rows[0].keys()) if rows else []

w1_rows = [r for r in rows if r["window_id"] == "W1"]

with open(OUT / "W1_manual_annotations_template.csv", "w",
          newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(w1_rows)

instructions = """
PRESENCEIQ W1 MANUAL TRACKING ANNOTATION

1. Open https://www.cvat.ai/
2. Create a new task named PresenceIQ_W1_GroundTruth.
3. Add one label: person.
4. Upload W1_annotation_clip.mp4.
5. Use video interpolation / Track mode.
6. Assign one persistent ID to each visible person.
7. Correct bounding boxes whenever interpolation is inaccurate.
8. Annotate independently. Do not use predicted IDs.
9. Save your annotations.
10. Export task dataset in CVAT for video format.

IMPORTANT:
- Keep IDs consistent throughout W1.
- Do not reuse IDs from other windows.
- Do not guess identities when visibility is ambiguous.
- Export the ZIP containing annotations.xml.
"""

(OUT / "ANNOTATION_INSTRUCTIONS.txt").write_text(
    instructions, encoding="utf-8"
)

# Create downloadable ZIP
zip_path = Path("/content/PresenceIQ_W1_CVAT_Task_Pack.zip")

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.iterdir():
        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(zip_path) as z:
    assert z.testzip() is None

print("=" * 60)
print("PRESENCEIQ W1 ANNOTATION PACKAGE READY")
print("Video:", video.stat().st_size / (1024**2), "MB")
print("Frames:", len(w1_rows))
print("ZIP:", zip_path)
print("ZIP integrity: PASS")
print("=" * 60)

files.download(str(zip_path))
