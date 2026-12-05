
# ============================================================
# PRESENCEIQ | V7.1 VISUAL REVIEW FILES | ZIP + DOWNLOAD
# One Colab cell | Google Drive | No dataset re-download
# ============================================================

from google.colab import drive, files
from pathlib import Path
import zipfile

# 1. Mount Google Drive
drive.mount("/content/drive", force_remount=False)

# 2. Source folder
SOURCE = Path(
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "reports/part1_preparation_v7_1"
)

# 3. Files to collect
REQUIRED_FILES = [
    "yolo_class_0_visual_review.jpg",
    "yolo_class_1_visual_review.jpg",
    "yolo_class_2_visual_review.jpg",
    "yolo_class_3_visual_review.jpg",
    "yolo_class_4_visual_review.jpg",
    "yolo_class_5_visual_review.jpg",
    "numeric_class_geometry.csv",
]

# 4. Output ZIP
ZIP_PATH = Path("/content/PresenceIQ_V7_1_Visual_Review.zip")

print("=" * 65)
print("PRESENCEIQ | VISUAL REVIEW ZIP EXPORT")
print("=" * 65)

# 5. Check files before creating ZIP
missing = [name for name in REQUIRED_FILES
           if not (SOURCE / name).is_file()]

if missing:
    print("Missing files:")
    for name in missing:
        print(" -", name)
    raise FileNotFoundError(
        "Some files are missing. Check the V7.1 output folder."
    )

# 6. Create ZIP containing the seven requested files
with zipfile.ZipFile(
    ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED
) as z:
    for name in REQUIRED_FILES:
        path = SOURCE / name
        z.write(path, arcname=name)
        print(f"[ADDED] {name}")

# 7. Verify ZIP integrity
with zipfile.ZipFile(ZIP_PATH, "r") as z:
    bad_file = z.testzip()
    if bad_file is not None:
        raise RuntimeError(f"ZIP verification failed: {bad_file}")
    count = len(z.namelist())

print("\n" + "=" * 65)
print("EXPORT SUCCESS")
print("Total files:", count)
print("ZIP:", ZIP_PATH)
print("ZIP size:", round(ZIP_PATH.stat().st_size / 1024**2, 2), "MB")
print("Integrity: PASSED")
print("=" * 65)

# 8. Automatically download ZIP to your computer
files.download(str(ZIP_PATH))
