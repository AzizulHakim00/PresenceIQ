
# ============================================================
# PRESENCEIQ V11 | DOWNLOAD ALL CSV FILES
# Google Colab - Single Cell
# ============================================================

from google.colab import drive, files
from pathlib import Path
import zipfile
from datetime import datetime

drive.mount('/content/drive', force_remount=False)

ROOT = Path(
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "training_runs/v11_temporal_presence_demo"
)

# Automatically locate completed V11 output
folders = sorted(
    ROOT.glob("sample_video_*"),
    key=lambda p: p.stat().st_mtime if p.is_dir() else 0,
    reverse=True
)

if not folders:
    raise FileNotFoundError(
        f"No V11 output folders found: {ROOT}"
    )

V11_DIR = folders[0]

# Collect every CSV recursively
csv_files = sorted(V11_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found inside {V11_DIR}. "
        "Check whether V11 completed successfully."
    )

# Create ZIP
zip_path = V11_DIR / "PresenceIQ_V11_All_CSV_Reports.zip"

with zipfile.ZipFile(
    zip_path, "w", compression=zipfile.ZIP_DEFLATED
) as z:
    for csv_file in csv_files:
        z.write(
            csv_file,
            arcname=csv_file.relative_to(V11_DIR)
        )

print("=" * 60)
print("PRESENCEIQ V11 | CSV EXPORT COMPLETE")
print("=" * 60)
print("Source:", V11_DIR)
print("CSV files:", len(csv_files))

for f in csv_files:
    print(f"  {f.name} | {f.stat().st_size / 1024:.2f} KB")

print("-" * 60)
print("ZIP:", zip_path)
print("ZIP size:", round(zip_path.stat().st_size / 1024, 2), "KB")
print("=" * 60)

# Download directly to your computer
files.download(str(zip_path))
