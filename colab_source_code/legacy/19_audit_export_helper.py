
from google.colab import drive, files
from pathlib import Path

drive.mount('/content/drive', force_remount=False)

folder = Path(
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "training_runs/v11_1_tracking_reliability_audit/sample_video_00"
)

zip_path = folder / "PresenceIQ_V11_1_Tracking_Reliability_Audit.zip"

if not zip_path.exists():
    raise FileNotFoundError(f"Results ZIP missing: {zip_path}")

print("V11.1 result package found.")
print("Size:", round(zip_path.stat().st_size / 1024, 2), "KB")

files.download(str(zip_path))
