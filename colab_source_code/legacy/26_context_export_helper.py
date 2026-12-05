
from google.colab import drive, files
from pathlib import Path

drive.mount("/content/drive", force_remount=False)

zip_path = Path(
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "training_runs/v11_2_4_context_aware_verification/"
    "sample_video_00/PresenceIQ_V11_2_4_Context_Verification.zip"
)

if not zip_path.exists():
    raise FileNotFoundError(f"ZIP not found: {zip_path}")

size_mb = zip_path.stat().st_size / (1024 * 1024)

print("PRESENCEIQ V11.2.4 DOWNLOAD")
print(f"File: {zip_path.name}")
print(f"Size: {size_mb:.2f} MB")
print("Starting download...")

files.download(str(zip_path))
