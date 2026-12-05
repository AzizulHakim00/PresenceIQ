from google.colab import drive, files
import os

# Mount Google Drive
drive.mount('/content/drive')

# V11.3 results ZIP
zip_path = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "training_runs/v11_3_full_video_tracking/"
    "run_b0551157b9f1/"
    "PresenceIQ_V11_3_Full_Video_Tracking_Results.zip"
)

# Verify and download
if os.path.exists(zip_path):
    print("ZIP found!")
    print(f"File size: {os.path.getsize(zip_path) / (1024**2):.2f} MB")
    files.download(zip_path)
else:
    print("ZIP not found. Searching for the results ZIP...")
    import glob
    matches = glob.glob(
        "/content/drive/MyDrive/PresenceIQ/**/"
        "PresenceIQ_V11_3_Full_Video_Tracking_Results.zip",
        recursive=True
    )
    if matches:
        files.download(matches[0])
    else:
        print("Results ZIP does not exist in the specified Drive folder.")