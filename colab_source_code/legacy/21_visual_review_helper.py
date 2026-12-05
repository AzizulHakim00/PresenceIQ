
from pathlib import Path
from google.colab import drive, files
from IPython.display import display, Image
import pandas as pd

drive.mount('/content/drive', force_remount=False)

OUT = Path(
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "training_runs/v11_2_visual_track_verification/sample_video_00"
)

# 1. Display fragmentation candidates
frag_csv = OUT / "v11_2_fragmentation_review_template.csv"
frag = pd.read_csv(frag_csv)

print("=" * 65)
print("PRESENCEIQ | FRAGMENTATION CANDIDATES")
print("=" * 65)
display(frag)

# 2. Display fragmentation contact sheet
frag_image = OUT / "v11_2_fragmentation_candidates_contact_sheet.jpg"

print("\nFRAGMENTATION VISUAL COMPARISON")
if frag_image.exists():
    display(Image(filename=str(frag_image)))
else:
    print("Fragmentation contact sheet not found.")

# 3. Display all eight review tracks
all_image = OUT / "v11_2_all_review_frames_contact_sheet.jpg"

print("\nALL TRACK REVIEW FRAMES")
if all_image.exists():
    display(Image(filename=str(all_image)))
else:
    print("All-review contact sheet not found.")

# 4. Display manual review template
review_csv = OUT / "v11_2_visual_frame_review_template.csv"
review = pd.read_csv(review_csv)

print("\nMANUAL FRAME REVIEW")
display(review)

# 5. Download review templates
print("\nDownloading review templates...")
files.download(str(frag_csv))
files.download(str(review_csv))

print("\nV11.2.1 VISUAL REVIEW PREPARATION COMPLETE")
