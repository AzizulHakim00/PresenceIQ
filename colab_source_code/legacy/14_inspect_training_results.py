
from google.colab import drive
from pathlib import Path
import json

drive.mount("/content/drive")

path = Path(
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "reports/v9_1_test_evaluation/"
    "v9_1_official_test_metrics.json"
)

if not path.exists():
    raise FileNotFoundError(f"Saved test results not found: {path}")

data = json.loads(path.read_text())
metrics = data["metrics"]

print("PRESENCEIQ — SAVED TEST RESULTS")
print("Images:", data["test_images"])

for name, value in metrics["overall"].items():
    if isinstance(value, (int, float)):
        print(f"{name}: {value * 100:.2f}%")

for cls in metrics["per_class"]:
    print(
        cls["class_name"],
        f"AP50: {cls['mAP50'] * 100:.2f}%",
        f"AP50-95: {cls['mAP50_95'] * 100:.2f}%"
    )
