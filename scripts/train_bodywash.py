
from pathlib import Path
from ultralytics import YOLO
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = PROJECT_ROOT / "datasets" / "bodywash_clean" / "data.yaml"

RUN_NAME = "bodywash_yolov8n"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "detect" / RUN_NAME

MODEL_DIR = PROJECT_ROOT / "models" / "bodywash"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Starting Body-Wash YOLOv8n training...")
print(f"Dataset: {DATA_YAML}")

model = YOLO("yolov8n.pt")

results = model.train(
    data=str(DATA_YAML),
    epochs=40,
    imgsz=512,
    batch=4,
    device="cpu",
    workers=2,
    patience=10,
    project=str(PROJECT_ROOT / "runs" / "detect"),
    name=RUN_NAME,
    exist_ok=False,
    plots=True,
    verbose=True
)

best_weights = OUTPUT_DIR / "weights" / "best.pt"
last_weights = OUTPUT_DIR / "weights" / "last.pt"

if not best_weights.exists():
    raise FileNotFoundError(f"Best weights not found: {best_weights}")

shutil.copy2(best_weights, MODEL_DIR / "best.pt")

if last_weights.exists():
    shutil.copy2(last_weights, MODEL_DIR / "last.pt")

print("\nBODY-WASH TRAINING COMPLETED")
print(f"Best model: {MODEL_DIR / 'best.pt'}")
print(f"Last model: {MODEL_DIR / 'last.pt'}")
