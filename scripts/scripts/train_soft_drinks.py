
from pathlib import Path
from ultralytics import YOLO
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_YAML = (
    PROJECT_DIR / "datasets" / "soft_drinks_clean" / "data.yaml"
)

if not DATASET_YAML.exists():
    raise FileNotFoundError(
        f"Dataset configuration not found: {DATASET_YAML}"
    )

print("========== TRAINING CONFIGURATION ==========")
print("Dataset:", DATASET_YAML)
print("Device: CPU")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# Load pretrained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Start training
results = model.train(
    data=str(DATASET_YAML),
    epochs=30,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=2,
    patience=10,
    project=str(PROJECT_DIR / "runs" / "detect"),
    name="soft_drinks_yolov8n",
    exist_ok=True,
    save=True,
    plots=True,
    verbose=True
)

print("\n========== TRAINING COMPLETED ==========")

best_model = (
    PROJECT_DIR
    / "runs"
    / "detect"
    / "soft_drinks_yolov8n"
    / "weights"
    / "best.pt"
)

last_model = (
    PROJECT_DIR
    / "runs"
    / "detect"
    / "soft_drinks_yolov8n"
    / "weights"
    / "last.pt"
)

print("Best model:", best_model)
print("Best model exists:", best_model.exists())
print("Last model exists:", last_model.exists())
