
from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = ROOT / "datasets" / "liquid_detergent_clean_v1" / "data.yaml"

print("========== LIQUID DETERGENT TRAINING ==========")
print("Dataset:", DATA_YAML)
print("PyTorch version:", torch.__version__)
print("Training device: CPU")

model = YOLO("yolov8n.pt")

model.train(
    data=str(DATA_YAML),
    epochs=40,
    imgsz=512,
    batch=4,
    device="cpu",
    workers=2,
    patience=10,
    pretrained=True,
    project=str(ROOT / "runs" / "detect"),
    name="liquid_detergent_yolov8n_v1",
    exist_ok=True,
    plots=True,
    save=True,
    verbose=True
)

print("\n========== TRAINING COMPLETED ==========")

best_model = (
    ROOT / "runs" / "detect" /
    "liquid_detergent_yolov8n_v1" / "weights" / "best.pt"
)

if best_model.exists():
    destination = ROOT / "models" / "liquid_detergent"
    destination.mkdir(parents=True, exist_ok=True)

    import shutil
    shutil.copy2(best_model, destination / "best.pt")

    print("Best model saved to:", destination / "best.pt")
else:
    print("Best model file was not found. Check the training output.")
