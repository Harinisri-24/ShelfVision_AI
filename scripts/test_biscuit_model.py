
from ultralytics import YOLO
from pathlib import Path

# Load trained model
model = YOLO("models/biscuits/best.pt")

# Test dataset
source_path = "datasets/biscuits_balanced_3000_v2/test/images"

# Run predictions
results = model.predict(
    source=source_path,
    imgsz=640,
    conf=0.25,
    device="cpu",
    save=True,
    save_txt=True,
    project="runs/predict",
    name="biscuit_test",
    exist_ok=True
)

print("\n========== BISCUIT TEST RESULTS ==========")

for result in results:
    print(f"\nImage: {Path(result.path).name}")

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            print(
                f"Product: {class_name} | "
                f"Confidence: {confidence:.2f}"
            )

print("\nTesting completed!")
print("Results saved in runs/predict/biscuit_test")
