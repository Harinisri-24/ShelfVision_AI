
from pathlib import Path
import random
import yaml
import cv2

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "biscuits_clean"
OUTPUT = DATASET / "biscuits_preview"

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(DATASET / "data.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]

random.seed(42)
samples = []

for split in ["train", "valid", "test"]:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    for image_path in image_dir.iterdir():
        if not image_path.is_file():
            continue

        label_path = label_dir / (image_path.stem + ".txt")

        if label_path.exists() and label_path.stat().st_size > 0:
            samples.append((image_path, label_path, split))

selected = random.sample(samples, min(12, len(samples)))

print("Images available:", len(samples))
print("Generating 12 previews...\n")

for index, (image_path, label_path, split) in enumerate(selected, 1):
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]
    object_count = 0

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            print("Unexpected annotation:", label_path.name)
            continue

        class_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])

        if not 0 <= class_id < len(names):
            print("Invalid class ID:", class_id)
            continue

        x1 = int((cx - bw / 2) * width)
        y1 = int((cy - bh / 2) * height)
        x2 = int((cx + bw / 2) * width)
        y2 = int((cy + bh / 2) * height)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        label = str(names[class_id])

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            image, label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (0, 255, 255), 1
        )

        object_count += 1

    output_path = OUTPUT / f"preview_{index:02d}.jpg"
    cv2.imwrite(str(output_path), image)

    print(
        f"Preview {index:02d} | "
        f"Split: {split} | Objects: {object_count}"
    )

print("\nPreview generation completed.")
print("Output folder:", OUTPUT)
