
from pathlib import Path
import random
import yaml
import cv2

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "biscuits_raw"
OUTPUT = DATASET / "biscuits_preview"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SAMPLE_COUNT = 12
RANDOM_SEED = 42

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(DATASET / "data.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]

if isinstance(names, dict):
    names = [names[i] for i in range(len(names))]

samples = []

for split in ["train", "valid", "test"]:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    for image_path in image_dir.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = label_dir / (image_path.stem + ".txt")

        if label_path.exists() and label_path.stat().st_size > 0:
            samples.append((image_path, label_path, split))

random.seed(RANDOM_SEED)
selected = random.sample(samples, min(SAMPLE_COUNT, len(samples)))

print(f"Images available for preview: {len(samples)}")
print(f"Generating {len(selected)} preview images...\n")

for index, (image_path, label_path, split) in enumerate(selected, 1):

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path.name}")
        continue

    height, width = image.shape[:2]
    object_count = 0
    invalid_count = 0

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) < 5:
            invalid_count += 1
            continue

        try:
            class_id = int(parts[0])
            values = [float(x) for x in parts[1:]]
        except ValueError:
            invalid_count += 1
            continue

        if class_id < 0 or class_id >= len(names):
            invalid_count += 1
            continue

        label = str(names[class_id])

        # YOLO bounding box
        if len(values) == 4:
            x_center, y_center, box_width, box_height = values

            x1 = int((x_center - box_width / 2) * width)
            y1 = int((y_center - box_height / 2) * height)
            x2 = int((x_center + box_width / 2) * width)
            y2 = int((y_center + box_height / 2) * height)

            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))

            if x2 <= x1 or y2 <= y1:
                invalid_count += 1
                continue

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image, label,
                (x1, max(20, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 2
            )

        # YOLO segmentation polygon
        elif len(values) >= 6 and len(values) % 2 == 0:
            points = []

            for i in range(0, len(values), 2):
                x = int(values[i] * width)
                y = int(values[i + 1] * height)
                points.append([x, y])

            polygon = __import__("numpy").array(
                points, dtype="int32"
            )

            cv2.polylines(
                image, [polygon], True,
                (0, 255, 0), 2
            )

            x, y = points[0]
            cv2.putText(
                image, label,
                (x, max(20, y - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 2
            )

        else:
            invalid_count += 1
            continue

        object_count += 1

    output_path = OUTPUT / f"preview_{index:02d}.jpg"
    cv2.imwrite(str(output_path), image)

    print(
        f"Preview {index:02d}: {image_path.name} | "
        f"Split: {split} | Objects: {object_count} | "
        f"Invalid: {invalid_count}"
    )

print("\n========== PREVIEW COMPLETED ==========")
print(f"Preview folder: {OUTPUT}")
