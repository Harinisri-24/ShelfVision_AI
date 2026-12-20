
from pathlib import Path
from collections import Counter
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "liquid_detergent_clean_v1"

with open(DATASET / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
nc = config["nc"]

print("========== DATASET VALIDATION ==========")
print("Number of classes:", nc)
print("Class names:", len(names))

errors = []
total_images = 0
total_annotations = 0

for split in ["train", "valid", "test"]:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    counts = Counter()
    split_annotations = 0

    for label in labels:
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()

            if len(parts) != 5:
                errors.append(f"Invalid row: {label.name}")
                continue

            try:
                class_id = int(parts[0])
                coords = list(map(float, parts[1:]))
            except ValueError:
                errors.append(f"Invalid values: {label.name}")
                continue

            if not 0 <= class_id < nc:
                errors.append(f"Invalid class ID: {label.name}")
                continue

            if not all(0 <= v <= 1 for v in coords):
                errors.append(f"Invalid coordinates: {label.name}")
                continue

            counts[class_id] += 1
            split_annotations += 1

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Annotations:", split_annotations)
    print("Missing labels:", len(missing_labels))
    print("Missing images:", len(missing_images))

    total_images += len(images)
    total_annotations += split_annotations

print("\n========== CLASS COUNTS ==========")

for class_id, name in enumerate(names):
    print(f"{class_id}: {name}")

print("\nTotal images:", total_images)
print("Total annotations:", total_annotations)
print("Validation errors:", len(errors))

for error in errors[:20]:
    print(error)

if not errors:
    print("\nStructural validation passed.")
