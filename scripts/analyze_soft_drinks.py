
from pathlib import Path
from collections import Counter

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "soft_drinks_raw"

SPLITS = ["train", "valid", "test"]

# Read class names from data.yaml
yaml_path = DATASET_DIR / "data.yaml"

class_names = []

with open(yaml_path, "r", encoding="utf-8") as file:
    lines = file.readlines()

for line in lines:
    if line.strip().startswith("names:"):
        names_text = line.split("names:", 1)[1].strip()
        class_names = eval(names_text)
        break

if not class_names:
    raise ValueError("Could not read class names from data.yaml")

class_counts = Counter()
empty_files = []
invalid_ids = []
invalid_boxes = []
total_images = 0
total_objects = 0

for split in SPLITS:
    labels_dir = DATASET_DIR / split / "labels"
    images_dir = DATASET_DIR / split / "images"

    if not labels_dir.exists():
        print(f"Missing labels folder: {labels_dir}")
        continue

    image_count = len([
        p for p in images_dir.iterdir()
        if p.is_file()
    ])

    total_images += image_count

    for label_file in labels_dir.glob("*.txt"):
        content = label_file.read_text(encoding="utf-8").strip()

        if not content:
            empty_files.append(str(label_file))
            continue

        for line_number, line in enumerate(content.splitlines(), start=1):
            values = line.split()

            if len(values) != 5:
                invalid_boxes.append(
                    f"{label_file.name}, line {line_number}: wrong format"
                )
                continue

            try:
                class_id = int(values[0])
                x, y, width, height = map(float, values[1:])
            except ValueError:
                invalid_boxes.append(
                    f"{label_file.name}, line {line_number}: non-numeric values"
                )
                continue

            if class_id < 0 or class_id >= len(class_names):
                invalid_ids.append(
                    f"{label_file.name}: class ID {class_id}"
                )
                continue

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < width <= 1
                and 0 < height <= 1
                and x - width / 2 >= -0.0001
                and y - height / 2 >= -0.0001
                and x + width / 2 <= 1.0001
                and y + height / 2 <= 1.0001
            ):
                invalid_boxes.append(
                    f"{label_file.name}, line {line_number}: invalid box"
                )
                continue

            class_counts[class_id] += 1
            total_objects += 1

print("\n========== DATASET ANALYSIS ==========")
print(f"Total images: {total_images}")
print(f"Total annotated objects: {total_objects}")
print(f"Number of classes: {len(class_names)}")

print("\n========== CLASS-WISE OBJECT COUNTS ==========")

for class_id, name in enumerate(class_names):
    print(f"{class_id:2} | {name:25} | {class_counts[class_id]}")

print("\n========== DATA QUALITY ==========")
print(f"Empty label files: {len(empty_files)}")
print(f"Invalid class IDs: {len(invalid_ids)}")
print(f"Invalid bounding boxes/labels: {len(invalid_boxes)}")

if invalid_ids:
    print("\nInvalid class ID examples:")
    for item in invalid_ids[:10]:
        print(item)

if invalid_boxes:
    print("\nInvalid bounding-box examples:")
    for item in invalid_boxes[:10]:
        print(item)

print("\nAnalysis completed.")
