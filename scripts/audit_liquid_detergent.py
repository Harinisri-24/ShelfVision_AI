
from pathlib import Path
from collections import Counter
import yaml

ROOT = Path("datasets/liquid_detergent_raw")

with open(ROOT / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]
nc = data["nc"]

class_counts = Counter()
empty_labels = []
invalid_lines = []
missing_labels = []
missing_images = []
total_annotations = 0

for split in ["train", "valid", "test"]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = {
        p.stem: p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    }

    labels = {p.stem: p for p in label_dir.glob("*.txt")}

    for stem in images:
        if stem not in labels:
            missing_labels.append((split, stem))

    for stem in labels:
        if stem not in images:
            missing_images.append((split, stem))

    for stem, label_path in labels.items():
        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        if not lines:
            empty_labels.append((split, stem))
            continue

        for line_no, line in enumerate(lines, 1):
            parts = line.split()

            try:
                if len(parts) != 5:
                    raise ValueError("Expected 5 values")

                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]

                if not 0 <= class_id < nc:
                    raise ValueError("Invalid class ID")

                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError("Coordinates outside 0-1")

                if coords[2] <= 0 or coords[3] <= 0:
                    raise ValueError("Invalid box dimensions")

                class_counts[class_id] += 1
                total_annotations += 1

            except Exception as e:
                invalid_lines.append(
                    (split, stem, line_no, str(e))
                )

print("\n========== LIQUID DETERGENT AUDIT ==========")
print("Declared classes:", nc)
print("Total annotations:", total_annotations)
print("Empty labels:", len(empty_labels))
print("Invalid annotations:", len(invalid_lines))
print("Missing labels:", len(missing_labels))
print("Missing images:", len(missing_images))

print("\n========== CLASS ANNOTATION COUNTS ==========")

for i, name in enumerate(names):
    print(f"{i}: {name}: {class_counts[i]}")

print("\n========== EMPTY LABEL SAMPLES ==========")
for item in empty_labels[:20]:
    print(item)

print("\n========== INVALID ANNOTATION SAMPLES ==========")
for item in invalid_lines[:20]:
    print(item)
