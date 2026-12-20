
from pathlib import Path
from collections import Counter

ROOT = Path("datasets/lays_flavour_clean")

SPLITS = ["train", "valid", "test"]

CLASS_NAMES = [
    "Authentic Cheese", "Barbecue", "Balsamic - Olive Oil",
    "Black Pepper", "Cheese Stuffed Pepper", "Chicago Hot Wings",
    "Chili - Lime", "Chili Pepper Lemon", "Chili",
    "Classic Salt", "Classic", "Creamy Cheddar Cheese",
    "Creamy Cheese with Dill", "Creamy Garlic Sauce",
    "Flamin Hot Lime", "Flamin Hot Potato", "Flamin Hot",
    "French Cheese", "Honey Mustard", "Korean Kimchi Noodles",
    "Mango - Hot Spice", "Mexican Chili", "Original",
    "Salt - Vinegar", "Salt", "Sour Cream - Onion",
    "Spicy Green Pepper", "Spicy Ranch", "Texas BBQ Brisket",
    "Tomato Ketchup", "Wasabi Ginger", "White Cheddar"
]

total_images = 0
total_annotations = 0
total_empty = 0
total_invalid = 0
total_missing_labels = 0
total_missing_images = 0
class_counts = Counter()

for split in SPLITS:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    split_annotations = 0
    split_empty = 0
    split_invalid = 0

    for label_file in labels:
        try:
            lines = label_file.read_text(encoding="utf-8").splitlines()
        except Exception as error:
            print(f"UNREADABLE: {label_file} | {error}")
            split_invalid += 1
            continue

        valid_lines = 0

        for line_number, line in enumerate(lines, start=1):
            parts = line.split()

            if not parts:
                continue

            try:
                if len(parts) != 5:
                    raise ValueError("Expected 5 values")

                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if not 0 <= class_id < len(CLASS_NAMES):
                    raise ValueError("Invalid class ID")

                if not all(0 <= v <= 1 for v in (x, y, w, h)):
                    raise ValueError("Coordinate outside 0-1")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box dimensions")

                class_counts[class_id] += 1
                valid_lines += 1

            except Exception as error:
                split_invalid += 1
                print(
                    f"INVALID: {label_file.name}, "
                    f"line {line_number}: {error} | {line}"
                )

        if valid_lines == 0:
            split_empty += 1

        split_annotations += valid_lines

    print(f"\n========== {split.upper()} ==========")
    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Missing images: {len(missing_images)}")
    print(f"Empty labels: {split_empty}")
    print(f"Valid annotations: {split_annotations}")
    print(f"Invalid annotations: {split_invalid}")

    total_images += len(images)
    total_annotations += split_annotations
    total_empty += split_empty
    total_invalid += split_invalid
    total_missing_labels += len(missing_labels)
    total_missing_images += len(missing_images)

print("\n========== CLASS-WISE ANNOTATION COUNTS ==========")

for class_id, class_name in enumerate(CLASS_NAMES):
    print(f"{class_id:2d} | {class_name}: {class_counts[class_id]}")

print("\n========== FINAL DATASET AUDIT ==========")
print(f"Total images: {total_images}")
print(f"Total annotations: {total_annotations}")
print(f"Empty label files: {total_empty}")
print(f"Invalid annotations: {total_invalid}")
print(f"Missing labels: {total_missing_labels}")
print(f"Missing images: {total_missing_images}")
print(f"Classes: {len(CLASS_NAMES)}")
