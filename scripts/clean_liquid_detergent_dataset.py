
import csv
import shutil
from pathlib import Path
from collections import Counter

import yaml

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "datasets" / "liquid_detergent_raw"
SELECTION = ROOT / "datasets" / "liquid_detergent_auto_selection.csv"
OUTPUT = ROOT / "datasets" / "liquid_detergent_clean_v1"

SPLITS = ["train", "valid", "test"]
EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]

# Prevent accidental overwriting
if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise SystemExit(
        f"Output folder already contains files:\n{OUTPUT}\n"
        "Rename or remove it before running this script again."
    )

# Load class-selection decisions
selected = {}

with open(SELECTION, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["Automatic Decision"].strip().upper() == "KEEP":
            old_id = int(row["Class ID"])
            selected[old_id] = row["Class Name"].strip()

if not selected:
    raise SystemExit("No KEEP classes found in selection CSV.")

# Create consecutive class IDs
old_ids = sorted(selected)

id_mapping = {
    old_id: new_id
    for new_id, old_id in enumerate(old_ids)
}

new_names = [selected[class_id] for class_id in old_ids]

print("Selected classes:", len(new_names))

for old_id, new_id in id_mapping.items():
    print(f"{old_id} -> {new_id}: {selected[old_id]}")

total_images = 0
total_annotations = 0
class_counts = Counter()

for split in SPLITS:
    source_images = SOURCE / split / "images"
    source_labels = SOURCE / split / "labels"

    output_images = OUTPUT / split / "images"
    output_labels = OUTPUT / split / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    split_images = 0
    split_annotations = 0

    for label_file in sorted(source_labels.glob("*.txt")):
        selected_lines = []

        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                old_id = int(float(parts[0]))
                coordinates = list(map(float, parts[1:]))
            except ValueError:
                continue

            if old_id not in id_mapping:
                continue

            if not all(0 <= value <= 1 for value in coordinates):
                continue

            new_id = id_mapping[old_id]

            selected_lines.append(
                str(new_id) + " " +
                " ".join(f"{value:.6f}" for value in coordinates)
            )

            class_counts[new_id] += 1

        # Do not copy images without selected objects
        if not selected_lines:
            continue

        image_path = next(
            (
                source_images / f"{label_file.stem}{ext}"
                for ext in EXTENSIONS
                if (source_images / f"{label_file.stem}{ext}").exists()
            ),
            None
        )

        if image_path is None:
            print("WARNING: Missing image:", label_file.name)
            continue

        shutil.copy2(
            image_path,
            output_images / image_path.name
        )

        (output_labels / label_file.name).write_text(
            "\n".join(selected_lines) + "\n",
            encoding="utf-8"
        )

        split_images += 1
        split_annotations += len(selected_lines)

    total_images += split_images
    total_annotations += split_annotations

    print(f"\n{split.upper()}")
    print("Images:", split_images)
    print("Annotations:", split_annotations)

# Generate YOLO data.yaml
yaml_data = {
    "path": str(OUTPUT.resolve()).replace("\\", "/"),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(new_names),
    "names": new_names
}

with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(
        yaml_data,
        f,
        sort_keys=False,
        allow_unicode=True
    )

print("\n========== CLEAN DATASET SUMMARY ==========")
print("Classes:", len(new_names))
print("Images:", total_images)
print("Annotations:", total_annotations)

print("\nCLASS ANNOTATION COUNTS")
for class_id, name in enumerate(new_names):
    print(f"{class_id}: {name}: {class_counts[class_id]}")

print("\nClean dataset created:")
print(OUTPUT)
