
from pathlib import Path
from collections import Counter, defaultdict
import csv
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "biscuits_raw"
YAML_FILE = DATASET / "data.yaml"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

with open(YAML_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
if isinstance(names, dict):
    names = [names[i] for i in range(len(names))]

class_count = len(names)

instance_counts = Counter()
image_counts = Counter()
split_instances = defaultdict(Counter)

empty_labels = []
invalid_lines = []
invalid_class_ids = []
detection_lines = 0
segmentation_lines = 0
valid_annotations = 0
image_label_mismatches = []

total_images = 0
total_labels = 0

for split in ["train", "valid", "test"]:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = [
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    labels = list(label_dir.glob("*.txt"))

    total_images += len(images)
    total_labels += len(labels)

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    for stem in sorted(image_stems - label_stems):
        image_label_mismatches.append(
            f"{split}: image without label: {stem}"
        )

    for stem in sorted(label_stems - image_stems):
        image_label_mismatches.append(
            f"{split}: label without image: {stem}"
        )

    for label_path in labels:
        content = label_path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            empty_labels.append(f"{split}/{label_path.name}")
            continue

        classes_in_image = set()

        for line_number, line in enumerate(content.splitlines(), 1):
            parts = line.split()

            try:
                class_id = int(parts[0])
            except (ValueError, IndexError):
                invalid_lines.append(
                    f"{split}/{label_path.name}:{line_number}"
                )
                continue

            if class_id < 0 or class_id >= class_count:
                invalid_class_ids.append(
                    f"{split}/{label_path.name}:{line_number}"
                )
                continue

            try:
                values = [float(x) for x in parts[1:]]
            except ValueError:
                invalid_lines.append(
                    f"{split}/{label_path.name}:{line_number}"
                )
                continue

            if len(parts) == 5:
                detection_lines += 1

                if (
                    len(values) != 4
                    or not all(0 <= x <= 1 for x in values)
                    or values[2] <= 0
                    or values[3] <= 0
                ):
                    invalid_lines.append(
                        f"{split}/{label_path.name}:{line_number}"
                    )
                    continue

            elif len(parts) >= 7 and len(values) >= 6 and len(values) % 2 == 0:
                segmentation_lines += 1

                if not all(0 <= x <= 1 for x in values):
                    invalid_lines.append(
                        f"{split}/{label_path.name}:{line_number}"
                    )
                    continue
            else:
                invalid_lines.append(
                    f"{split}/{label_path.name}:{line_number}"
                )
                continue

            valid_annotations += 1
            instance_counts[class_id] += 1
            split_instances[split][class_id] += 1
            classes_in_image.add(class_id)

        for class_id in classes_in_image:
            image_counts[class_id] += 1


report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

report_path = report_dir / "biscuits_class_report.csv"

with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Class ID",
        "Class Name",
        "Total Objects",
        "Train Objects",
        "Valid Objects",
        "Test Objects",
        "Images Containing Class"
    ])

    for class_id, name in enumerate(names):
        writer.writerow([
            class_id,
            name,
            instance_counts[class_id],
            split_instances["train"][class_id],
            split_instances["valid"][class_id],
            split_instances["test"][class_id],
            image_counts[class_id]
        ])

print("\n========== BISCUIT DATASET ANALYSIS ==========")
print(f"Number of classes: {class_count}")
print(f"Total images: {total_images}")
print(f"Total label files: {total_labels}")
print(f"Valid annotations: {valid_annotations}")
print(f"Detection annotations: {detection_lines}")
print(f"Segmentation annotations: {segmentation_lines}")
print(f"Empty label files: {len(empty_labels)}")
print(f"Invalid annotation lines: {len(invalid_lines)}")
print(f"Invalid class IDs: {len(invalid_class_ids)}")
print(f"Image-label mismatches: {len(image_label_mismatches)}")

print("\n========== SPLIT SUMMARY ==========")
for split in ["train", "valid", "test"]:
    image_dir = DATASET / split / "images"
    count = sum(
        1 for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"{split}: {count} images")

print("\n========== CLASS DISTRIBUTION ==========")
for class_id, name in enumerate(names):
    print(
        f"{class_id:3} | {name:65} | "
        f"Objects: {instance_counts[class_id]:5} | "
        f"Images: {image_counts[class_id]:5}"
    )

print("\n========== PROBLEMS ==========")
for item in empty_labels[:20]:
    print("Empty:", item)

for item in invalid_lines[:20]:
    print("Invalid annotation:", item)

for item in invalid_class_ids[:20]:
    print("Invalid class ID:", item)

for item in image_label_mismatches[:20]:
    print("Mismatch:", item)

print(f"\nCSV report saved to: {report_path}")
print("\n========== ANALYSIS COMPLETED ==========")
