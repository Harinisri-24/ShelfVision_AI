
from pathlib import Path
from collections import Counter, defaultdict
import shutil
import csv
import yaml

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "datasets" / "biscuits_raw"
OUTPUT = ROOT / "datasets" / "biscuits_clean"

MIN_IMAGES_PER_CLASS = 50

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Rename or inspect it before running again."
    )

with open(SOURCE / "data.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

original_names = config["names"]

if isinstance(original_names, dict):
    original_names = [
        original_names[i] for i in range(len(original_names))
    ]

class_total_images = Counter()
class_split_images = defaultdict(Counter)
records = []

print("Reading and validating original annotations...")

for split in ["train", "valid", "test"]:
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    images = sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in images:
        label_path = label_dir / (image_path.stem + ".txt")

        # Exclude images without matching labels.
        if not label_path.exists():
            continue

        content = label_path.read_text(
            encoding="utf-8"
        ).strip()

        # Exclude empty-label images.
        if not content:
            continue

        objects = []
        classes_in_image = set()

        for line_number, line in enumerate(content.splitlines(), 1):
            parts = line.split()

            try:
                class_id = int(parts[0])
                values = [float(v) for v in parts[1:]]
            except (ValueError, IndexError):
                raise ValueError(
                    f"Invalid annotation: {label_path}, line {line_number}"
                )

            if not 0 <= class_id < len(original_names):
                raise ValueError(
                    f"Invalid class ID in {label_path}, line {line_number}"
                )

            # Standard YOLO bounding box.
            if len(values) == 4:
                cx, cy, bw, bh = values

                if not all(0 <= v <= 1 for v in values):
                    raise ValueError(f"Invalid coordinates: {label_path}")

                if bw <= 0 or bh <= 0:
                    raise ValueError(f"Invalid box size: {label_path}")

                x1 = max(0.0, cx - bw / 2)
                y1 = max(0.0, cy - bh / 2)
                x2 = min(1.0, cx + bw / 2)
                y2 = min(1.0, cy + bh / 2)

            # YOLO segmentation polygon converted to a box.
            elif len(values) >= 6 and len(values) % 2 == 0:
                if not all(0 <= v <= 1 for v in values):
                    raise ValueError(f"Invalid polygon: {label_path}")

                xs = values[0::2]
                ys = values[1::2]

                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)

            else:
                raise ValueError(
                    f"Unsupported annotation format: {label_path}, "
                    f"line {line_number}"
                )

            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid bounding box: {label_path}")

            box = [
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                x2 - x1,
                y2 - y1
            ]

            objects.append((class_id, box))
            classes_in_image.add(class_id)

        if not objects:
            continue

        for class_id in classes_in_image:
            class_total_images[class_id] += 1
            class_split_images[split][class_id] += 1

        records.append(
            (split, image_path, objects)
        )

# Select classes based on image coverage.
retained_old_ids = []

for class_id, name in enumerate(original_names):
    normalized = str(name).lower().replace(" ", "_")

    is_generic = normalized.startswith("others_competitors")
    enough_images = (
        class_total_images[class_id] >= MIN_IMAGES_PER_CLASS
    )

    if enough_images and not is_generic:
        retained_old_ids.append(class_id)

# Create new class IDs.
old_to_new = {
    old_id: new_id
    for new_id, old_id in enumerate(retained_old_ids)
}

new_names = [
    original_names[old_id]
    for old_id in retained_old_ids
]

print("\n========== CLASS SELECTION ==========")
print("Original classes:", len(original_names))
print("Retained classes:", len(new_names))
print("Excluded classes:", len(original_names) - len(new_names))

print("\nRetained class names:")
for new_id, old_id in enumerate(retained_old_ids):
    print(
        f"{new_id:3} | {original_names[old_id]} | "
        f"Images: {class_total_images[old_id]}"
    )

# Create clean dataset folders.
for split in ["train", "valid", "test"]:
    (OUTPUT / split / "images").mkdir(
        parents=True, exist_ok=True
    )
    (OUTPUT / split / "labels").mkdir(
        parents=True, exist_ok=True
    )

image_summary = Counter()
object_summary = Counter()
empty_after_filter = 0

print("\nCreating cleaned dataset...")

for split, image_path, objects in records:
    retained_objects = [
        (old_to_new[class_id], box)
        for class_id, box in objects
        if class_id in old_to_new
    ]

    # Do not keep images without retained product annotations.
    if not retained_objects:
        empty_after_filter += 1
        continue

    destination_image = (
        OUTPUT / split / "images" / image_path.name
    )

    destination_label = (
        OUTPUT / split / "labels" / (image_path.stem + ".txt")
    )

    shutil.copy2(image_path, destination_image)

    with open(destination_label, "w", encoding="utf-8") as f:
        for new_id, box in retained_objects:
            values = " ".join(f"{v:.6f}" for v in box)
            f.write(f"{new_id} {values}\n")

    image_summary[split] += 1
    object_summary[split] += len(retained_objects)

# Write new data.yaml.
yaml_data = {
    "path": OUTPUT.resolve().as_posix(),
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

# Generate a class report.
report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

with open(
    report_dir / "biscuits_clean_class_report.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "Original Class ID",
        "Class Name",
        "Images",
        "Train Images",
        "Valid Images",
        "Test Images",
        "Decision",
        "New Class ID"
    ])

    for old_id, name in enumerate(original_names):
        retained = old_id in old_to_new

        writer.writerow([
            old_id,
            name,
            class_total_images[old_id],
            class_split_images["train"][old_id],
            class_split_images["valid"][old_id],
            class_split_images["test"][old_id],
            "Retained" if retained else "Excluded",
            old_to_new.get(old_id, "")
        ])

print("\n========== CLEANING COMPLETED ==========")

for split in ["train", "valid", "test"]:
    print(
        f"{split}: {image_summary[split]} images, "
        f"{object_summary[split]} objects"
    )

print("Total images:", sum(image_summary.values()))
print("Total objects:", sum(object_summary.values()))
print("Images excluded after class filtering:", empty_after_filter)
print("Retained classes:", len(new_names))
print("Empty-label images excluded during reading:",
      "39 expected in train; see original analysis")

print("\nClean dataset:", OUTPUT)
print("New configuration:", OUTPUT / "data.yaml")
print("Class report:", report_dir / "biscuits_clean_class_report.csv")
