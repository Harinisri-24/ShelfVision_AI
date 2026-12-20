
import csv
import math
from pathlib import Path
from collections import defaultdict

import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "liquid_detergent_raw"
SELECTION_FILE = ROOT / "datasets" / "liquid_detergent_auto_selection.csv"
OUTPUT_DIR = ROOT / "runs" / "liquid_detergent_product_crops"

MAX_CROPS_PER_CLASS = 6
THUMBNAIL_SIZE = (220, 160)
COLUMNS = 2

OUTPUT_DIR = ROOT / "runs" / "liquid_detergent_keep_candidates"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(DATASET / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

class_names = data["names"]

review_classes = set()

with open(SELECTION_FILE, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["Automatic Decision"].strip().upper() == "KEEP":
            review_classes.add(int(row["Class ID"]))

print(f"Classes to review: {len(review_classes)}")

crops = defaultdict(list)

splits = ["train", "valid", "test"]
image_extensions = [".jpg", ".jpeg", ".png", ".webp"]

for split in splits:
    labels_dir = DATASET / split / "labels"
    images_dir = DATASET / split / "images"

    if not labels_dir.exists():
        continue

    label_files = sorted(labels_dir.glob("*.txt"))

    print(f"\nScanning {split}: {len(label_files)} label files")

    for label_file in label_files:
        needed_classes = {
            class_id for class_id in review_classes
            if len(crops[class_id]) < MAX_CROPS_PER_CLASS
        }

        if not needed_classes:
            break

        try:
            lines = label_file.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue

        relevant_boxes = []

        for line in lines:
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(float(parts[0]))
                x_center, y_center, width, height = map(float, parts[1:])
            except ValueError:
                continue

            if class_id not in needed_classes:
                continue

            if not (0 <= class_id < len(class_names)):
                continue

            relevant_boxes.append(
                (class_id, x_center, y_center, width, height)
            )

        if not relevant_boxes:
            continue

        image_path = None

        for ext in image_extensions:
            candidate = images_dir / f"{label_file.stem}{ext}"
            if candidate.exists():
                image_path = candidate
                break

        if image_path is None:
            continue

        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                img_width, img_height = image.size

                for class_id, xc, yc, bw, bh in relevant_boxes:
                    if len(crops[class_id]) >= MAX_CROPS_PER_CLASS:
                        continue

                    x1 = int((xc - bw / 2) * img_width)
                    y1 = int((yc - bh / 2) * img_height)
                    x2 = int((xc + bw / 2) * img_width)
                    y2 = int((yc + bh / 2) * img_height)

                    x1 = max(0, min(x1, img_width - 1))
                    y1 = max(0, min(y1, img_height - 1))
                    x2 = max(x1 + 1, min(x2, img_width))
                    y2 = max(y1 + 1, min(y2, img_height))

                    crop = image.crop((x1, y1, x2, y2))
                    crop.thumbnail(THUMBNAIL_SIZE)

                    crops[class_id].append(crop.copy())

        except Exception as error:
            print(f"Skipped {image_path.name}: {error}")

    print(
        f"Completed {split}. "
        f"Classes with samples: "
        f"{sum(bool(crops[c]) for c in review_classes)}"
    )

print("\nCreating preview images...")

for class_id in sorted(review_classes):
    samples = crops[class_id]

    if not samples:
        print(f"No samples: {class_id} - {class_names[class_id]}")
        continue

    rows = math.ceil(len(samples) / COLUMNS)
    cell_width, cell_height = 250, 195

    sheet = Image.new(
        "RGB",
        (COLUMNS * cell_width, rows * cell_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, crop in enumerate(samples):
        col = index % COLUMNS
        row = index // COLUMNS

        x = col * cell_width
        y = row * cell_height

        crop_x = x + (cell_width - crop.width) // 2
        crop_y = y + 5

        sheet.paste(crop, (crop_x, crop_y))
        draw.rectangle(
            (x + 5, y + 5, x + cell_width - 5, y + cell_height - 5),
            outline="gray"
        )
        draw.text((x + 8, y + 170), f"Sample {index + 1}", fill="black")

    safe_name = "".join(
        ch if ch.isalnum() or ch in "-_" else "_"
        for ch in class_names[class_id]
    )

    output_file = OUTPUT_DIR / f"{class_id:02d}_{safe_name}.jpg"
    sheet.save(output_file, quality=85)

    print(f"Saved: {output_file.name} ({len(samples)} crops)")

print("\nPreview generation completed.")
print(f"Output folder: {OUTPUT_DIR}")
