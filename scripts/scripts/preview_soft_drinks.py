
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw
import random

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "soft_drinks_clean"
PREVIEW_DIR = PROJECT_DIR / "datasets" / "soft_drinks_preview"

SPLITS = ["train", "valid", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Read class names
import ast

with open(DATASET_DIR / "data.yaml", encoding="utf-8") as file:
    for line in file:
        if line.strip().startswith("names:"):
            class_names = ast.literal_eval(
                line.split("names:", 1)[1].strip()
            )
            break

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)

total_boxes = 0
invalid_boxes = 0
class_counts = Counter()
sample_images = []

for split in SPLITS:

    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    for image_path in image_dir.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        lines = label_path.read_text(
            encoding="utf-8"
        ).strip().splitlines()

        if not lines:
            continue

        try:
            with Image.open(image_path) as image:
                width, height = image.size
        except Exception as error:
            print("Cannot open image:", image_path.name, error)
            continue

        for line in lines:
            values = line.split()

            if len(values) != 5:
                invalid_boxes += 1
                continue

            try:
                class_id = int(values[0])
                cx, cy, bw, bh = map(float, values[1:])

                if not (
                    0 <= class_id < len(class_names)
                    and 0 <= cx <= 1
                    and 0 <= cy <= 1
                    and 0 < bw <= 1
                    and 0 < bh <= 1
                    and cx - bw / 2 >= -0.0001
                    and cy - bh / 2 >= -0.0001
                    and cx + bw / 2 <= 1.0001
                    and cy + bh / 2 <= 1.0001
                ):
                    invalid_boxes += 1
                    continue

                total_boxes += 1
                class_counts[class_id] += 1

            except (ValueError, IndexError):
                invalid_boxes += 1

        sample_images.append((split, image_path, label_path))

print("\n========== CLEANED DATASET VALIDATION ==========")
print("Valid annotations:", total_boxes)
print("Invalid annotations:", invalid_boxes)
print("Images with product labels:", len(sample_images))

# Select 12 random images for visual checking
selected = random.sample(
    sample_images,
    min(12, len(sample_images))
)

print("\n========== CREATING PREVIEW IMAGES ==========")

for index, (split, image_path, label_path) in enumerate(selected, 1):

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size

    for line in label_path.read_text(
        encoding="utf-8"
    ).strip().splitlines():

        values = line.split()

        if len(values) != 5:
            continue

        class_id = int(values[0])
        cx, cy, bw, bh = map(float, values[1:])

        x1 = int((cx - bw / 2) * width)
        y1 = int((cy - bh / 2) * height)
        x2 = int((cx + bw / 2) * width)
        y2 = int((cy + bh / 2) * height)

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="lime",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            class_names[class_id],
            fill="yellow"
        )

    output_path = PREVIEW_DIR / f"preview_{index:02}.jpg"
    image.save(output_path)

    print(output_path.name)

print("\nPreview folder:", PREVIEW_DIR)
print("Validation completed.")
