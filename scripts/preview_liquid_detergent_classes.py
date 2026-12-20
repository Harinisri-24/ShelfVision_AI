
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
import yaml
import random
import math

ROOT = Path("datasets/liquid_detergent_raw")
OUTPUT = Path("runs/liquid_detergent_class_review")

SAMPLES_PER_CLASS = 6
THUMB_W = 480
THUMB_H = 320
random.seed(42)

with open(ROOT / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]
OUTPUT.mkdir(parents=True, exist_ok=True)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
class_images = defaultdict(list)

# Collect images containing each class
for split in ["train", "valid", "test"]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    for label_path in label_dir.glob("*.txt"):
        image_path = next(
            (
                image_dir / (label_path.stem + ext)
                for ext in image_extensions
                if (image_dir / (label_path.stem + ext)).exists()
            ),
            None
        )

        if image_path is None:
            continue

        found_classes = set()

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])
                if 0 <= class_id < len(names):
                    found_classes.add(class_id)
            except ValueError:
                continue

        for class_id in found_classes:
            class_images[class_id].append(
                (image_path, label_path)
            )

# Generate one contact sheet per class
for class_id, class_name in enumerate(names):
    samples = class_images[class_id]
    random.shuffle(samples)
    samples = samples[:SAMPLES_PER_CLASS]

    if not samples:
        print(f"Skipped: {class_name} - no images")
        continue

    columns = 2
    rows = math.ceil(len(samples) / columns)

    sheet = Image.new(
        "RGB",
        (columns * THUMB_W, rows * (THUMB_H + 35)),
        "white"
    )
    draw_sheet = ImageDraw.Draw(sheet)

    for index, (image_path, label_path) in enumerate(samples):
        try:
            image = Image.open(image_path).convert("RGB")
            original_w, original_h = image.size

            # Draw only the selected class boxes
            draw = ImageDraw.Draw(image)

            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines():
                parts = line.split()

                if len(parts) != 5:
                    continue

                try:
                    cid = int(parts[0])
                    if cid != class_id:
                        continue

                    x, y, w, h = map(float, parts[1:])

                    x1 = (x - w / 2) * original_w
                    y1 = (y - h / 2) * original_h
                    x2 = (x + w / 2) * original_w
                    y2 = (y + h / 2) * original_h

                    draw.rectangle(
                        (x1, y1, x2, y2),
                        outline="red",
                        width=max(2, original_w // 400)
                    )
                    draw.text(
                        (x1, max(0, y1 - 18)),
                        class_name,
                        fill="red"
                    )

                except (ValueError, IndexError):
                    continue

            image.thumbnail((THUMB_W, THUMB_H))

            tile = Image.new(
                "RGB", (THUMB_W, THUMB_H), "white"
            )

            offset_x = (THUMB_W - image.width) // 2
            offset_y = (THUMB_H - image.height) // 2
            tile.paste(image, (offset_x, offset_y))

            col = index % columns
            row = index // columns

            x_pos = col * THUMB_W
            y_pos = row * (THUMB_H + 35)

            sheet.paste(tile, (x_pos, y_pos))
            draw_sheet.text(
                (x_pos + 5, y_pos + THUMB_H + 5),
                f"Sample {index + 1}: {image_path.name}",
                fill="black"
            )

        except Exception as e:
            print(f"Error reading {image_path}: {e}")

    safe_name = "".join(
        c if c.isalnum() or c in "-_" else "_"
        for c in class_name
    )

    output_path = OUTPUT / f"{class_id:02d}_{safe_name}.jpg"
    sheet.save(output_path, quality=90)

    print(
        f"Created: {output_path} | "
        f"Class: {class_name} | "
        f"Available images: {len(class_images[class_id])}"
    )

print("\n========== PREVIEW GENERATION COMPLETE ==========")
print("Output folder:", OUTPUT.resolve())
print("Classes:", len(names))
