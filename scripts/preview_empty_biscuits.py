
from pathlib import Path
import cv2
import math

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "biscuits_raw"
OUTPUT = DATASET / "empty_label_preview"

OUTPUT.mkdir(parents=True, exist_ok=True)

label_dir = DATASET / "train" / "labels"
image_dir = DATASET / "train" / "images"

extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

empty_labels = [
    p for p in label_dir.glob("*.txt")
    if not p.read_text(encoding="utf-8").strip()
]

print("Empty labels found:", len(empty_labels))

thumbnails = []

for index, label_path in enumerate(empty_labels, 1):
    image_path = None

    for ext in extensions:
        candidate = image_dir / (label_path.stem + ext)
        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        print("Image not found:", label_path.name)
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    image = cv2.resize(image, (320, 220))

    cv2.putText(
        image,
        f"Empty label {index}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )

    thumbnails.append((index, image))

    cv2.imwrite(
        str(OUTPUT / f"empty_{index:02d}.jpg"),
        image
    )

columns = 3
rows = math.ceil(len(thumbnails) / columns)

sheet = cv2.imread(str(OUTPUT / "empty_01.jpg"))
height, width = sheet.shape[:2]

contact_sheet = cv2.imread(
    str(OUTPUT / "empty_01.jpg")
)

contact_sheet = cv2.resize(contact_sheet, (width, height))

canvas = cv2.copyMakeBorder(
    contact_sheet,
    0, rows * height - height,
    0, columns * width - width,
    cv2.BORDER_CONSTANT,
    value=(255, 255, 255)
)

for i, (_, image) in enumerate(thumbnails):
    x = (i % columns) * width
    y = (i // columns) * height
    canvas[y:y + height, x:x + width] = image

cv2.imwrite(
    str(OUTPUT / "empty_contact_sheet.jpg"),
    canvas
)

print("Individual previews:", OUTPUT)
print("Contact sheet:", OUTPUT / "empty_contact_sheet.jpg")
print("Preview generation completed.")
