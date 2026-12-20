
import cv2
import yaml
import random
import numpy as np
from pathlib import Path

# Find project and dataset folders
project_path = Path(__file__).resolve().parent.parent
dataset_path = project_path / "datasets" / "lays_detection"

# Read class names
with open(dataset_path / "data.yaml", "r") as file:
    data = yaml.safe_load(file)

class_names = data["names"]

# Training image and label folders
image_folder = dataset_path / "train" / "images"
label_folder = dataset_path / "train" / "labels"

# Save output in project folder
output_folder = project_path / "bbox_check"
output_folder.mkdir(exist_ok=True)

# Find images
image_files = []
for extension in ["*.jpg", "*.jpeg", "*.png"]:
    image_files.extend(image_folder.glob(extension))

if not image_files:
    raise FileNotFoundError("No training images found.")

# Select 12 random images
random.seed(42)
selected_images = random.sample(
    image_files, min(12, len(image_files))
)

for image_path in selected_images:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]
    label_path = label_folder / (image_path.stem + ".txt")

    if not label_path.exists():
        print("Missing label:", image_path.name)
        continue

    with open(label_path, "r") as file:
        lines = file.readlines()

    for line in lines:

        values = line.strip().split()

        if len(values) < 7:
            print("Invalid annotation:", image_path.name)
            continue

        class_id = int(float(values[0]))
        coordinates = list(map(float, values[1:]))

        if len(coordinates) % 2 != 0:
            print("Invalid coordinates:", image_path.name)
            continue

        # Convert original polygon coordinates to pixels
        points = []

        for i in range(0, len(coordinates), 2):
            x = int(coordinates[i] * width)
            y = int(coordinates[i + 1] * height)
            points.append([x, y])

        points = np.array(points, dtype=np.int32).reshape(-1, 1, 2)

        # Draw original polygon without convex hull
        cv2.polylines(
            image, [points], True, (0, 255, 0), 2
        )

        # Draw rectangular bounding box
        x, y, w, h = cv2.boundingRect(points)

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        # Get class name
        if isinstance(class_names, dict):
            class_name = class_names.get(class_id, str(class_id))
        else:
            class_name = class_names[class_id]

        cv2.putText(
            image,
            class_name,
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    cv2.imwrite(
        str(output_folder / image_path.name),
        image
    )

print("Verification completed!")
print("Check the bbox_check folder.")
