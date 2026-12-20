
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

ROOT = Path("datasets/lays_flavour_clean")
SPLITS = ["train", "valid", "test"]

empty_images = []

for split in SPLITS:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    for label_file in label_dir.glob("*.txt"):
        if label_file.stat().st_size == 0:
            image_path = image_dir / (label_file.stem + ".jpg")

            if image_path.exists():
                empty_images.append((split, image_path))

print(f"Total empty-label images found: {len(empty_images)}")

if not empty_images:
    print("No empty-label images found.")
    raise SystemExit

# Select up to 20 random images
random.seed(42)
samples = random.sample(empty_images, min(20, len(empty_images)))

fig, axes = plt.subplots(4, 5, figsize=(18, 12))
axes = axes.flatten()

for ax, (split, image_path) in zip(axes, samples):
    image = cv2.imread(str(image_path))

    if image is None:
        ax.set_title("Unable to read image")
        ax.axis("off")
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    ax.imshow(image)
    ax.set_title(f"{split}: {image_path.name[:22]}", fontsize=8)
    ax.axis("off")

for ax in axes[len(samples):]:
    ax.axis("off")

plt.tight_layout()
plt.show()
