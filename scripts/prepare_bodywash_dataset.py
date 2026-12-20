
from pathlib import Path
import random
import shutil
import yaml

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = Path.home() / "Downloads" / "RBBODYWASH DATA.v13i.yolov8"
DESTINATION = PROJECT_ROOT / "datasets" / "bodywash_clean"

# Exact image targets
SPLIT_COUNTS = {
    "train": 2400,
    "valid": 450,
    "test": 150
}

RANDOM_SEED = 42


def get_image_files(split):
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

    pairs = []
    missing_labels = []

    for image in images:
        label = label_dir / f"{image.stem}.txt"

        if label.exists():
            pairs.append((image, label))
        else:
            missing_labels.append(image.name)

    if missing_labels:
        raise RuntimeError(
            f"{split}: {len(missing_labels)} images have no matching labels. "
            f"Example: {missing_labels[:5]}"
        )

    return pairs


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    if DESTINATION.exists():
        raise FileExistsError(
            f"Destination already exists: {DESTINATION}\n"
            "Please inspect it before running this script again."
        )

    # Load original class definitions
    with open(SOURCE / "data.yaml", "r", encoding="utf-8") as f:
        original_yaml = yaml.safe_load(f)

    class_names = original_yaml["names"]
    class_count = original_yaml["nc"]

    if len(class_names) != class_count:
        raise ValueError("Class count does not match class names.")

    rng = random.Random(RANDOM_SEED)
    selected_by_split = {}

    # Validate and select image-label pairs
    for split, required_count in SPLIT_COUNTS.items():
        pairs = get_image_files(split)

        if len(pairs) < required_count:
            raise ValueError(
                f"{split}: need {required_count}, found {len(pairs)}."
            )

        rng.shuffle(pairs)
        selected_by_split[split] = pairs[:required_count]

        print(
            f"{split}: selected {len(selected_by_split[split])} "
            f"of {len(pairs)} available pairs"
        )

    # Create destination only after all initial checks pass
    DESTINATION.mkdir(parents=True)

    for split, pairs in selected_by_split.items():
        image_out = DESTINATION / split / "images"
        label_out = DESTINATION / split / "labels"

        image_out.mkdir(parents=True)
        label_out.mkdir(parents=True)

        for image, label in pairs:
            shutil.copy2(image, image_out / image.name)
            shutil.copy2(label, label_out / label.name)

    # Write dataset configuration
    output_yaml = {
        "path": str(DESTINATION.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": class_count,
        "names": class_names
    }

    with open(DESTINATION / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            output_yaml,
            f,
            sort_keys=False,
            allow_unicode=True
        )

    print("\nBody-wash dataset preparation completed.")
    print(f"Output: {DESTINATION}")
    print(f"Classes: {class_count}")
    print(f"Total images: {sum(SPLIT_COUNTS.values())}")

    for split, count in SPLIT_COUNTS.items():
        print(f"{split}: {count} images and {count} labels")


if __name__ == "__main__":
    main()
