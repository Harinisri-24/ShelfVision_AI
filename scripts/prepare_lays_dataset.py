
import cv2
import yaml
import shutil
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_PATH = Path(__file__).resolve().parent.parent

SOURCE_PATH = PROJECT_PATH / "datasets" / "lays_detection"
TARGET_PATH = PROJECT_PATH / "datasets" / "lays_flavour_clean"

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ==========================================
# 2. LOAD ORIGINAL DATASET YAML
# ==========================================

yaml_path = SOURCE_PATH / "data.yaml"

with open(yaml_path, "r", encoding="utf-8") as file:
    original_data = yaml.safe_load(file)

original_names = original_data["names"]

# ==========================================
# 3. REMOVE UNRELATED CLASSES
# ==========================================

remove_classes = {
    "Doritos",
    "Fritos",
    "Ruffles",
    "Santitas"
}

# ==========================================
# 4. MERGE DUPLICATE CLASS NAMES
# ==========================================

class_aliases = {
    "BBQ": "Barbecue",
    "Chili Pepper - Lemon": "Chili Pepper Lemon",
    "Creamy Cheddar cheese": "Creamy Cheddar Cheese",
    "Creamy Cheddar": "Creamy Cheddar Cheese"
}

cleaned_names = []

for name in original_names:

    if name in remove_classes:
        continue

    final_name = class_aliases.get(name, name)

    if final_name not in cleaned_names:
        cleaned_names.append(final_name)

# Original class ID to cleaned class ID
class_mapping = {}

for old_id, name in enumerate(original_names):

    if name in remove_classes:
        class_mapping[old_id] = None

    else:
        final_name = class_aliases.get(name, name)
        class_mapping[old_id] = cleaned_names.index(final_name)

print("Original classes:", len(original_names))
print("Cleaned classes:", len(cleaned_names))

print("\nCLEANED CLASS NAMES")

for class_id, name in enumerate(cleaned_names):
    print(class_id, "-", name)

# ==========================================
# 5. CREATE OUTPUT DIRECTORIES
# ==========================================

for split in SPLITS:

    (TARGET_PATH / split / "images").mkdir(
        parents=True,
        exist_ok=True
    )

    (TARGET_PATH / split / "labels").mkdir(
        parents=True,
        exist_ok=True
    )

# ==========================================
# 6. INITIALIZE STATISTICS
# ==========================================

total_processed = 0
total_skipped = 0
total_annotations = 0
total_removed = 0
total_invalid = 0
total_missing = 0
total_empty = 0
total_unreadable_images = 0

# ==========================================
# 7. PROCESS TRAIN, VALID AND TEST
# ==========================================

for split in SPLITS:

    print(f"\n========== {split.upper()} ==========")

    source_images = SOURCE_PATH / split / "images"
    source_labels = SOURCE_PATH / split / "labels"

    output_images = TARGET_PATH / split / "images"
    output_labels = TARGET_PATH / split / "labels"

    image_files = sorted(
        file for file in source_images.iterdir()
        if file.suffix.lower() in IMAGE_EXTENSIONS
    )

    processed = 0
    skipped = 0
    annotations = 0
    removed = 0
    invalid = 0
    missing = 0
    empty = 0
    unreadable_images = 0

    for index, image_path in enumerate(image_files, start=1):

        output_image = output_images / image_path.name
        output_label = output_labels / (image_path.stem + ".txt")

        # Skip only if both image and label exist
        if output_image.exists() and output_label.exists():
            skipped += 1
            continue

        label_path = source_labels / (image_path.stem + ".txt")

        # Check label existence
        if not label_path.exists():

            missing += 1
            print("Missing label:", image_path.name)
            continue

        # Read image
        image = cv2.imread(str(image_path))

        if image is None:

            unreadable_images += 1
            print("Unreadable image:", image_path.name)
            continue

        # Read label safely
        try:

            with open(
                label_path,
                "r",
                encoding="utf-8"
            ) as file:

                lines = file.readlines()

        except (OSError, UnicodeError) as error:

            invalid += 1

            print("Unreadable label:", label_path.name)
            print("Error:", repr(error))

            continue

        new_annotations = []

        # ==================================
        # 8. PROCESS EACH ANNOTATION
        # ==================================

        for line in lines:

            values = line.strip().split()

            if not values:
                continue

            try:

                old_id = int(float(values[0]))

                coordinates = list(
                    map(float, values[1:])
                )

            except (ValueError, OverflowError):

                invalid += 1
                continue

            # Validate original class ID
            if old_id not in class_mapping:

                invalid += 1
                continue

            new_id = class_mapping[old_id]

            # Remove unrelated product
            if new_id is None:

                removed += 1
                continue

            # ==================================
            # 9. CONVERT ANNOTATION TO BOX
            # ==================================

            if len(coordinates) == 4:

                cx, cy, box_w, box_h = coordinates

            elif (
                len(coordinates) >= 6
                and len(coordinates) % 2 == 0
            ):

                # Polygon coordinates
                if not all(
                    0 <= value <= 1
                    for value in coordinates
                ):

                    invalid += 1
                    continue

                xs = coordinates[0::2]
                ys = coordinates[1::2]

                x_min = min(xs)
                x_max = max(xs)

                y_min = min(ys)
                y_max = max(ys)

                cx = (x_min + x_max) / 2
                cy = (y_min + y_max) / 2

                box_w = x_max - x_min
                box_h = y_max - y_min

            else:

                invalid += 1
                continue

            # ==================================
            # 10. VALIDATE BOUNDING BOX
            # ==================================

            if (
                box_w <= 0
                or box_h <= 0
                or not all(
                    0 <= value <= 1
                    for value in [cx, cy, box_w, box_h]
                )
            ):

                invalid += 1
                continue

            new_annotations.append(
                f"{new_id} {cx:.6f} {cy:.6f} "
                f"{box_w:.6f} {box_h:.6f}"
            )

            annotations += 1

        # ==================================
        # 11. SAVE IMAGE AND LABEL
        # ==================================

        shutil.copy2(
            image_path,
            output_image
        )

        with open(
            output_label,
            "w",
            encoding="utf-8"
        ) as file:

            file.write("\n".join(new_annotations))

        processed += 1

        if not new_annotations:
            empty += 1

        # Progress display
        if (
            index % 100 == 0
            or index == len(image_files)
        ):

            print(
                f"{split}: {index}/{len(image_files)} checked | "
                f"New: {processed} | "
                f"Skipped: {skipped}"
            )

    # ======================================
    # 12. SPLIT SUMMARY
    # ======================================

    print(f"\n{split.upper()} COMPLETED")

    print("Source images:", len(image_files))
    print("Newly processed:", processed)
    print("Previously completed:", skipped)
    print("Missing labels:", missing)
    print("Unreadable images:", unreadable_images)
    print("Empty cleaned labels:", empty)
    print("Removed annotations:", removed)
    print("Invalid annotations:", invalid)
    print("Retained annotations:", annotations)

    total_processed += processed
    total_skipped += skipped
    total_annotations += annotations
    total_removed += removed
    total_invalid += invalid
    total_missing += missing
    total_empty += empty
    total_unreadable_images += unreadable_images

# ==========================================
# 13. GENERATE CLEANED DATA.YAML
# ==========================================

new_data = {

    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",

    "nc": len(cleaned_names),

    "names": cleaned_names
}

with open(
    TARGET_PATH / "data.yaml",
    "w",
    encoding="utf-8"
) as file:

    yaml.safe_dump(
        new_data,
        file,
        sort_keys=False,
        allow_unicode=True
    )

# ==========================================
# 14. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("LAY'S DATASET PREPARATION COMPLETED")
print("==========================================")

print("Original classes:", len(original_names))
print("Cleaned classes:", len(cleaned_names))

print("Newly processed images:", total_processed)
print("Previously completed images:", total_skipped)

print("Retained annotations:", total_annotations)
print("Removed annotations:", total_removed)

print("Invalid annotations:", total_invalid)
print("Missing labels:", total_missing)
print("Unreadable images:", total_unreadable_images)
print("Empty cleaned labels:", total_empty)

print("\nOutput directory:")
print(TARGET_PATH)

print("==========================================")
