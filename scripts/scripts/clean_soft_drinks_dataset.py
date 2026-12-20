
from pathlib import Path
from collections import Counter
import ast
import shutil

# ==========================================
# PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = PROJECT_DIR / "datasets" / "soft_drinks_raw"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "soft_drinks_clean"

SPLITS = ["train", "valid", "test"]

# ==========================================
# READ ORIGINAL CLASS NAMES
# ==========================================

yaml_path = SOURCE_DIR / "data.yaml"

class_names = []

with open(yaml_path, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip().startswith("names:"):
            class_names = ast.literal_eval(
                line.split("names:", 1)[1].strip()
            )
            break

if not class_names:
    raise ValueError("Could not read class names from data.yaml")

# ==========================================
# FINAL TARGET CLASSES
# ==========================================

TARGET_CLASSES = [
    "Coke_Big",
    "Coke_Medium",
    "Coke_Small",
    "Coke_Tin",
    "Coke_Unspecified",

    "Coke_Zero_Big",
    "Coke_Zero_Medium",
    "Coke_Zero_Small",
    "Coke_Zero_Tin",

    "Diet_Coke_Medium",
    "Diet_Coke_Tin",

    "Fanta_Big",
    "Fanta_Medium",
    "Fanta_Small",
    "Fanta_Tin",

    "Sprite_Big",
    "Sprite_Medium",
    "Sprite_Small",
    "Sprite_Tin",

    "Limca_Big",
    "Limca_Medium",
    "Limca_Small",

    "Maaza_Big",
    "Maaza_Medium",
    "Maaza_Small",
    "Maaza_Unspecified",

    "Thums_Up_Big",
    "Thums_Up_Medium",
    "Thums_Up_Small",
    "Thums_Up_Tin",
    "Thums_Up_Charged",

    "Sting_Small",
    "Predator_Tin"
]

target_to_id = {
    name: index
    for index, name in enumerate(TARGET_CLASSES)
}

# ==========================================
# ORIGINAL CLASS NAME TO TARGET CLASS
# ==========================================

CLASS_MAPPING = {
    "Coke_Big": "Coke_Big",
    "Coke_medium": "Coke_Medium",
    "Coke_small": "Coke_Small",
    "coke tin": "Coke_Tin",
    "coca cola": "Coke_Unspecified",
    "cok": "Coke_Unspecified",
    "coke": "Coke_Unspecified",

    "Coke 0 big": "Coke_Zero_Big",
    "Coke 0 medium": "Coke_Zero_Medium",
    "coke 0 small": "Coke_Zero_Small",
    "coke 0 tin": "Coke_Zero_Tin",

    "Diet Coke medium": "Diet_Coke_Medium",
    "Diet-Coke-tin": "Diet_Coke_Tin",

    "Fanta_Big": "Fanta_Big",
    "Fanta_medium": "Fanta_Medium",
    "Fanta small": "Fanta_Small",
    "Fanta Tin": "Fanta_Tin",

    "Sprite_Big": "Sprite_Big",
    "Sprite_medium": "Sprite_Medium",
    "Sprite_small": "Sprite_Small",
    "Sprite Tin": "Sprite_Tin",

    "Limca_Big": "Limca_Big",
    "Limca_medium": "Limca_Medium",
    "Limca small": "Limca_Small",

    "Mazza_Big": "Maaza_Big",
    "maaza_large": "Maaza_Big",
    "maaza_medium": "Maaza_Medium",
    "mazza medium": "Maaza_Medium",
    "Maaza_small": "Maaza_Small",
    "maaza": "Maaza_Unspecified",
    "mazza": "Maaza_Unspecified",

    "Thums up Big": "Thums_Up_Big",
    "Thums up_medium": "Thums_Up_Medium",
    "thumpsup_medium": "Thums_Up_Medium",
    "thumbsup_small": "Thums_Up_Small",
    "Thums up Tin": "Thums_Up_Tin",
    "thumbsup_charged": "Thums_Up_Charged",

    "Sting_Small": "Sting_Small",
    "Predator Tin": "Predator_Tin"
}

# Convert original IDs to new IDs
old_to_new = {}

for old_id, old_name in enumerate(class_names):
    target_name = CLASS_MAPPING.get(old_name)

    if target_name is not None:
        old_to_new[old_id] = target_to_id[target_name]

# ==========================================
# IMAGE EXTENSIONS
# ==========================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# ==========================================
# CONVERSION FUNCTION
# ==========================================

def convert_annotation(values, filename, line_number):

    if len(values) < 5:
        raise ValueError(
            f"Invalid annotation: {filename}, line {line_number}"
        )

    old_class_id = int(values[0])

    if old_class_id not in old_to_new:
        return None

    new_class_id = old_to_new[old_class_id]
    coordinates = list(map(float, values[1:]))

    # Existing YOLO detection annotation
    if len(coordinates) == 4:

        cx, cy, width, height = coordinates

    # YOLO segmentation polygon
    else:

        if len(coordinates) < 6 or len(coordinates) % 2 != 0:
            raise ValueError(
                f"Invalid polygon: {filename}, line {line_number}"
            )

        if not all(0 <= value <= 1 for value in coordinates):
            raise ValueError(
                f"Invalid polygon coordinates: {filename}, line {line_number}"
            )

        x_points = coordinates[0::2]
        y_points = coordinates[1::2]

        x_min = min(x_points)
        x_max = max(x_points)
        y_min = min(y_points)
        y_max = max(y_points)

        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min

    # Validate final bounding box
    if not (
        0 <= cx <= 1
        and 0 <= cy <= 1
        and 0 < width <= 1
        and 0 < height <= 1
        and cx - width / 2 >= -0.0001
        and cy - height / 2 >= -0.0001
        and cx + width / 2 <= 1.0001
        and cy + height / 2 <= 1.0001
    ):
        raise ValueError(
            f"Invalid bounding box: {filename}, line {line_number}"
        )

    return (
        f"{new_class_id} "
        f"{cx:.8f} {cy:.8f} "
        f"{width:.8f} {height:.8f}"
    )

# ==========================================
# PREPARE OUTPUT DIRECTORY
# ==========================================

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output folder already exists: {OUTPUT_DIR}\n"
        "Rename or remove it only after checking its contents."
    )

OUTPUT_DIR.mkdir(parents=True)

class_counts = Counter()
split_image_counts = Counter()
split_object_counts = Counter()

converted_polygons = 0
excluded_objects = 0
empty_labels = 0
total_images = 0
orphan_labels = []

# ==========================================
# PROCESS TRAIN, VALID, TEST
# ==========================================

try:

    for split in SPLITS:

        source_images = SOURCE_DIR / split / "images"
        source_labels = SOURCE_DIR / split / "labels"

        output_images = OUTPUT_DIR / split / "images"
        output_labels = OUTPUT_DIR / split / "labels"

        output_images.mkdir(parents=True)
        output_labels.mkdir(parents=True)

        if not source_images.exists() or not source_labels.exists():
            raise FileNotFoundError(
                f"Missing image or label folder in {split}"
            )

        image_files = [
            path for path in source_images.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        image_stems = {path.stem for path in image_files}

        for label_file in source_labels.glob("*.txt"):
            if label_file.stem not in image_stems:
                orphan_labels.append(
                    f"{split}/{label_file.name}"
                )

        for image_path in image_files:

            shutil.copy2(
                image_path,
                output_images / image_path.name
            )

            label_path = source_labels / f"{image_path.stem}.txt"

            converted_lines = []

            if label_path.exists():

                content = label_path.read_text(
                    encoding="utf-8"
                ).strip()

                if not content:
                    empty_labels += 1

                else:

                    for line_number, line in enumerate(
                        content.splitlines(), start=1
                    ):

                        values = line.split()

                        old_class_id = int(values[0])

                        if old_class_id not in old_to_new:
                            excluded_objects += 1
                            continue

                        result = convert_annotation(
                            values,
                            label_path.name,
                            line_number
                        )

                        if result is not None:

                            converted_lines.append(result)

                            new_class_id = int(result.split()[0])
                            class_counts[new_class_id] += 1

                            split_object_counts[split] += 1

                            if len(values) > 5:
                                converted_polygons += 1

            # Create a label file even when no target products exist
            output_label = output_labels / f"{image_path.stem}.txt"

            output_label.write_text(
                "\n".join(converted_lines),
                encoding="utf-8"
            )

            split_image_counts[split] += 1
            total_images += 1

    # ======================================
    # CREATE NEW DATA.YAML
    # ======================================

    yaml_output = OUTPUT_DIR / "data.yaml"

    with open(yaml_output, "w", encoding="utf-8") as file:

        file.write("train: train/images\n")
        file.write("val: valid/images\n")
        file.write("test: test/images\n\n")

        file.write(f"nc: {len(TARGET_CLASSES)}\n")
        file.write(f"names: {TARGET_CLASSES!r}\n")

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n========== CLEANING COMPLETED ==========")

    print("Output folder:", OUTPUT_DIR)
    print("Total images:", total_images)

    print("\nImages by split:")
    for split in SPLITS:
        print(f"{split}: {split_image_counts[split]}")

    print("\nObjects by split:")
    for split in SPLITS:
        print(f"{split}: {split_object_counts[split]}")

    print("\nTotal retained objects:", sum(class_counts.values()))
    print("Converted segmentation polygons:", converted_polygons)
    print("Excluded objects:", excluded_objects)
    print("Empty original label files:", empty_labels)
    print("Orphan label files:", len(orphan_labels))

    print("\n========== FINAL CLASS COUNTS ==========")

    for class_id, class_name in enumerate(TARGET_CLASSES):
        print(
            f"{class_id:2} | {class_name:25} | "
            f"{class_counts[class_id]}"
        )

    print("\nNew data.yaml created successfully.")

except Exception:
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    raise
