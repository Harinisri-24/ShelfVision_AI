
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "soft_drinks_raw"

class_names = []

with open(DATASET_DIR / "data.yaml", encoding="utf-8") as file:
    for line in file:
        if line.strip().startswith("names:"):
            class_names = eval(line.split("names:", 1)[1].strip())
            break

segmentation_count = 0
valid_count = 0
invalid_count = 0
segmentation_classes = Counter()
invalid_examples = []

for split in ["train", "valid", "test"]:
    labels_dir = DATASET_DIR / split / "labels"

    for label_file in labels_dir.glob("*.txt"):
        content = label_file.read_text(encoding="utf-8").strip()

        for line_number, line in enumerate(content.splitlines(), 1):
            values = line.split()

            if len(values) == 5:
                continue

            segmentation_count += 1

            try:
                class_id = int(values[0])
                coordinates = list(map(float, values[1:]))

                if (
                    class_id < 0
                    or class_id >= len(class_names)
                    or len(coordinates) < 6
                    or len(coordinates) % 2 != 0
                    or not all(0 <= value <= 1 for value in coordinates)
                ):
                    raise ValueError("Invalid polygon")

                valid_count += 1
                segmentation_classes[class_id] += 1

            except (ValueError, IndexError):
                invalid_count += 1

                if len(invalid_examples) < 10:
                    invalid_examples.append(
                        f"{label_file.name}, line {line_number}"
                    )

print("\n========== SEGMENTATION VERIFICATION ==========")
print("Total segmentation annotations:", segmentation_count)
print("Valid polygons:", valid_count)
print("Invalid polygons:", invalid_count)

print("\n========== SEGMENTATION CLASS COUNTS ==========")

for class_id, count in sorted(segmentation_classes.items()):
    print(f"{class_id:2} | {class_names[class_id]} | {count}")

if invalid_examples:
    print("\nInvalid examples:")
    for example in invalid_examples:
        print(example)

print("\nVerification completed.")
