
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "soft_drinks_raw"

format_counts = Counter()
examples = {}

for split in ["train", "valid", "test"]:
    labels_dir = DATASET_DIR / split / "labels"

    for label_file in labels_dir.glob("*.txt"):
        content = label_file.read_text(encoding="utf-8").strip()

        for line_number, line in enumerate(content.splitlines(), start=1):
            values = line.split()

            if len(values) == 5:
                label_type = "YOLO detection"
            elif len(values) > 5 and (len(values) - 1) % 2 == 0:
                label_type = "Possible YOLO segmentation"
            else:
                label_type = "Other / invalid format"

            format_counts[label_type] += 1

            if label_type not in examples:
                examples[label_type] = (
                    label_file.name,
                    line_number,
                    len(values)
                )

print("\n========== LABEL FORMAT REPORT ==========")

for label_type, count in format_counts.items():
    print(f"{label_type}: {count}")

print("\n========== EXAMPLES ==========")

for label_type, example in examples.items():
    print(f"{label_type}: {example}")

print("\nFormat inspection completed.")
