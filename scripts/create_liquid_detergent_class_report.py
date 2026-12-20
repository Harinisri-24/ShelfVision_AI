
from pathlib import Path
from collections import Counter
import csv
import yaml

ROOT = Path("datasets/liquid_detergent_raw")
OUTPUT = Path("datasets/liquid_detergent_class_selection.csv")

with open(ROOT / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]
counts = Counter()

for split in ["train", "valid", "test"]:
    label_dir = ROOT / split / "labels"

    for label_file in label_dir.glob("*.txt"):
        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])
                if 0 <= class_id < len(names):
                    counts[class_id] += 1
            except ValueError:
                continue

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)

    writer.writerow([
        "Class ID",
        "Class Name",
        "Annotation Count",
        "Decision",
        "Notes"
    ])

    for class_id, name in enumerate(names):
        writer.writerow([
            class_id,
            name,
            counts[class_id],
            "",
            ""
        ])

print("Class report created:", OUTPUT)
print("Total classes:", len(names))
print("Total annotations:", sum(counts.values()))
