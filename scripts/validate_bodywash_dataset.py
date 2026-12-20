
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent / "datasets" / "bodywash_clean"

with open(ROOT / "data.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

nc = config["nc"]
names = config["names"]

errors = []
total_boxes = 0

for split in ["train", "valid", "test"]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = {
        p.stem for p in image_dir.iterdir()
        if p.is_file()
    }

    labels = {
        p.stem for p in label_dir.glob("*.txt")
    }

    missing_labels = images - labels
    missing_images = labels - images

    if missing_labels:
        errors.append(f"{split}: {len(missing_labels)} missing labels")

    if missing_images:
        errors.append(f"{split}: {len(missing_images)} labels without images")

    split_boxes = 0

    for label_file in label_dir.glob("*.txt"):
        for line_no, line in enumerate(
            label_file.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue

            try:
                values = list(map(float, line.split()))

                if len(values) != 5:
                    raise ValueError("Expected 5 values")

                class_id, x, y, w, h = values

                if not class_id.is_integer():
                    raise ValueError("Class ID must be an integer")

                if not 0 <= int(class_id) < nc:
                    raise ValueError("Class ID outside valid range")

                if not all(0 <= v <= 1 for v in (x, y, w, h)):
                    raise ValueError("Coordinates outside 0-1")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid bounding-box dimensions")

                split_boxes += 1

            except Exception as e:
                errors.append(
                    f"{label_file.name}, line {line_no}: {e}"
                )

    total_boxes += split_boxes
    print(
        f"{split}: {len(images)} images, "
        f"{len(labels)} labels, {split_boxes} boxes"
    )

print(f"\nClasses: {nc}")
print(f"Total bounding boxes: {total_boxes}")

if errors:
    print(f"\nVALIDATION FAILED: {len(errors)} errors")
    for error in errors[:30]:
        print(error)
else:
    print("\nVALIDATION PASSED: No annotation or file-pair errors.")
