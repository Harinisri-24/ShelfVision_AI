
from pathlib import Path
from collections import defaultdict
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "biscuits_clean"

with open(DATASET / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]

if isinstance(names, dict):
    names = [names[i] for i in sorted(names, key=lambda x: int(x))]

def identify_brand(class_name):
    name = class_name.upper()

    if name.startswith("ITC_MOMSMAGIC"):
        return "ITC_MOMSMAGIC"

    if name.startswith("ITC_SUNFEAST") or name.startswith("SUNFEAST"):
        return "SUNFEAST"

    if name.startswith("CADBURY_OREO"):
        return "CADBURY_OREO"

    prefixes = [
        "BRITANNIA", "ANMOL", "BISKFARM", "BOURNVITA",
        "CHAMPION", "CREMICA", "DUKES", "HORLICKS",
        "KARACHI", "LOTTE", "MALKIST", "MCVITIES",
        "PARLE", "PATANJALI", "PRAN", "PRIYAGOLD",
        "UNIBIC", "AMUL", "BONN"
    ]

    for prefix in prefixes:
        if name.startswith(prefix):
            return prefix

    return name.split("_")[0]


class_to_brand = {
    class_id: identify_brand(class_name)
    for class_id, class_name in enumerate(names)
}

brand_images = defaultdict(set)
split_counts = defaultdict(lambda: defaultdict(set))

splits = ["train", "valid", "test"]

for split in splits:
    label_dir = DATASET / split / "labels"

    for label_file in label_dir.glob("*.txt"):
        brands_in_image = set()

        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()

                if not parts:
                    continue

                try:
                    class_id = int(float(parts[0]))
                except ValueError:
                    continue

                if class_id in class_to_brand:
                    brands_in_image.add(class_to_brand[class_id])

        for brand in brands_in_image:
            brand_images[brand].add((split, label_file.stem))
            split_counts[brand][split].add(label_file.stem)

print("\n========== BRAND IMAGE AVAILABILITY ==========")
print(f"{'BRAND':<20} {'TOTAL':>8} {'TRAIN':>8} {'VALID':>8} {'TEST':>8}")

for brand in sorted(brand_images):
    print(
        f"{brand:<20} "
        f"{len(brand_images[brand]):>8} "
        f"{len(split_counts[brand]['train']):>8} "
        f"{len(split_counts[brand]['valid']):>8} "
        f"{len(split_counts[brand]['test']):>8}"
    )

print("\n========== BALANCING CHECK ==========")
print("Number of brands:", len(brand_images))
print("Target images per brand: 136")

for brand in sorted(brand_images):
    available = len(brand_images[brand])
    status = "ENOUGH" if available >= 136 else "NOT ENOUGH"
    print(f"{brand:<20} {available:>6} / 136  {status}")

print("\nNote: One image can contain multiple brands.")
