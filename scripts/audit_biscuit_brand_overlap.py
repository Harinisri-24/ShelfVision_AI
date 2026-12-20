
from pathlib import Path
from collections import Counter, defaultdict
import yaml

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "datasets" / "biscuits_clean"

with open(SOURCE / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]

if isinstance(names, dict):
    names = [names[i] if i in names else names[str(i)]
             for i in range(len(names))]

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
    i: identify_brand(name)
    for i, name in enumerate(names)
}

overlap_counts = Counter()
single_brand_counts = Counter()
all_brand_counts = Counter()

for split in ["train", "valid", "test"]:
    label_dir = SOURCE / split / "labels"

    for label_file in label_dir.glob("*.txt"):
        brands = set()

        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()

                if not parts:
                    continue

                class_id = int(float(parts[0]))

                if class_id in class_to_brand:
                    brands.add(class_to_brand[class_id])

        if not brands:
            continue

        overlap_counts[len(brands)] += 1
        all_brand_counts.update(brands)

        if len(brands) == 1:
            single_brand_counts.update(brands)

print("\n========== BRAND OVERLAP REPORT ==========")

for count in sorted(overlap_counts):
    print(f"Images containing {count} brand(s): {overlap_counts[count]}")

print("\n========== SINGLE-BRAND IMAGE AVAILABILITY ==========")

for brand in sorted(all_brand_counts):
    print(
        f"{brand:<20} "
        f"Single-brand: {single_brand_counts[brand]:>6} "
        f"Total: {all_brand_counts[brand]:>6}"
    )

print("\nTotal unique images:", sum(overlap_counts.values()))
