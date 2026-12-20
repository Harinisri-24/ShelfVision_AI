
from pathlib import Path
from collections import Counter
import csv
import shutil
import yaml

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "datasets" / "biscuits_clean"
OUTPUT = ROOT / "datasets" / "biscuits_balanced_3000_v2"

REPORTS = ROOT / "reports"

SPLIT_TARGETS = {
    "train": 2598,
    "valid": 268,
    "test": 134,
}

TOTAL_TARGET = 3000
NORMAL_BRAND_TARGET = 139

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# --------------------------------------------------
# BRAND IDENTIFICATION
# --------------------------------------------------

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


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

yaml_path = SOURCE / "data.yaml"

if not yaml_path.exists():
    raise FileNotFoundError(f"Missing data.yaml: {yaml_path}")

with open(yaml_path, "r", encoding="utf-8") as file:
    data = yaml.safe_load(file)

raw_names = data["names"]

if isinstance(raw_names, list):
    class_names = raw_names
else:
    class_names = [
        raw_names[i] if i in raw_names else raw_names[str(i)]
        for i in range(len(raw_names))
    ]

class_to_brand = {
    class_id: identify_brand(class_name)
    for class_id, class_name in enumerate(class_names)
}

all_brands = sorted(set(class_to_brand.values()))

if "CHAMPION" not in all_brands:
    raise ValueError("CHAMPION brand was not found in the class names.")

# --------------------------------------------------
# READ IMAGES AND THEIR BRAND LABELS
# --------------------------------------------------

def load_split(split):
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(
            f"Missing image or label directory for {split}"
        )

    records = []

    image_files = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in image_files:
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        brands = set()
        valid_lines = []

        with open(label_path, "r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split()

                if not parts:
                    continue

                class_id = int(float(parts[0]))

                if class_id not in class_to_brand:
                    raise ValueError(
                        f"Invalid class ID {class_id} in {label_path}"
                    )

                brands.add(class_to_brand[class_id])
                valid_lines.append(parts)

        if not brands:
            continue

        records.append({
            "image": image_path,
            "label": label_path,
            "brands": brands,
            "champion": "CHAMPION" in brands,
        })

    return records


print("\nReading cleaned dataset...")

records_by_split = {
    split: load_split(split)
    for split in SPLIT_TARGETS
}

for split, records in records_by_split.items():
    print(f"{split}: {len(records)} usable images")


# --------------------------------------------------
# COUNT AVAILABLE IMAGES FOR EACH BRAND
# --------------------------------------------------

availability = {}

for brand in all_brands:
    availability[brand] = {
        split: sum(
            brand in record["brands"]
            for record in records_by_split[split]
        )
        for split in SPLIT_TARGETS
    }

print("\nBrand availability:")
for brand in all_brands:
    total = sum(availability[brand].values())
    print(f"{brand:20} {total:5}")


# --------------------------------------------------
# DISTRIBUTE BRAND TARGETS ACROSS SPLITS
# --------------------------------------------------

def allocate_target(total_target, available):
    allocation = {split: 0 for split in SPLIT_TARGETS}
    remaining = total_target

    while remaining > 0:
        active = [
            split for split in SPLIT_TARGETS
            if allocation[split] < available[split]
        ]

        if not active:
            break

        weight_sum = sum(SPLIT_TARGETS[s] for s in active)

        raw_shares = {
            s: remaining * SPLIT_TARGETS[s] / weight_sum
            for s in active
        }

        capped = [
            s for s in active
            if raw_shares[s] >= available[s] - allocation[s]
        ]

        if capped:
            for split in capped:
                capacity = available[split] - allocation[split]
                allocation[split] += capacity
                remaining -= capacity
            continue

        floors = {
            s: int(raw_shares[s])
            for s in active
        }

        for split, amount in floors.items():
            allocation[split] += amount
            remaining -= amount

        if remaining > 0:
            ranked = sorted(
                active,
                key=lambda s: (
                    raw_shares[s] - floors[s],
                    SPLIT_TARGETS[s]
                ),
                reverse=True
            )

            for split in ranked:
                if remaining == 0:
                    break

                if allocation[split] < available[split]:
                    allocation[split] += 1
                    remaining -= 1

    return allocation


brand_targets = {}

for brand in all_brands:
    if brand == "CHAMPION":
        # Every available Champion image must be included.
        brand_targets[brand] = {
            split: availability[brand][split]
            for split in SPLIT_TARGETS
        }
    else:
        total_available = sum(availability[brand].values())
        desired = min(NORMAL_BRAND_TARGET, total_available)

        brand_targets[brand] = allocate_target(
            desired,
            availability[brand]
        )


# --------------------------------------------------
# SELECT IMAGES USING MULTI-LABEL BALANCING
# --------------------------------------------------

def select_images(split, records, required_count):
    targets = {
        brand: brand_targets[brand][split]
        for brand in all_brands
    }

    selected = []
    selected_ids = set()

    # First include every Champion image.
    champion_records = [
        record for record in records
        if record["champion"]
    ]

    if len(champion_records) > required_count:
        raise ValueError(
            f"Too many Champion images in {split}."
        )

    selected.extend(champion_records)
    selected_ids.update(id(r) for r in champion_records)

    brand_counts = Counter()

    for record in selected:
        for brand in record["brands"]:
            brand_counts[brand] += 1

    remaining_records = [
        record for record in records
        if id(record) not in selected_ids
    ]

    if len(records) < required_count:
        raise ValueError(
            f"Not enough images in {split}: "
            f"need {required_count}, found {len(records)}"
        )

    print(
        f"\nSelecting {split}: "
        f"{len(selected)} Champion images already included."
    )

    # Greedily minimize the change in normalized
    # squared distance from the brand targets.
    while len(selected) < required_count:
        best_index = None
        best_score = float("inf")

        for index, record in enumerate(remaining_records):
            score = 0.0

            for brand in record["brands"]:
                target = max(1, targets[brand])
                current = brand_counts[brand]

                old_error = (current - target) ** 2
                new_error = (current + 1 - target) ** 2

                score += (new_error - old_error) / target

            if score < best_score:
                best_score = score
                best_index = index

        if best_index is None:
            raise RuntimeError(
                f"Could not select enough images for {split}"
            )

        chosen = remaining_records.pop(best_index)
        selected.append(chosen)

        for brand in chosen["brands"]:
            brand_counts[brand] += 1

        if len(selected) % 500 == 0:
            print(
                f"{split}: selected {len(selected)} "
                f"/ {required_count}"
            )

    return selected


# --------------------------------------------------
# CREATE OUTPUT DATASET
# --------------------------------------------------

if OUTPUT.exists():
    raise FileExistsError(
        f"\nOutput already exists:\n{OUTPUT}\n"
        "Rename or move it before running this script again."
    )

selected_by_split = {}

for split, required_count in SPLIT_TARGETS.items():
    selected_by_split[split] = select_images(
        split,
        records_by_split[split],
        required_count
    )


# --------------------------------------------------
# COPY SELECTED IMAGES AND LABELS
# --------------------------------------------------

print("\nCopying selected images and labels...")

for split, selected in selected_by_split.items():
    image_output = OUTPUT / split / "images"
    label_output = OUTPUT / split / "labels"

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    for record in selected:
        shutil.copy2(
            record["image"],
            image_output / record["image"].name
        )

        shutil.copy2(
            record["label"],
            label_output / record["label"].name
        )


# --------------------------------------------------
# CREATE YOLO DATA YAML
# --------------------------------------------------

new_yaml = {
    "path": str(OUTPUT.resolve()),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(class_names),
    "names": class_names,
}

with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as file:
    yaml.safe_dump(
        new_yaml,
        file,
        sort_keys=False,
        allow_unicode=True
    )


# --------------------------------------------------
# GENERATE BRAND REPORT
# --------------------------------------------------

REPORTS.mkdir(parents=True, exist_ok=True)

brand_report_path = (
    REPORTS / "biscuits_balanced_3000_v2_brand_report.csv"
)

brand_image_counts = {
    brand: Counter()
    for brand in all_brands
}

for split, selected in selected_by_split.items():
    for record in selected:
        for brand in record["brands"]:
            brand_image_counts[brand][split] += 1


with open(
    brand_report_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Brand",
        "Target_Total",
        "Train_Images",
        "Valid_Images",
        "Test_Images",
        "Total_Images",
        "Difference_From_Target"
    ])

    for brand in all_brands:
        train_count = brand_image_counts[brand]["train"]
        valid_count = brand_image_counts[brand]["valid"]
        test_count = brand_image_counts[brand]["test"]

        total_count = train_count + valid_count + test_count

        target_total = sum(brand_targets[brand].values())

        writer.writerow([
            brand,
            target_total,
            train_count,
            valid_count,
            test_count,
            total_count,
            total_count - target_total
        ])


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

total_selected = sum(
    len(selected)
    for selected in selected_by_split.values()
)

total_brand_incidences = sum(
    sum(counts.values())
    for counts in brand_image_counts.values()
)

print("\n========== FINAL DATASET SUMMARY ==========")

for split, selected in selected_by_split.items():
    print(f"{split:10}: {len(selected)} images")

print("-------------------------------------------")
print(f"TOTAL IMAGES: {total_selected}")
print(f"BRANDS: {len(all_brands)}")
print(f"BRAND-IMAGE INCIDENCES: {total_brand_incidences}")

print("\nBrand distribution:")

for brand in all_brands:
    counts = brand_image_counts[brand]
    total = sum(counts.values())

    print(
        f"{brand:20} "
        f"Train: {counts['train']:4} "
        f"Valid: {counts['valid']:3} "
        f"Test: {counts['test']:3} "
        f"Total: {total:4}"
    )

print("\nOutput dataset:", OUTPUT)
print("Brand report:", brand_report_path)

if total_selected != TOTAL_TARGET:
    raise RuntimeError(
        f"Expected {TOTAL_TARGET} images, got {total_selected}"
    )

print("\nDataset selection completed successfully.")
