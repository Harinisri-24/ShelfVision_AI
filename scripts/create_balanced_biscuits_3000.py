
from pathlib import Path
from collections import Counter, defaultdict
import random
import shutil
import yaml
import csv

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "datasets" / "biscuits_clean"
OUTPUT = ROOT / "datasets" / "biscuits_balanced_3000"

SPLIT_TARGETS = {
    "train": 2598,
    "valid": 268,
    "test": 134
}

CHAMPION = "CHAMPION"
SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

random.seed(SEED)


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


def load_class_names():
    with open(SOURCE / "data.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data["names"]

    if isinstance(names, dict):
        names = [
            names[i] if i in names else names[str(i)]
            for i in range(len(names))
        ]

    return data, names


def load_candidates(split, class_to_brand):
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    image_lookup = {}

    for image_path in image_dir.iterdir():
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_lookup[image_path.stem] = image_path

    candidates = []

    for label_path in label_dir.glob("*.txt"):
        image_path = image_lookup.get(label_path.stem)

        if image_path is None:
            continue

        brands = set()

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()

                if not parts:
                    continue

                class_id = int(float(parts[0]))

                if class_id in class_to_brand:
                    brands.add(class_to_brand[class_id])

        if brands:
            candidates.append({
                "stem": label_path.stem,
                "image": image_path,
                "label": label_path,
                "brands": brands
            })

    return candidates


def select_images(candidates, split, target_count, brand_names, extra_start):
    champion_images = [
        item for item in candidates
        if CHAMPION in item["brands"]
    ]

    if len(champion_images) > target_count:
        raise RuntimeError(
            f"Too many Champion images in {split}."
        )

    selected = list(champion_images)
    selected_stems = {item["stem"] for item in selected}

    counts = Counter()

    for item in selected:
        counts.update(item["brands"])

    remaining_slots = target_count - len(selected)

    base, remainder = divmod(
        remaining_slots, len(brand_names)
    )

    brand_targets = {
        brand: base for brand in brand_names
    }

    for i in range(remainder):
        brand = brand_names[(extra_start + i) % len(brand_names)]
        brand_targets[brand] += 1

    for brand in brand_names:
        brand_targets[brand] += counts[brand]

    remaining = [
        item for item in candidates
        if item["stem"] not in selected_stems
    ]

    if len(remaining) < remaining_slots:
        raise RuntimeError(
            f"Not enough images in {split} to reach {target_count}."
        )

    while len(selected) < target_count:
        best_index = None
        best_score = float("-inf")

        for index, item in enumerate(remaining):
            score = 0.0

            for brand in item["brands"]:
                if brand == CHAMPION:
                    continue

                target = max(1, brand_targets.get(brand, 1))
                deficit = max(0, brand_targets.get(brand, 0) - counts[brand])

                if deficit > 0:
                    score += deficit / target
                else:
                    score -= counts[brand] / target

            score += random.random() * 0.000001

            if score > best_score:
                best_score = score
                best_index = index

        chosen = remaining.pop(best_index)

        selected.append(chosen)
        counts.update(chosen["brands"])

    return selected, remainder


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT}\n"
            "Rename or remove it before running this script again."
        )

    original_data, names = load_class_names()

    class_to_brand = {
        class_id: identify_brand(class_name)
        for class_id, class_name in enumerate(names)
    }

    brand_names = sorted(
        set(class_to_brand.values()) - {CHAMPION}
    )

    if len(brand_names) != 21:
        raise RuntimeError(
            f"Expected 21 non-Champion brands, found {len(brand_names)}."
        )

    print("\nLoading original dataset...")

    all_candidates = {}

    for split in SPLIT_TARGETS:
        all_candidates[split] = load_candidates(
            split, class_to_brand
        )

        print(
            f"{split}: {len(all_candidates[split])} candidate images"
        )

    total_candidates = sum(
        len(items) for items in all_candidates.values()
    )

    if total_candidates < 3000:
        raise RuntimeError("Fewer than 3000 candidate images found.")

    OUTPUT.mkdir(parents=True)

    final_selection = {}
    extra_start = 0

    print("\nSelecting balanced images...")

    for split, target_count in SPLIT_TARGETS.items():
        selected, remainder = select_images(
            all_candidates[split],
            split,
            target_count,
            brand_names,
            extra_start
        )

        extra_start = (
            extra_start + remainder
        ) % len(brand_names)

        final_selection[split] = selected

        print(f"{split}: selected {len(selected)} images")

    print("\nCopying selected images and labels...")

    for split, selected in final_selection.items():
        image_output = OUTPUT / split / "images"
        label_output = OUTPUT / split / "labels"

        image_output.mkdir(parents=True)
        label_output.mkdir(parents=True)

        for item in selected:
            shutil.copy2(
                item["image"],
                image_output / item["image"].name
            )

            shutil.copy2(
                item["label"],
                label_output / item["label"].name
            )

    output_data = {
        "path": OUTPUT.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names
    }

    with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            output_data,
            f,
            sort_keys=False,
            allow_unicode=True
        )

    print("\n========== FINAL BRAND REPORT ==========")

    total_brand_counts = Counter()
    report_rows = []

    for brand in sorted(set(class_to_brand.values())):
        row = {"brand": brand}

        for split in SPLIT_TARGETS:
            count = sum(
                1 for item in final_selection[split]
                if brand in item["brands"]
            )

            row[split] = count
            total_brand_counts[brand] += count

        row["total"] = total_brand_counts[brand]
        report_rows.append(row)

        print(
            f"{brand:<20} "
            f"Train: {row['train']:>4}  "
            f"Valid: {row['valid']:>3}  "
            f"Test: {row['test']:>3}  "
            f"Total: {row['total']:>4}"
        )

    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)

    report_path = report_dir / "biscuits_balanced_3000_brand_report.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["brand", "train", "valid", "test", "total"]
        )
        writer.writeheader()
        writer.writerows(report_rows)

    selected_total = sum(
        len(items) for items in final_selection.values()
    )

    print("\n========== DATASET SUMMARY ==========")
    print("Total images:", selected_total)
    print("Train:", len(final_selection["train"]))
    print("Validation:", len(final_selection["valid"]))
    print("Test:", len(final_selection["test"]))
    print("Brands:", len(set(class_to_brand.values())))
    print("Product classes:", len(names))
    print("Output:", OUTPUT)
    print("Brand report:", report_path)

    if selected_total != 3000:
        raise RuntimeError("Final image count is not exactly 3000.")

    print("\nSUCCESS: Balanced 3000-image dataset created.")


if __name__ == "__main__":
    main()
