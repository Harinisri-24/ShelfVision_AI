
import csv
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "liquid_detergent_raw"
OUTPUT = ROOT / "datasets" / "liquid_detergent_auto_selection.csv"

with open(DATASET / "data.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]

# Classes identified from previews or known product types
known_exclude = {
    "AE": "Preview showed unrelated or unclear products",
    "COMFORT": "Fabric conditioner/softener",
    "UJALA": "Fabric whitener",
    "Ujala_Crisp_Shine_Liquid": "Not confirmed as liquid detergent",
}

# Product-type keywords that should never enter this detergent dataset
exclude_keywords = [
    "softener",
    "softener",
    "conditioner",
    "fabric_conditioner",
    "detergent_powder",
    "washing_powder",
    "powder",
    "whitener",
    "stain_remover",
]

# Read annotation counts
annotation_counts = {i: 0 for i in range(len(names))}

for split in ["train", "valid", "test"]:
    label_dir = DATASET / split / "labels"

    if not label_dir.exists():
        continue

    for label_file in label_dir.glob("*.txt"):
        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.split()

            if not parts:
                continue

            try:
                class_id = int(float(parts[0]))
                annotation_counts[class_id] += 1
            except (ValueError, IndexError):
                continue

rows = []

for class_id, name in enumerate(names):
    normalized = name.lower().replace(" ", "_")

    if name in known_exclude:
        decision = "EXCLUDE"
        reason = known_exclude[name]

    elif any(keyword in normalized for keyword in exclude_keywords):
        decision = "EXCLUDE"
        reason = "Class name indicates a non-detergent product"

    else:
        decision = "KEEP"
        reason = (
            "Candidate liquid detergent class; "
            "verify product samples before final training"
        )

    rows.append({
        "Class ID": class_id,
        "Class Name": name,
        "Annotations": annotation_counts[class_id],
        "Automatic Decision": decision,
        "Reason": reason
    })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "Class ID",
        "Class Name",
        "Annotations",
        "Automatic Decision",
        "Reason"
    ])
    writer.writeheader()
    writer.writerows(rows)

keep_count = sum(
    row["Automatic Decision"] == "KEEP" for row in rows
)

exclude_count = len(rows) - keep_count

print("\n========== AUTOMATIC CLASS SELECTION ==========")
print("Total classes:", len(rows))
print("KEEP candidates:", keep_count)
print("EXCLUDE:", exclude_count)

print("\nEXCLUDED CLASSES:")
for row in rows:
    if row["Automatic Decision"] == "EXCLUDE":
        print(
            row["Class ID"],
            row["Class Name"],
            "-",
            row["Reason"]
        )

print("\nSelection file saved:")
print(OUTPUT)

print("\nIMPORTANT: KEEP classes are candidates.")
print("Verify their product samples before final training.")
