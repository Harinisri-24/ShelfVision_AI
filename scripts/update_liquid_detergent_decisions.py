
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

csv_path = ROOT / "datasets" / "liquid_detergent_auto_selection.csv"

decisions = {
    "AE": ("EXCLUDE", "Samples show unrelated or unclear products"),
    "ARIEL": ("KEEP", "Ariel Power Gel liquid detergent"),
    "More_Light": ("KEEP", "More Light Extra Power liquid detergent"),
    "Sun_Light": ("KEEP", "Sunlight Matic Liquid detergent"),
}

with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

for row in rows:
    name = row["Class Name"].strip()

    if name in decisions:
        decision, reason = decisions[name]
        row["Automatic Decision"] = decision
        row["Reason"] = reason
    else:
        row["Automatic Decision"] = "REVIEW"
        row["Reason"] = "Product type not yet verified"

with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("Class decisions updated.")
print("KEEP:", sum(r["Automatic Decision"] == "KEEP" for r in rows))
print("EXCLUDE:", sum(r["Automatic Decision"] == "EXCLUDE" for r in rows))
print("REVIEW:", sum(r["Automatic Decision"] == "REVIEW" for r in rows))
