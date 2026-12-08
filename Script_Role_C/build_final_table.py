"""Combine paired changes for Qwen3-4B and Qwen3-8B.

Role C: Jingqi Cao
Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
Output: FINAL_TABLE.csv, with one row per model, setting and metric.
Pipeline: Run after paired_test.py has produced both paired_changes.csv files.
"""
import csv
import sys
from pathlib import Path

def main(directory):
    rows = []
    for model in ("4b", "8b"):
        with (directory / model / "paired_changes.csv").open(encoding="utf-8", newline="") as f:
            rows.extend(dict(model=model, **row) for row in csv.DictReader(f) if row["stratum"] == "all")
    if len(rows) != 60 or len({(r["model"], r["task"], r["noise"], r["metric"]) for r in rows}) != 60:
        raise ValueError("Expected 60 distinct held-out comparisons for this experiment.")
    with (directory / "FINAL_TABLE.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
