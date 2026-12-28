"""Shared readers and CSV export for the priority 2 audits."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src" / "DB_retrieval"))
from catalog_io import iter_array

CATALOGS = ("SPIDERdev1.0", "BIRDdev", "SPIDERtrain", "ARCHER", "BEAVER", "SQALE3")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
