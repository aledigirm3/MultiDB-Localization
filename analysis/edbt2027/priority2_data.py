"""Shared readers and CSV export for the priority 2 audits."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOGS = ("SPIDERdev1.0", "BIRDdev", "SPIDERtrain", "ARCHER", "BEAVER", "SQALE3")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def iter_array(path):
    """Read large top-level JSON arrays without retaining the file in memory."""
    decoder = json.JSONDecoder()
    whitespace = re.compile(r"[ \t\r\n]*")
    with path.open(encoding="utf-8-sig") as file:
        buffer = file.read(1 << 20)
        offset = 0

        def delimiter():
            nonlocal buffer, offset
            while True:
                offset = whitespace.match(buffer, offset).end()
                if offset < len(buffer):
                    return buffer[offset]
                buffer, offset = file.read(1 << 20), 0
                if not buffer:
                    raise ValueError(f"Unterminated JSON array in {path}")

        if delimiter() != "[":
            raise ValueError(f"Expected a JSON array in {path}")
        offset += 1
        if delimiter() == "]":
            return
        while True:
            delimiter()
            while True:
                try:
                    value, end = decoder.raw_decode(buffer, offset)
                except json.JSONDecodeError:
                    chunk = file.read(1 << 20)
                    if not chunk:
                        raise
                    buffer, offset = buffer[offset:] + chunk, 0
                else:
                    break
            yield value
            offset = end
            next_delimiter = delimiter()
            if next_delimiter == "]":
                return
            if next_delimiter != ",":
                raise ValueError(f"Expected an array separator in {path}")
            offset += 1


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
