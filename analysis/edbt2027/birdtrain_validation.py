"""Build a size-bounded BIRD train same-schema validation workload."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data_manipulation import (
    add_bm25_text_to_benchmark_doc,
    create_ambiguous_benchmark,
    create_benchmark_doc,
)

BIRD_TRAIN = ROOT / "datasets" / "BIRDtrain"
DESCRIPTION_PATH = (
    ROOT / "src" / "DB_retrieval" / "DB_descriptions" / "BIRDtrain_DB_descriptions.json"
)


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-source-mib", type=int, default=256)
    args = parser.parse_args()
    if args.max_source_mib < 1:
        parser.error("--max-source-mib must be positive.")

    schema_path = BIRD_TRAIN / "dev_tables.json"
    schemas = read_json(schema_path)
    selected = []
    for schema in schemas:
        db_id = schema["db_id"]
        sqlite_path = BIRD_TRAIN / "dev_databases" / db_id / f"{db_id}.sqlite"
        size = sqlite_path.stat().st_size
        if size <= args.max_source_mib * 2**20:
            selected.append({"db_id": db_id, "bytes": size, "sha256": fingerprint(sqlite_path)})

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "selection.json", {
        "max_source_mib": args.max_source_mib,
        "source_database_count": len(schemas),
        "source_schema_sha256": fingerprint(schema_path),
        "source_questions_sha256": fingerprint(BIRD_TRAIN / "dev.json"),
        "source_descriptions_sha256": fingerprint(DESCRIPTION_PATH),
        "source_databases": selected,
        "description_policy": "Share the existing BIRD train database description across its clones.",
    })
    dataset = output / "dataset"
    create_ambiguous_benchmark(
        BIRD_TRAIN, output_path=dataset, database_ids=[row["db_id"] for row in selected]
    )
    create_benchmark_doc(dataset)
    add_bm25_text_to_benchmark_doc(dataset)

    by_family = {row["name"]: row["description"] for row in read_json(DESCRIPTION_PATH)}
    clones = read_json(dataset / "dev_tables.json")
    questions = read_json(dataset / "dev.json")
    if not clones or not questions:
        raise RuntimeError("The BIRD train subset did not produce a usable ambiguous catalog.")
    descriptions = [
        {"name": row["db_id"], "description": by_family[row["db_id"].rsplit("_", 1)[0]]}
        for row in clones
    ]
    save_json(dataset / "descriptions.json", descriptions)
    print(f"Validation has {len(questions)} questions and {len(clones)} clones.", flush=True)


if __name__ == "__main__":
    main()
