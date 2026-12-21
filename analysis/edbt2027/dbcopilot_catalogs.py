"""Prepare the official DBCopilot schema format and independent test workloads."""

import hashlib
import importlib.util
import json
import random
import shutil
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOGS = {
    "SPIDERdev1.0": "SPIDERdev1_DB_extractor.json",
    "SPIDERdev1.0-ambiguous": "SPIDERdev1_DB_extractor_ambiguous.json",
    "ARCHER": "ARCHER_DB_extractor.json",
    "ARCHER-ambiguous": "ARCHER_DB_extractor_ambiguous.json",
    "BIRDdev": "BIRDdev_DB_extractor.json",
    "BIRDdev-ambiguous": "BIRDdev_DB_extractor_ambiguous.json",
    "SPIDERtrain": "SPIDERtrain_DB_extractor.json",
    "SPIDERtrain-ambiguous": "SPIDERtrain_DB_extractor_ambiguous.json",
    "BEAVER": "BEAVER_DB_extractor.json",
    "BEAVER-ambiguous": "BEAVER_DB_extractor_ambiguous.json",
}
PARAPHRASE_DIR = Path(__file__).with_name("paraphrases")
HYBRID_DIR = ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin_json(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Existing artifact belongs to different inputs or settings: {path}")
    else:
        write_json(path, data)


@contextmanager
def exclusive_run(directory):
    """Keep a single writer per output directory. The OS releases the lock on exit."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            def acquire():
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(lock, fcntl.LOCK_UN)

        try:
            acquire()
        except OSError as exc:
            raise RuntimeError(f"Another DBCopilot process already owns {directory}") from exc
        try:
            yield
        finally:
            release()


def load_upstream_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def convert_schemas(source, directory, upstream):
    """Use the authors' Spider-format converter on our Spider-format schema files."""
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "spider"
    raw.mkdir(exist_ok=True)
    raw_file = raw / "tables.json"
    if raw_file.exists() and sha256(raw_file) != sha256(source):
        raise ValueError(f"Staged schema differs from {source}")
    if not raw_file.exists():
        shutil.copyfile(source, raw_file)
    converter = load_upstream_file(upstream / "scripts" / "prepare_data.py", "dbcopilot_upstream_prepare")
    converter.RAW_DATA_PATH = directory
    schemas = converter.get_dataset_schemas("spider")
    for db, tables in schemas.items():
        if not tables or len({table["name"] for table in tables}) != len(tables):
            raise ValueError(f"Invalid table inventory in {db}")
        for table in tables:
            if not table["columns"] or len({column["name"] for column in table["columns"]}) != len(table["columns"]):
                raise ValueError(f"Invalid column inventory in {db}.{table['name']}")
    return converter, schemas


def sampling_profile(output_root, upstream):
    """Use only the BIRD training split to estimate table and column counts."""
    directory = output_root / "sampling_reference"
    root = ROOT / "datasets" / "BIRDtrain"
    questions_path = root / "dev.json"
    schema_path = root / "dev_tables.json"
    inputs = {"questions_sha256": sha256(questions_path), "schema_sha256": sha256(schema_path)}
    stored = directory / "profile.json"
    if stored.exists():
        profile = read_json(stored)
        if profile["inputs"] != inputs:
            raise ValueError("Sampling reference inputs changed")
        return profile

    from sqlglot.errors import SqlglotError

    converter, schemas = convert_schemas(schema_path, directory, upstream)
    table_counts, column_counts = Counter(), Counter()
    skipped = 0
    for row in read_json(questions_path):
        try:
            fields = converter.extract_metadata(row["SQL"], schemas[row["db_id"]])
        except SqlglotError:
            skipped += 1
            continue
        if not fields:
            skipped += 1
            continue
        table_counts[len(fields)] += 1
        column_counts.update(len(field["columns"]) for field in fields)
    profile = {
        "reference": "BIRDtrain",
        "inputs": inputs,
        "tables": sorted([size, count] for size, count in table_counts.items()),
        "columns": sorted([size, count] for size, count in column_counts.items()),
        "used_questions": sum(table_counts.values()),
        "skipped_questions": skipped,
    }
    if not table_counts or not column_counts:
        raise ValueError("Sampling reference has no usable metadata")
    write_json(stored, profile)
    return profile


def sample_schemas(graph, root_node, schemas, profile, count, seed):
    """Use uniform random walks and the upstream table/column count sampling."""
    rng = random.Random(seed)
    wanted_tables, table_weights = zip(*profile["tables"], strict=True)
    wanted_columns, column_weights = zip(*profile["columns"], strict=True)
    catalog = {db: {table["name"]: table for table in tables} for db, tables in schemas.items()}
    databases = tuple(graph[root_node])
    neighbors = {node: tuple(graph[node]) for node in graph}
    walk_length = 2 + 2 * max(wanted_tables)
    for _ in range(count):
        database = rng.choice(databases)
        table = rng.choice(neighbors[database])
        visited = dict.fromkeys([table])
        for _ in range(walk_length - 2):
            choices = neighbors[table]
            if not choices:
                break
            table = rng.choice(choices)
            visited[table] = None
        n_tables = rng.choices(wanted_tables, weights=table_weights)[0]
        metadata = []
        for table in list(visited)[:n_tables]:
            columns = catalog[database.name][table.name]["columns"]
            n_columns = min(len(columns), rng.choices(wanted_columns, weights=column_weights)[0])
            metadata.append({"name": table.name, "columns": [c["name"] for c in rng.sample(columns, n_columns)]})
        yield {"database": database.name, "metadata": metadata}


def test_workloads(dataset, candidate_ids):
    source = ROOT / "datasets" / dataset / "dev.json"
    rows = [
        {"question_id": row.get("question_id", i), "db_id": row["db_id"], "question": row["question"]}
        for i, row in enumerate(read_json(source))
    ]
    if len({row["question_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate question IDs in {dataset}")
    if any(row["db_id"] not in candidate_ids or not row["question"].strip() for row in rows):
        raise ValueError(f"Invalid test row in {dataset}")
    inputs = {"questions_sha256": sha256(source)}
    workloads = {"original": rows}
    path = PARAPHRASE_DIR / f"{dataset}.json"
    if path.exists():
        pairs = read_json(path)
        if (pairs["dataset"] != dataset or pairs["source"] != source.relative_to(ROOT).as_posix()
                or pairs["source_sha256"] != inputs["questions_sha256"]):
            raise ValueError(f"Paraphrase provenance differs from {dataset}")
        para = []
        for row, item in zip(rows, pairs["items"], strict=True):
            if (row["question_id"], row["db_id"], row["question"]) != (
                item["question_id"], item["db_id"], item["original_question"]
            ) or not item["paraphrase"].strip() or row["question"] == item["paraphrase"]:
                raise ValueError(f"Paraphrase pair differs at {dataset}/{row['question_id']}")
            para.append({**row, "question": item["paraphrase"]})
        workloads["paraphrase"] = para
        inputs["paraphrases_sha256"] = sha256(path)
    return workloads, inputs


def source_family(db):
    base, _, suffix = db.rpartition("_")
    return base if suffix in {"1", "2", "3"} else db


def retrieval_metrics(rows, ambiguous):
    total = len(rows)
    db_hits = sum(row["DB_result"] == row["db_id"] for row in rows)
    top5 = sum(row["db_id"] in row["candidate_DBs"][:5] for row in rows)
    metrics = {"questions": total, "correct": db_hits, "db_recall_at_1": db_hits / total,
               "top5_correct": top5, "db_recall_at_5": top5 / total,
               "queries_with_five_candidates": sum(len(row["candidate_DBs"]) >= 5 for row in rows)}
    if ambiguous:
        family_hits = sum(source_family(row["DB_result"]) == source_family(row["db_id"]) for row in rows)
        metrics.update({"family_correct": family_hits, "family_accuracy": family_hits / total})
    return metrics


def audit_predictions(path, inputs, metrics, *, ambiguous, sequence_count):
    """Reconstruct the DB ordering and verify the exported scores against the inputs."""
    records = read_json(path)
    if len(records) != len(inputs):
        raise ValueError(f"Incorrect number of predictions in {path}")
    exact = top5 = family = 0
    for row, source in zip(records, inputs, strict=True):
        if any(row[key] != value for key, value in source.items()):
            raise ValueError(f"Input mismatch in {path} at question {source['question_id']}")
        if len(row["candidate_schemas"]) != sequence_count:
            raise ValueError(f"Missing candidate sequences in {path} at question {source['question_id']}")
        seen, ordered = set(), []
        for schema in row["candidate_schemas"]:
            database = schema["database"]
            if database not in seen:
                seen.add(database)
                ordered.append(database)
        if ordered != row["candidate_DBs"] or ordered[0] != row["DB_result"]:
            raise ValueError(f"Ranking mismatch in {path} at question {source['question_id']}")
        exact += ordered[0] == source["db_id"]
        top5 += source["db_id"] in ordered[:5]
        family += source_family(ordered[0]) == source_family(source["db_id"])
    expected = {"questions": len(records), "correct": exact, "top5_correct": top5,
                "db_recall_at_1": exact / len(records), "db_recall_at_5": top5 / len(records)}
    if ambiguous:
        expected.update({"family_correct": family, "family_accuracy": family / len(records)})
    if any(metrics[key] != value for key, value in expected.items()):
        raise ValueError(f"Metrics do not match exported predictions in {path}")
    return {"file": path.name, "sha256": sha256(path), "verified_questions": len(records)}
