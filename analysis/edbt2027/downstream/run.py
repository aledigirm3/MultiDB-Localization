"""Compare schema linkers at a fixed gold database and a fixed SQL generator."""

import argparse
import csv
import hashlib
import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from time import perf_counter

from botocore.config import Config
from botocore.session import get_session

from execution import extract_sql, gold_result, score
from schemas import Schema, din_references

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from llm import convert_messages_for_bedrock, extract_text_from_response
from schema_linking.attributes_extraction.attributes_extractor import get_llm_response as select_attributes
from schema_linking.tables_extraction.tables_extractor import get_llm_response as select_tables, parse_table_selection

DATASETS = {"SPIDERdev1.0": "SPIDERdev1", "BIRDdev": "BIRDdev", "ARCHER": "ARCHER"}
ARMS = ("full", "r", "sr", "din")
MODEL = "openai.gpt-oss-120b-1:0"
REGION = "eu-central-1"
MAX_TOKENS = 4096
GOLD_TIMEOUT = 180
INPUT_RATE = 0.20 / 1_000_000
OUTPUT_RATE = 0.79 / 1_000_000
GENERATOR_SYSTEM = (
    "Write one read-only SQLite SELECT query that answers the question. "
    "You may use WITH clauses and subqueries. Use only the tables and columns provided in the schema. "
    "Respect the schema identifiers and quote names when needed. "
    "Return only the SQL query, without Markdown or explanation."
)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(row):
    return row["db_id"], row["question"], row.get("SQL", row.get("query"))


@dataclass(frozen=True)
class Question:
    dataset: str
    index: int
    db_id: str
    text: str
    gold_sql: str
    database: Path
    archives: dict

    @property
    def id(self):
        return f"{self.dataset}:{self.index:05d}"

    @property
    def needs_rerun(self):
        return self.archives["r"]["DB_result"] != self.db_id


def load_benchmark(dataset, manifest):
    name = DATASETS[dataset]
    root = ROOT / "datasets" / dataset
    description_root = ROOT / "src" / "schema_linking" / "tables_extraction"
    archive_paths = {
        arm: ROOT / f"results_gpt-oss-120b-{arm.upper()}" / "ATT_retrieval" / f"{name}_ATT_extractor.json"
        for arm in ("r", "sr")
    }
    inputs = [root / "dev.json", root / "dev_tables.json", root / "doc.json",
              description_root / f"{name}_table_descriptions.json", *archive_paths.values()]
    for path in inputs:
        manifest[str(path.relative_to(ROOT))] = digest(path.read_bytes())
    rows, schemas, docs, descriptions = map(load_json, inputs[:4])
    archives = {}
    for arm, path in archive_paths.items():
        archive = defaultdict(deque)
        for row in load_json(path):
            archive[key(row)].append(row)
        archives[arm] = archive

    questions = []
    for index, row in enumerate(rows):
        db_id, text, gold_sql = key(row)
        database = root / "dev_databases" / db_id / f"{db_id}.sqlite"
        if not gold_sql or not database.is_file():
            raise ValueError(f"{dataset}:{index}: missing gold SQL or SQLite database")
        matched = {arm: archive[key(row)].popleft() for arm, archive in archives.items()}
        if matched["r"]["DB_result"] != matched["sr"]["DB_result"] or set(matched["r"]["TAB_result"]) != set(matched["sr"]["TAB_result"]):
            raise ValueError(f"{dataset}:{index}: R/SR archive mismatch")
        questions.append(Question(dataset, index, db_id, text, gold_sql, database, matched))
    if any(queue for archive in archives.values() for queue in archive.values()):
        raise ValueError(f"{dataset}: unused archive entries")
    schemas = {row["db_id"]: Schema(row) for row in schemas}
    joinable = {(row["db"], row["table"]): row["joinable_tables"] for row in docs}
    table_contexts = {}
    for db in {q.db_id for q in questions}:
        lines = [f"database: {db}"]
        for table, description in descriptions[db].items():
            neighbors = joinable[(db, table)]
            suffix = f" (Directly joinable tables: {', '.join(neighbors)})" if neighbors else ""
            lines.append(f"{table}: {description}{suffix}")
        table_contexts[db] = "\n".join(lines) + "\n"
    return questions, schemas, descriptions, table_contexts


def pilot_sample(questions, size):
    pool = list(questions)
    random.Random(42).shuffle(pool)
    repair = next(q for q in pool if q.needs_rerun)
    selected, databases = [repair], {repair.db_id}
    for item in pool:
        if len(selected) == size:
            break
        if item.db_id not in databases:
            selected.append(item)
            databases.add(item.db_id)
    selected_ids = {item.id for item in selected}
    selected.extend([item for item in pool if item.id not in selected_ids][:size - len(selected)])
    return sorted(selected, key=lambda q: q.index)


class Campaign:
    def __init__(self, path, workers, budget):
        self.store = sqlite3.connect(path, check_same_thread=False)
        self.store.execute("PRAGMA journal_mode=WAL")
        self.store.execute("CREATE TABLE IF NOT EXISTS calls (question TEXT, stage TEXT, signature TEXT, response TEXT, PRIMARY KEY(question, stage))")
        self.store.execute("CREATE TABLE IF NOT EXISTS results (question TEXT PRIMARY KEY, payload TEXT)")
        self.store.commit()
        self.lock = Lock()
        self.stop = Event()
        self.budget = budget
        self.reserved = 0.0
        self.spent = sum(self.cost(json.loads(row[0])["usage"]) for row in self.store.execute("SELECT response FROM calls"))
        self.client = get_session().create_client(
            "bedrock-runtime", region_name=REGION,
            config=Config(max_pool_connections=workers, connect_timeout=10, read_timeout=90,
                          retries={"mode": "standard", "total_max_attempts": 6}),
        )

    @staticmethod
    def cost(usage):
        return usage["inputTokens"] * INPUT_RATE + usage["outputTokens"] * OUTPUT_RATE

    def invoke(self, question, stage, messages, temperature=0.0):
        system, conversation = convert_messages_for_bedrock(messages)
        request = {
            "modelId": MODEL, "messages": conversation,
            "inferenceConfig": {"temperature": temperature, "maxTokens": MAX_TOKENS},
        }
        if system:
            request["system"] = system
        serialized = json_text(request).encode()
        signature = digest(serialized)
        reservation = (len(serialized) + 256) * INPUT_RATE + MAX_TOKENS * OUTPUT_RATE
        with self.lock:
            row = self.store.execute("SELECT signature, response FROM calls WHERE question=? AND stage=?", (question.id, stage)).fetchone()
            if row:
                if row[0] != signature:
                    raise ValueError(f"{question.id}/{stage}: saved request differs")
                return json.loads(row[1])["text"]
            if self.stop.is_set():
                raise RuntimeError("Run stopped after a failed request")
            if self.spent + self.reserved + reservation > self.budget:
                self.stop.set()
                raise RuntimeError(f"Budget reached at an estimated USD {self.spent:.2f} billed")
            self.reserved += reservation
        started = perf_counter()
        try:
            response = self.client.converse(**request)
            record = {
                "text": extract_text_from_response(response), "usage": response["usage"],
                "stop_reason": response.get("stopReason"),
                "request_id": response["ResponseMetadata"]["RequestId"],
                "sdk_retries": response["ResponseMetadata"].get("RetryAttempts", 0),
                "wall_s": perf_counter() - started,
            }
            with self.lock, self.store:
                self.store.execute("INSERT INTO calls VALUES (?,?,?,?)", (question.id, stage, signature, json_text(record)))
                self.spent += self.cost(record["usage"])
            return record["text"]
        except Exception:
            self.stop.set()
            raise
        finally:
            with self.lock:
                self.reserved -= reservation

    def evaluate(self, q, schema, descriptions, context, timeout):
        with self.lock:
            saved = self.store.execute("SELECT payload FROM results WHERE question=?", (q.id,)).fetchone()
        if saved:
            return json.loads(saved[0])

        try:
            gold = gold_result(q.database, q.gold_sql, GOLD_TIMEOUT)
        except (sqlite3.Error, TimeoutError) as error:
            raise RuntimeError(f"{q.id} ({q.db_id}): gold SQL failed") from error
        selections = {"full": schema.full()}
        if q.needs_rerun:
            def reselect_tables(messages):
                return self.invoke(q, "reselect_tables", messages, temperature=0.1)

            response = select_tables(q.text, context, query_function=reselect_tables)
            selected = set(parse_table_selection(response, q.text, descriptions))
            tables = [table for table in descriptions if table in selected]
            for arm in ("r", "sr"):
                refs = []
                if tables:
                    def reselect_columns(messages):
                        return self.invoke(q, f"reselect_{arm}", messages, temperature=0.1)

                    response = select_attributes(q.text, schema.attributes_input(tables), arm, query_function=reselect_columns)
                    refs = [part.strip() for part in response.split(",")]
                selections[arm] = schema.select(tables, refs)
        else:
            for arm, row in q.archives.items():
                selections[arm] = schema.select(row["TAB_result"], row["ATT_result"])

        din = self.invoke(q, "link_din", [{"role": "user", "content": schema.din_prompt(q.text)}])
        references = din_references(din)
        selections["din"] = schema.select([], references or [])
        outcomes = {}
        for arm, selection in selections.items():
            rendered = schema.generator_schema(selection)
            prediction = ""
            if rendered:
                messages = [
                    {"role": "system", "content": GENERATOR_SYSTEM},
                    {"role": "user", "content": f"Schema:\n{rendered}\n\nQuestion:\n{q.text}"},
                ]
                prediction = extract_sql(self.invoke(q, f"sql_{arm}", messages))
                outcome = score(q.dataset, q.database, q.gold_sql, gold, prediction, timeout)
            else:
                status = "link_format_error" if arm == "din" and references is None else "empty_schema"
                outcome = {"correct": False, "status": status}
            outcomes[arm] = {
                **outcome, "sql": prediction, "schema": rendered, "tables": len(selection.tables),
                "columns": len(selection.columns), "discarded_links": selection.discarded,
            }
        result = {
            "dataset": q.dataset, "index": q.index, "question": q.text, "db_id": q.db_id,
            "gold_sql": q.gold_sql, "gold_rows": len(gold), "recomputed_rs": q.needs_rerun,
            "din_links": references, "arms": outcomes,
        }
        with self.lock, self.store:
            self.store.execute("INSERT INTO results VALUES (?,?)", (q.id, json_text(result)))
        return result


def export(campaign, questions, folder):
    folder.mkdir(parents=True, exist_ok=True)
    summary, usage = [], defaultdict(Counter)
    groups = defaultdict(list)
    for question in questions:
        row = campaign.store.execute("SELECT payload FROM results WHERE question=?", (question.id,)).fetchone()
        if row:
            groups[question.dataset].append(json.loads(row[0]))
        for stage, record_json in campaign.store.execute("SELECT stage,response FROM calls WHERE question=?", (question.id,)):
            record = json.loads(record_json)
            usage[stage].update(record["usage"])
            usage[stage]["calls"] += 1
            usage[stage]["sdk_retries"] += record["sdk_retries"]
            usage[stage][f'stop_{record["stop_reason"]}'] += 1
    for dataset in DATASETS:
        rows = groups[dataset]
        target = folder / dataset
        target.mkdir(exist_ok=True)
        (target / "predictions.jsonl").write_text("".join(json_text(row) + "\n" for row in rows), encoding="utf-8")
        for arm in ARMS:
            statuses = Counter(row["arms"][arm]["status"] for row in rows)
            correct = statuses["correct"]
            summary.append({
                "dataset": dataset, "arm": arm, "completed": len(rows),
                "planned": sum(q.dataset == dataset for q in questions),
                "correct": correct, "ex_pct": 100 * correct / len(rows) if rows else None,
                "statuses": dict(statuses),
            })
    save_json(folder / "summary.json", {
        "scores": summary, "usage_by_stage": usage,
        "cost_usd": sum(campaign.cost(counts) for counts in usage.values()),
    })
    with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["dataset", "arm", "completed", "planned", "correct", "ex_pct"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pilot-per-dataset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--budget-usd", type=float, default=20)
    parser.add_argument("--validate-inputs", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout <= 0 or args.pilot_per_dataset < 0 or args.budget_usd <= 0:
        parser.error("Workers, timeout and budget must be positive, and pilot size must be non-negative.")
    manifest = {
        "model": MODEL, "region": REGION, "timeout": args.timeout, "gold_timeout": GOLD_TIMEOUT,
        "max_output_tokens": MAX_TOKENS, "files": {},
    }
    for filename in ("din_sql_spider_prompt.txt", "run.py", "schemas.py", "execution.py"):
        manifest["files"][filename] = digest(Path(__file__).with_name(filename).read_bytes())
    benchmarks = {name: load_benchmark(name, manifest["files"]) for name in DATASETS}
    questions = [q for rows, *_ in benchmarks.values() for q in rows]
    if args.validate_inputs:
        for name, (rows, schemas, _, _) in benchmarks.items():
            for q in rows:
                schema = schemas[q.db_id]
                schema.din_prompt(q.text)
                schema.generator_schema(schema.full())
            print(f"{name}: {len(rows)} questions, {sum(q.needs_rerun for q in rows)} archive corrections")
        return
    if args.pilot_per_dataset:
        questions = [q for rows, *_ in benchmarks.values() for q in pilot_sample(rows, args.pilot_per_dataset)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.output_dir / "run.lock.sqlite", timeout=0)) as run_lock:
        run_lock.execute("BEGIN EXCLUSIVE")
        manifest_path = args.output_dir / "manifest.json"
        if manifest_path.exists() and load_json(manifest_path) != manifest:
            raise ValueError("This output directory contains a different experiment manifest.")
        if not manifest_path.exists():
            save_json(manifest_path, manifest)
        campaign = Campaign(args.output_dir / "checkpoints.sqlite", args.workers, args.budget_usd)
        folder = args.output_dir / ("pilot" if args.pilot_per_dataset else "full")

        def evaluate(question):
            _, schemas, descriptions, contexts = benchmarks[question.dataset]
            return campaign.evaluate(question, schemas[question.db_id], descriptions[question.db_id], contexts[question.db_id], args.timeout)

        print(f"Starting {len(questions)} questions with {args.workers} workers on {REGION}.", flush=True)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(evaluate, question) for question in questions]
                try:
                    for index, future in enumerate(futures, 1):
                        future.result()
                        if index % 20 == 0 or index == len(futures):
                            print(f"{index}/{len(futures)} questions complete, estimated USD {campaign.spent:.4f}.", flush=True)
                except BaseException:
                    campaign.stop.set()
                    for future in futures:
                        future.cancel()
                    raise
        finally:
            export(campaign, questions, folder)
            campaign.store.close()


if __name__ == "__main__":
    main()
