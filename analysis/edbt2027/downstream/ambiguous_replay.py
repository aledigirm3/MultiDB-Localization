"""Replay archived R on ambiguous clones, keeping the gold execution fixed."""

import argparse
import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from execution import execute, extract_sql, gold_result, score
from run import (ROOT, DATASETS, Campaign, Question, Schema, GENERATOR_SYSTEM,
                 GOLD_TIMEOUT, load_json, save_json, parse_table_selection,
                 select_tables, select_attributes)


ARCHIVE = ROOT / "results_EDBT2027"
METHODS = ("Gold", "Hybrid-DB", "Iterative-JAR", "DBCopilot")
SIZES = {"SPIDERdev1.0": 34, "BIRDdev": 126, "ARCHER": 28}


def family(db):
    base, suffix = db.rsplit("_", 1)
    if suffix not in {"1", "2", "3"}:
        raise ValueError(f"Unexpected clone ID: {db}")
    return base


def samples(dataset):
    tag = dataset + "-ambiguous"
    stem = DATASETS[dataset]
    directory = ROOT / "datasets" / tag
    queries = load_json(directory / "dev.json")
    if len(queries) != SIZES[dataset]:
        raise ValueError(f"{dataset}: incorrect number of samples")
    originals = load_json(directory.parent / dataset / "dev_tables.json")
    schemas = {row["db_id"]: row for row in originals}
    for row in load_json(directory / "dev_tables.json"):
        standard = schemas[family(row["db_id"])]
        for field in ("table_names_original", "column_names_original", "column_types", "primary_keys", "foreign_keys"):
            if row[field] != standard[field]:
                raise ValueError(f"{row['db_id']}: incompatible {field}")
    arms = {}
    with (ARCHIVE / "downstream" / "point4" / "full" / dataset / "predictions.jsonl").open(encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            key = row["db_id"], row["question"], row["gold_sql"]
            arms[key] = row if key not in arms else None
    predictions = {
        "Hybrid-DB": load_json(ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval" / f"{stem}_DB_extractor_ambiguous.json"),
        "Iterative-JAR": load_json(ROOT / "results_DB_retrieval_JARiterative" / "DB_retrieval" / f"{stem}_DB_extractor_ambiguous.json"),
        "DBCopilot": load_json(ARCHIVE / "dbcopilot" / "paper_protocol" / tag / "original_predictions.json"),
    }
    if any(len(rows) != len(queries) for rows in predictions.values()):
        raise ValueError(f"{dataset}: retrieval predictions incomplete")
    for i, row in enumerate(queries):
        qid, db, text = row.get("question_id", i), row["db_id"], row["question"]
        sql = row.get("SQL") or row["query"]
        arm = arms[family(db), text, sql]
        if arm is None:
            raise ValueError(f"Ambiguous match: {dataset}/{qid}")
        targets = {"Gold": db}
        for method, entries in predictions.items():
            saved = entries[i]
            if (qid, db, text) != (saved["question_id"], saved["db_id"], saved["question"]):
                raise ValueError(f"{dataset}/{qid}: misalignment for {method}")
            targets[method] = saved["DB_result"]
        yield qid, db, text, sql, arm, targets


def wrong_family_sql(campaign, dataset, index, text, db):
    """Reconstruct R on the selected schema once per question and predicted family."""
    root = ROOT / "datasets" / dataset
    schema = Schema(next(s for s in load_json(root / "dev_tables.json") if s["db_id"] == db))
    q = Question(dataset, index, db, text, "", root / "dev_databases" / db / f"{db}.sqlite", {})
    descriptions = load_json(ROOT / "src" / "schema_linking" / "tables_extraction" /
                             f"{DATASETS[dataset]}_table_descriptions.json")[db]
    archived = load_json(ROOT / "results_gpt-oss-120b-R" / "ATT_retrieval" / f"{DATASETS[dataset]}_ATT_extractor.json")
    matched = [r for r in archived if r["question"] == text and r["DB_result"] == db]
    if len(matched) == 1:
        selected = schema.select(matched[0]["TAB_result"], matched[0]["ATT_result"])
        source = "archived_r_selection"
    else:
        neighbors = {(doc["db"], doc["table"]): doc["joinable_tables"] for doc in load_json(root / "doc.json")}
        lines = [f"database: {db}"]
        for table, description in descriptions.items():
            linked = neighbors[db, table]
            suffix = f" (Directly joinable tables: {', '.join(linked)})" if linked else ""
            lines.append(f"{table}: {description}{suffix}")
        context = "\n".join(lines) + "\n"
        def table_call(messages):
            return campaign.invoke(q, f"{db}:tables", messages, temperature=0.1)
        answer = select_tables(text, context, query_function=table_call)
        names = set(parse_table_selection(answer, text, descriptions))
        tables = [t for t in descriptions if t in names]
        refs = []
        if tables:
            def column_call(messages):
                return campaign.invoke(q, f"{db}:r", messages, temperature=0.1)
            answer = select_attributes(text, schema.attributes_input(tables), "r", query_function=column_call)
            refs = [part.strip() for part in answer.split(",")]
        selected = schema.select(tables, refs)
        source = "recomputed_r_selection"
    rendered = schema.generator_schema(selected)
    prediction = ""
    if rendered:
        messages = [{"role": "system", "content": GENERATOR_SYSTEM},
                    {"role": "user", "content": f"Schema:\n{rendered}\n\nQuestion:\n{text}"}]
        prediction = extract_sql(campaign.invoke(q, f"{db}:sql_r", messages))
    return {"schema": rendered, "sql": prediction, "selection": source}


def summarize(results):
    rows = []
    for dataset in (*DATASETS, "all"):
        for method in METHODS:
            items = [r for r in results if (dataset == "all" or r["dataset"] == dataset) and r["method"] == method]
            counts = Counter()
            for r in items:
                counts[r["route"]] += 1
                counts[r["route"] + "_match"] += int(bool(r["correct"]))
                counts["pending"] += r["status"] == "pending"
            rows.append({"dataset": dataset, "method": method, "questions": len(items),
                         "execution_correct": sum(bool(r["correct"]) for r in items),
                         **{key: counts[key] for key in ("exact", "exact_match", "wrong_clone", "wrong_clone_match",
                                                       "wrong_family", "wrong_family_match", "pending")}})
    return rows


def run(output, generate, budget):
    output.mkdir(parents=True, exist_ok=True)
    journal = output / "regenerated.json"
    if not generate and not journal.exists():
        journal = ARCHIVE / "downstream" / "ambiguous_replay" / "regenerated.json"
    saved = load_json(journal) if journal.exists() else {}
    results = []
    pending = {}
    for dataset in DATASETS:
        folder = ROOT / "datasets" / (dataset + "-ambiguous") / "dev_databases"
        for qid, db, text, sql, arm, targets in samples(dataset):
            gold = gold_result(folder / db / f"{db}.sqlite", sql, GOLD_TIMEOUT)
            executions = {}
            for method, target in targets.items():
                route = "exact" if db == target else "wrong_clone" if family(db) == family(target) else "wrong_family"
                row = {"dataset": dataset, "question_id": qid, "original_index": arm["index"], "gold": db,
                       "target": target, "method": method, "route": route, "question": text, "gold_sql": sql,
                       "gold_rows": len(gold), "gold_example": repr(gold[:1])[:150]}
                if route == "wrong_family":
                    key = f"{dataset}:{arm['index']}:{family(target)}"
                    if key not in saved:
                        pending[key] = (dataset, arm["index"], text, family(target))
                        results.append({**row, "status": "pending", "correct": None, "sql": "", "generation": key})
                        continue
                    if (text, family(target)) != (saved[key]["question"], saved[key]["family"]):
                        raise ValueError(f"Archived regeneration changed: {key}")
                    prediction = saved[key]["sql"]
                    row["generation"] = key
                else:
                    prediction = arm["arms"]["r"]["sql"]
                    row["generation"] = "archived_r"
                target_db = folder / target / f"{target}.sqlite"
                if (target, prediction) not in executions:
                    outcome = score(dataset, target_db, sql, gold, prediction, 30)
                    if outcome["status"] == "timeout":
                        outcome = score(dataset, target_db, sql, gold, prediction, 180)
                    executions[target, prediction] = outcome
                outcome = executions[target, prediction]
                if outcome["status"] == "timeout":
                    raise TimeoutError(f"{dataset}/{qid}/{target}")
                if route != "exact" and outcome["correct"]:
                    actual = execute(target_db, prediction, 180)
                    row["actual_rows"] = len(actual)
                    row["actual_example"] = repr(actual[:1])[:150]
                    row["identical_rows"] = actual == gold
                results.append({**row, **outcome, "sql": prediction})
        print(f"{dataset} completed", flush=True)
    if pending and not generate:
        raise ValueError(f"Missing wrong-family query generations: {list(pending)}")
    if pending:
        campaign = Campaign(output / "regeneration.sqlite", 1, budget)
        with closing(campaign.store):
            for key, task in pending.items():
                print("Generating R for", key, flush=True)
                result = wrong_family_sql(campaign, *task)
                saved[key] = {"question": task[2], "family": task[3], **result}
                save_json(journal, saved)
            calls = [{"question": q, "stage": stage, "signature": signature, "response": json.loads(response)}
                     for q, stage, signature, response in campaign.store.execute("SELECT * FROM calls ORDER BY question, stage")]
            save_json(output / "usage.json", {"calls": calls, "cost_usd": campaign.spent})
        return run(output, False, budget)
    with (output / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for row in results:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    rows = summarize(results)
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print((output / "summary.csv").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generate", action="store_true", help="Run missing wrong-family selections and SQL on Bedrock")
    parser.add_argument("--budget-usd", type=float, default=0.25)
    args = parser.parse_args()
    run(args.output_dir.resolve(), args.generate, args.budget_usd)
