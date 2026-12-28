"""Execute archived full-schema SQL on the same gold clones as the R replay."""

import argparse
import json
from pathlib import Path

from ambiguous_replay import ARCHIVE, DATASETS, GOLD_TIMEOUT, ROOT, gold_result, samples, score


def replay():
    with (ARCHIVE / "downstream/ambiguous_replay/predictions.jsonl").open(encoding="utf-8-sig") as file:
        baseline = {(row["dataset"], row["question_id"]): row
                    for row in map(json.loads, file) if row["method"] == "Gold"}
    for dataset in DATASETS:
        folder = ROOT / "datasets" / (dataset + "-ambiguous") / "dev_databases"
        for qid, db, _, sql, arm, _ in samples(dataset):
            reduced = baseline.pop((dataset, qid))
            if (db, sql, arm["index"]) != (reduced["gold"], reduced["gold_sql"], reduced["original_index"]):
                raise ValueError(f"Misaligned R prediction: {dataset}/{qid}")
            path = folder / db / f"{db}.sqlite"
            full = arm["arms"]["full"]
            gold = gold_result(path, sql, GOLD_TIMEOUT)
            outcome = score(dataset, path, sql, gold, full["sql"], 30)
            if outcome["status"] == "timeout":
                outcome = score(dataset, path, sql, gold, full["sql"], 180)
            if outcome["status"] == "timeout":
                raise TimeoutError(f"{dataset}/{qid}")
            row = {
                "dataset": dataset, "question_id": qid, "original_index": arm["index"],
                "gold_db": db, "sql": full["sql"], "original_correct": full["correct"],
                "r_correct": reduced["correct"], "correct": outcome["correct"], "status": outcome["status"],
            }
            if "error" in outcome:
                row["error"] = outcome["error"]
            yield row
    if baseline:
        raise ValueError("Unmatched R predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/edbt2027/downstream/ambiguous_full_replay")
    args = parser.parse_args()
    rows = list(replay())
    expected = ARCHIVE / "downstream/ambiguous_full_check/predictions.jsonl"
    with expected.open(encoding="utf-8-sig") as file:
        if rows != list(map(json.loads, file)):
            raise ValueError("Full-schema execution differs from the archive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Verified {sum(row['correct'] for row in rows)}/{len(rows)} full-schema executions on gold clones.")
