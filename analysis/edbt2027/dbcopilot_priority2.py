"""Audit clone routing and recover timings from the completed DBCopilot campaign."""

import argparse
from collections import Counter
from pathlib import Path

from dbcopilot_catalogs import CATALOGS, audit_predictions, source_family, test_workloads
from priority2_data import ROOT, read, write_csv

CAMPAIGN = ROOT / "results" / "edbt2027" / "dbcopilot" / "paper_protocol"
RESUMED_SYNTHESIS = {"SPIDERdev1.0"}
RESUMED_TRAINING = {"SPIDERdev1.0", "SPIDERtrain"}


def audit(campaign, output):
    results, details, routes = [], [], []
    for dataset in CATALOGS:
        folder = campaign / dataset
        schemas = read(folder / "schemas.json")
        workloads, _ = test_workloads(dataset, set(schemas))
        summary = read(folder / "summary.json")
        synthesis = read(folder / "synthetic_summary.json")
        train = read(folder / "train_summary.json")
        path = folder / "original_predictions.json"
        predictions = read(path)
        metrics = summary["workloads"]["original"]
        ambiguous = dataset.endswith("-ambiguous")
        actual = audit_predictions(path, workloads["original"], metrics, ambiguous=ambiguous, sequence_count=10)
        if actual != read(folder / "audit.json")["workloads"]["original"]:
            raise ValueError(f"{dataset}: archived prediction audit changed")
        invalid = sum(row["DB_result"] not in schemas for row in predictions)
        invalid_candidates = sum(item["database"] not in schemas
                                 for row in predictions for item in row["candidate_schemas"])
        if invalid != metrics["invalid_database_predictions"]:
            raise ValueError(f"{dataset}: archived invalid-ID count disagrees")
        n = len(predictions)
        hits = metrics.get("family_correct")
        family_names = {source_family(db) for db in schemas} if ambiguous else set()
        if ambiguous and any(sum(source_family(db) == name for db in schemas) != 3 for name in family_names):
            raise ValueError(f"{dataset}: expected three clones per family")
        timing_files = ("train_summary.json", "train_manifest.json", "synthetic.jsonl", "synthesis_manifest.json")
        timing_archive = folder / "artifact_timestamps.json"
        timestamps = read(timing_archive) if timing_archive.is_file() else {
            name: (folder / name).stat().st_mtime for name in timing_files
        }
        training_interval = timestamps["train_summary.json"] - timestamps["train_manifest.json"]
        synthesis_interval = timestamps["synthetic.jsonl"] - timestamps["synthesis_manifest.json"]
        results.append({
            "dataset": dataset, "databases": len(schemas), "families": len(family_names) if ambiguous else "",
            "questions": n, "exact_correct": metrics["correct"], "exact_accuracy": metrics["correct"] / n,
            "family_correct": hits, "family_accuracy": hits / n if hits is not None else "",
            "clone_given_family": metrics["correct"] / hits if hits else "",
            "invalid_top1_ids": invalid, "invalid_database_ids_in_sequences": invalid_candidates,
            "schema_sequences": n * 10, "invalid_table_sequences": metrics["invalid_schema_sequences"],
            "synthetic_questions": synthesis["questions"],
            "synthesis_last_session_s": synthesis["last_session_seconds"],
            "synthesis_resumed": dataset in RESUMED_SYNTHESIS,
            "synthesis_artifact_interval_s": synthesis_interval if synthesis_interval > 0 else "",
            "training_last_session_s": train["elapsed_seconds"],
            "training_resumed": dataset in RESUMED_TRAINING,
            "training_artifact_interval_s": training_interval if training_interval > 0 else "",
        })
        if not ambiguous:
            continue
        family_counts = Counter()
        for row in predictions:
            gold_db, db = row["db_id"], row["DB_result"]
            gold_family, family = source_family(gold_db), source_family(db)
            details.append({"dataset": dataset, "question_id": row["question_id"], "gold": gold_db,
                            "prediction": db, "valid_database_id": int(db in schemas),
                            "family_correct": int(gold_family == family), "exact_correct": int(gold_db == db)})
            family_counts[gold_family, gold_db, db] += 1
        routes.extend(
            {"dataset": dataset, "gold_family": family, "gold_db": gold, "predicted_db": db, "questions": count}
            for (family, gold, db), count in sorted(family_counts.items())
        )
    write_csv(output / "dbcopilot_catalogs.csv", results)
    write_csv(output / "dbcopilot_predictions.csv", details)
    write_csv(output / "dbcopilot_clone_routes.csv", routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    audit(args.campaign, args.output_dir)
