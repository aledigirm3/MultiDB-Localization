"""Verify the complete DBCopilot campaign and export its paired comparisons."""

import argparse
import csv
import gzip
import hashlib
from pathlib import Path

from dbcopilot_catalogs import CATALOGS, ROOT, audit_predictions, read_json, sha256, test_workloads
from dbcopilot_evaluation import DECODER_REVISION, GENERATION, hybrid_reference


PARAPHRASE_REFERENCE = ROOT / "results_EDBT2027" / "paraphrases" / "runs" / "paraphrase_jar_2026-12-02"


def paraphrase_reference(dataset, original, paraphrase):
    rows = read_json(PARAPHRASE_REFERENCE / dataset / "paired_predictions.json")
    methods = ("full_hybrid", "full_hybrid_no_values", "iterative_jar")
    correct = {wording: dict.fromkeys(methods, 0) for wording in ("original", "paraphrase")}
    for row, before, after in zip(rows, original, paraphrase, strict=True):
        if (row["question_id"], row["gold_db"], row["original"], row["paraphrase"]) != (
            before["question_id"], before["db_id"], before["question"], after["question"],
        ):
            raise ValueError(f"Different paraphrase comparison inputs for {dataset}/{before['question_id']}")
        for wording, scores in correct.items():
            for method in methods:
                scores[method] += row[f"{method}_{wording}"] == row["gold_db"]
    return correct


def verify_catalog(root, dataset, archive_only=False):
    directory = root / dataset
    result = read_json(directory / "summary.json")
    catalog = read_json(directory / "manifest.json")
    training = read_json(directory / "train_manifest.json")
    trained = read_json(directory / "train_summary.json")
    synthesis = read_json(directory / "synthetic_summary.json")
    evaluation = read_json(directory / "evaluation_manifest.json")
    audit = read_json(directory / "audit.json")
    schemas = read_json(directory / "schemas.json")
    workloads, inputs = test_workloads(dataset, set(schemas))
    if (catalog["dataset"] != dataset or result["dataset"] != dataset
            or catalog["test_inputs"] != inputs or catalog["candidate_database_ids"] != sorted(schemas)
            or catalog["schema_sha256"] != sha256(ROOT / "datasets" / dataset / "dev_tables.json")
            or catalog["converted_schema_sha256"] != sha256(directory / "schemas.json")):
        raise ValueError(f"Catalog provenance differs in {dataset}")
    synthetic_path = directory / "synthetic.jsonl"
    if archive_only and not synthetic_path.exists():
        with gzip.open(directory / "synthetic.jsonl.gz", "rb") as stream:
            synthetic_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        synthetic_hash = sha256(synthetic_path)
    if (synthesis["questions"] != 100_000 or synthesis["covered_tables"] != catalog["candidate_tables"]
            or synthesis["sha256"] != training["synthetic_sha256"]
            or synthesis["sha256"] != synthetic_hash
            or training["epochs"] != 20 or trained["epochs"] != 20.0
            or trained["training_questions"] != 90_000 or trained["validation_questions"] != 10_000
            or trained["global_step"] != 56_260):
        raise ValueError(f"Unexpected synthesis or training budget in {dataset}")
    checkpoint_path = directory / "router" / "model.safetensors"
    checkpoint_hash = trained["model_sha256"] if archive_only and not checkpoint_path.exists() else sha256(checkpoint_path)
    if (any(data["checkpoint_sha256"] != checkpoint_hash for data in (result, evaluation, audit))
            or trained["model_sha256"] != checkpoint_hash or evaluation["generation"] != GENERATION
            or evaluation["decoder_revision"] != DECODER_REVISION):
        raise ValueError(f"Unexpected checkpoint or decoder in {dataset}")
    if (set(workloads) != set(result["workloads"]) or set(workloads) != set(audit["workloads"])
            or catalog["test_questions"] != {key: len(rows) for key, rows in workloads.items()}):
        raise ValueError(f"Unexpected test conditions in {dataset}")

    reference = hybrid_reference(dataset, workloads["original"])
    if reference["status"] != "aligned" or reference != result["hybrid_original_reference"]:
        raise ValueError(f"Hybrid-DB reference differs in {dataset}")
    references = {"original": {"full_hybrid": reference["correct"]}}
    if "paraphrase" in workloads:
        references = paraphrase_reference(dataset, workloads["original"], workloads["paraphrase"])
        if references["original"]["full_hybrid"] != reference["correct"]:
            raise ValueError(f"Hybrid-DB references disagree in {dataset}")

    comparisons = []
    predictions = {}
    table_names = {db: {table["name"] for table in tables} for db, tables in schemas.items()}
    for name, rows in workloads.items():
        metrics = result["workloads"][name]
        path = directory / f"{name}_predictions.json"
        verified = audit_predictions(path, rows, metrics, ambiguous=dataset.endswith("-ambiguous"),
                                     sequence_count=GENERATION["num_return_sequences"])
        if verified != audit["workloads"][name]:
            raise ValueError(f"Saved audit differs for {dataset}/{name}")
        predictions[name] = read_json(path)
        incomplete_tables = 0
        for row in predictions[name]:
            for schema in row["candidate_schemas"]:
                db = schema["database"]
                if db not in table_names:
                    raise ValueError(f"Unknown candidate database for {dataset}/{name}")
                tables = schema["tables"]
                for position, table in enumerate(tables):
                    if table in table_names[db]:
                        continue
                    if position != len(tables) - 1 or not any(name.startswith(table) for name in table_names[db]):
                        raise ValueError(f"Invalid table sequence for {dataset}/{name}")
                    incomplete_tables += 1
        if metrics["invalid_database_predictions"] or incomplete_tables != metrics["invalid_schema_sequences"]:
            raise ValueError(f"Schema diagnostics differ in {dataset}/{name}")
        comparisons.append({
            "dataset": dataset, "wording": name, "db_candidates": len(schemas), "questions": len(rows),
            "dbcopilot_correct": metrics["correct"], "dbcopilot_db_recall_at_1": metrics["db_recall_at_1"],
            "dbcopilot_top5_correct": metrics["top5_correct"], "dbcopilot_db_recall_at_5": metrics["db_recall_at_5"],
            "dbcopilot_family_correct": metrics.get("family_correct"),
            "dbcopilot_family_accuracy": metrics.get("family_accuracy"),
            "hybrid_db_correct": references[name]["full_hybrid"],
            "hybrid_db_recall_at_1": references[name]["full_hybrid"] / len(rows),
            "hybrid_no_values_correct": references[name].get("full_hybrid_no_values"),
            "iterative_jar_correct": references[name].get("iterative_jar"),
            "invalid_schema_sequences": metrics["invalid_schema_sequences"],
            "questioner_trained_on_source_workload": catalog["questioner_trained_on_source_workload"],
            "decoder_revision": evaluation["decoder_revision"], "checkpoint_sha256": checkpoint_hash,
        })
    if "paraphrase" in predictions:
        transitions = {"correct_to_wrong": 0, "wrong_to_correct": 0, "changed_db": 0}
        rows = read_json(directory / "paired_predictions.json")
        for before, after, row in zip(predictions["original"], predictions["paraphrase"], rows, strict=True):
            expected = {"question_id": before["question_id"], "db_id": before["db_id"],
                        "original": before["question"], "paraphrase": after["question"],
                        "dbcopilot_original": before["DB_result"], "dbcopilot_paraphrase": after["DB_result"]}
            if expected != row:
                raise ValueError(f"Paired prediction record differs in {dataset}/{row['question_id']}")
            old_hit = before["DB_result"] == before["db_id"]
            new_hit = after["DB_result"] == after["db_id"]
            transitions["correct_to_wrong"] += old_hit and not new_hit
            transitions["wrong_to_correct"] += new_hit and not old_hit
            transitions["changed_db"] += before["DB_result"] != after["DB_result"]
        if transitions != result["paired"]:
            raise ValueError(f"Paired transition counts differ in {dataset}")
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset", nargs="+", choices=CATALOGS)
    parser.add_argument("--export", action="store_true", help="Export only after all ten catalogs pass verification.")
    parser.add_argument("--archive-only", action="store_true", help="Verify archived data and predictions; compare recorded model hashes when weights are not installed.")
    args = parser.parse_args()
    if args.export and args.dataset:
        parser.error("--export requires every catalog")
    results = []
    missing = []
    for dataset in args.dataset or CATALOGS:
        if not (args.output_dir / dataset / "summary.json").exists():
            missing.append(dataset)
            continue
        rows = verify_catalog(args.output_dir, dataset, args.archive_only)
        results.extend(rows)
        for row in rows:
            print(f"{dataset}/{row['wording']}: {row['dbcopilot_correct']}/{row['questions']} verified", flush=True)
    if missing:
        print(f"Pending: {', '.join(missing)}", flush=True)
    if args.export:
        if missing or len(results) != 12:
            raise ValueError("The campaign must have 10 completed catalogs and 12 verified test conditions")
        path = args.output_dir / "verified_comparison.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        temporary.replace(path)
        print(path.resolve())


if __name__ == "__main__":
    main()
