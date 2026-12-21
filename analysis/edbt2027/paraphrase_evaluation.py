"""Evaluate the accepted ambiguous questions and their paired paraphrases."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from retrieval_performance import ROOT, build_catalog, read_json, retriever, save_json, score_queries
from DB_extractor_ablation import build_value_free_table_docs, evaluate_predictions, source_family


DATASETS = {
    "SPIDERdev1.0-ambiguous": "SPIDERdev1-ambiguous",
    "ARCHER-ambiguous": "ARCHER-ambiguous",
    "BIRDdev-ambiguous": "BIRDdev-ambiguous",
    "SPIDERtrain-ambiguous": "SPIDERtrain-ambiguous",
    "BEAVER-ambiguous": "BEAVER-ambiguous",
}
CONFIGURATIONS = ("full_hybrid", "full_hybrid_no_values")
WORDINGS = ("original", "paraphrase")

# Manual labels of the reference to the clone-discriminating value, set before scoring.
# The remaining questions replace that reference with a different expression.
RETAINED_IDS = {
    "SPIDERdev1.0-ambiguous": {0, 1, 2, 3, 8, 9, 10, 11, 12, 13},  # Volvo, Ben Jones
    "ARCHER-ambiguous": {4, 5},  # Gucci
}
ALREADY_INDIRECT_IDS = {"SPIDERdev1.0-ambiguous": set(), "ARCHER-ambiguous": {0, 1}}  # San Jose


def describe_input(path):
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def load_experiment(dataset, paraphrases_path=None):
    retrieval_id = DATASETS[dataset]
    paths = retriever.get_dataset_paths(retrieval_id)
    archive = ROOT / "results_DB_retrieval_ablation" / retrieval_id
    inputs = {
        "questions": paths["questions_path"],
        "table_documents": paths["doc_path"],
        "database_descriptions": paths["descriptions_path"],
        "paraphrases": paraphrases_path or Path(__file__).parent / "paraphrases" / f"{dataset}.json",
        **{config: archive / f"{config}.json" for config in CONFIGURATIONS},
    }
    manifest = {label: describe_input(path) for label, path in inputs.items()}
    original = read_json(inputs["questions"])
    paraphrases = read_json(inputs["paraphrases"])
    source = manifest["questions"]
    if (paraphrases["dataset"], paraphrases["source"], paraphrases["source_sha256"]) != (
        dataset, source["path"], source["sha256"]
    ):
        raise ValueError(f"{dataset}: paraphrases refer to a different source split")

    rows = []
    for index, (sample, item) in enumerate(zip(original, paraphrases["items"], strict=True)):
        question_id = retriever.sample_question_id(sample, index)
        if (sample["db_id"], question_id, sample["question"]) != (
            item["db_id"], item["question_id"], item["original_question"]
        ):
            raise ValueError(f"{dataset}: paraphrase alignment failed at row {index}")
        if not item["paraphrase"].strip() or item["paraphrase"] == sample["question"]:
            raise ValueError(f"{dataset}: missing paraphrase at row {index}")
        label = "reference_reworded" if dataset in RETAINED_IDS else "not_manually_labeled"
        if question_id in RETAINED_IDS.get(dataset, ()):
            label = "value_retained"
        if question_id in ALREADY_INDIRECT_IDS.get(dataset, ()):
            label = "already_indirect"
        rows.append({
            "question_id": question_id,
            "gold_db": sample["db_id"],
            "gold_family": source_family(sample["db_id"]),
            "original": sample["question"],
            "paraphrase": item["paraphrase"],
            "value_wording": label,
        })

    if len({row["question_id"] for row in rows}) != len(rows):
        raise ValueError(f"{dataset}: question IDs must be unique")
    references = {config: read_json(inputs[config]) for config in CONFIGURATIONS}
    for config, reference in references.items():
        for row, archived in zip(rows, reference, strict=True):
            if (row["question_id"], row["gold_db"], row["original"]) != (
                archived["question_id"], archived["db_id"], archived["question"]
            ):
                raise ValueError(f"{dataset}/{config}: archive differs at question {row['question_id']}")
    sql_targets = {(sample["db_id"], retriever.sample_sql(sample)) for sample in original}
    return inputs, manifest, rows, references, len(sql_targets)


def summarize(rows, config):
    def outcomes(wording):
        return [
            {"db_id": row["gold_db"], "DB_result": row[f"{config}_{wording}"]}
            for row in rows
        ]

    original, paraphrase = (outcomes(wording) for wording in WORDINGS)
    original_metrics = evaluate_predictions(original, ambiguous=True)
    paraphrase_metrics = evaluate_predictions(paraphrase, ambiguous=True)
    pairs = [
        (before["DB_result"] == before["db_id"], after["DB_result"] == after["db_id"])
        for before, after in zip(original, paraphrase, strict=True)
    ]
    return {
        "questions": len(rows),
        "original": original_metrics,
        "paraphrase": paraphrase_metrics,
        "delta_exact_pp": 100 * (paraphrase_metrics["accuracy"] - original_metrics["accuracy"]),
        "correct_to_wrong": pairs.count((True, False)),
        "wrong_to_correct": pairs.count((False, True)),
        "correct_in_both": pairs.count((True, True)),
        "wrong_in_both": pairs.count((False, False)),
        "changed_db": sum(
            before["DB_result"] != after["DB_result"]
            for before, after in zip(original, paraphrase, strict=True)
        ),
    }


def identical_clone_representatives(table_docs, descriptions):
    features = defaultdict(list)
    for doc in table_docs:
        features[doc["db"]].append((retriever.build_table_text(doc), doc["bm25_text"]))
    groups = defaultdict(list)
    for row in descriptions:
        database = row["name"]
        groups[(source_family(database), row["description"], tuple(sorted(features[database])))].append(database)
    return {database: min(group) for group in groups.values() for database in group}


def run(dataset, output_dir, device, paraphrases_path=None, resolve_identical_clones=False):
    if output_dir.exists():
        raise FileExistsError(output_dir)
    retriever.validate_hyperparameters()
    inputs, manifest, rows, references, distinct_sql_targets = load_experiment(dataset, paraphrases_path)
    descriptions = read_json(inputs["database_descriptions"])
    documents = read_json(inputs["table_documents"])
    documents_by_config = {
        "full_hybrid": documents,
        "full_hybrid_no_values": build_value_free_table_docs(documents),
    }
    embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, device)
    archive_agreement = {}
    for config, table_docs in documents_by_config.items():
        representatives = identical_clone_representatives(table_docs, descriptions) if resolve_identical_clones else {}
        catalog = build_catalog(embedder, table_docs, descriptions, timings={})
        original = score_queries(embedder, catalog, [row["original"] for row in rows])
        raw_matches = sum(prediction == archived["DB_result"]
                          for archived, (prediction, _) in zip(references[config], original, strict=True))
        mismatches = [
            (row["question_id"], archived["DB_result"], prediction)
            for row, archived, (prediction, _) in zip(rows, references[config], original, strict=True)
            if representatives.get(prediction, prediction) != representatives.get(archived["DB_result"], archived["DB_result"])
        ]
        if mismatches:
            raise ValueError(f"{dataset}/{config}: original predictions differ: {mismatches[:5]}")
        archive_agreement[config] = {"raw": raw_matches, "after_identical_clone_ties": len(rows)}
        print(f"{dataset}/{config}: matched {raw_matches}/{len(rows)} archived IDs directly", flush=True)
        paraphrase = score_queries(embedder, catalog, [row["paraphrase"] for row in rows])
        for row, archived, (before, _), (after, _) in zip(rows, references[config], original, paraphrase, strict=True):
            row[f"{config}_original"] = representatives.get(before, before)
            row[f"{config}_paraphrase"] = representatives.get(after, after)
            if representatives:
                row[f"{config}_archive_original"] = archived["DB_result"]
                row[f"{config}_raw_original"] = before
                row[f"{config}_raw_paraphrase"] = after

    metrics = {config: summarize(rows, config) for config in CONFIGURATIONS}
    summary = {
        "dataset": dataset,
        "inputs": manifest,
        "embedding_model": retriever.EMBEDDING_MODEL_NAME,
        "embedding_device": str(embedder.device),
        "weights": {
            "description": retriever.DESCRIPTION_WEIGHT,
            "dense_table": retriever.TABLE_WEIGHT,
            "bm25": retriever.BM25_WEIGHT,
        },
        "questions": len(rows),
        "distinct_gold_db_sql_pairs": distinct_sql_targets,
        "candidate_database_ids": [row["name"] for row in descriptions],
        "candidate_tables": len(documents),
        "matched_archived_predictions": {config: stats["raw"] for config, stats in archive_agreement.items()},
        "archive_agreement": archive_agreement,
        "identical_clone_ties": "lexicographic ID within exact same-family inputs" if resolve_identical_clones else None,
        "metrics": metrics,
        "full_minus_no_values_pp": {
            wording: 100 * (
                metrics["full_hybrid"][wording]["accuracy"]
                - metrics["full_hybrid_no_values"][wording]["accuracy"]
            )
            for wording in WORDINGS
        },
        "by_value_wording": {
            label: {
                config: summarize([row for row in rows if row["value_wording"] == label], config)
                for config in CONFIGURATIONS
            }
            for label in sorted({row["value_wording"] for row in rows})
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    save_json(output_dir / "summary.json", summary)
    save_json(output_dir / "predictions.json", rows)
    with (output_dir / "paired_predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for config, result in metrics.items():
        print(f"{dataset}/{config}: {result['original']['correct']} -> "
              f"{result['paraphrase']['correct']} exact matches out of {len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default=retriever.EMBEDDING_DEVICE_NAME)
    parser.add_argument("--paraphrases", type=Path)
    parser.add_argument("--resolve-identical-clones", action="store_true")
    args = parser.parse_args()
    run(args.dataset, args.output_dir, args.device, args.paraphrases.resolve() if args.paraphrases else None,
        args.resolve_identical_clones)
