"""Prepare and summarize paired paraphrase runs of the Iterative-JAR adapter."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from iterative_jar_performance import ARCHIVE, jar
from paraphrase_evaluation import DATASETS, WORDINGS, describe_input, load_experiment, summarize
from retrieval_performance import ROOT, read_json


def table_key(database, name):
    return database, name.casefold().replace("_", " ")


def paired_workload(dataset, hybrid_dir, paraphrases_path=None, original_decompositions=None, original_replay=None):
    paths, _, rows, _, sql_targets = load_experiment(dataset, paraphrases_path)
    hybrid_dir = hybrid_dir / dataset
    hybrid_summary = read_json(hybrid_dir / "summary.json")
    hybrid_predictions = read_json(hybrid_dir / "predictions.json")
    for row, hybrid in zip(rows, hybrid_predictions, strict=True):
        if any(hybrid[key] != value for key, value in row.items()):
            raise ValueError(f"{dataset}: Hybrid-DB result differs at question {row['question_id']}")
    for label in ("questions", "paraphrases", "table_documents"):
        if describe_input(paths[label]) != hybrid_summary["inputs"][label]:
            raise ValueError(f"{dataset}: Hybrid-DB used different {label}")

    source = paths["questions"].parent
    questions, tables = jar.load_benchmark(source)
    schemas = read_json(source / "dev_tables.json")
    table_keys = Counter(table_key(schema["db_id"], name)
                         for schema in schemas for name in schema["table_names"])
    hybrid_tables = read_json(paths["table_documents"])
    hybrid_keys = Counter(table_key(table["db"], table["table"]) for table in hybrid_tables)
    if ({table["db_id"] for table in tables} != set(hybrid_summary["candidate_database_ids"])
            or len(tables) != hybrid_summary["candidate_tables"]
            or table_keys.total() != len(tables) or table_keys != hybrid_keys):
        raise ValueError(f"{dataset}: Hybrid-DB used a different catalog")

    archive_name = f"{DATASETS[dataset].removesuffix('-ambiguous')}_DB_extractor_ambiguous.json"
    archive = ARCHIVE / "DB_retrieval" / archive_name
    archive_metadata = archive.with_suffix(".metadata.json")
    archive_decomp = original_decompositions or ARCHIVE / "iterative_jar" / f"{dataset}_decomp.json"
    _, decomposition = jar.load_decompositions(archive_decomp, questions)
    metadata = read_json(archive_metadata)
    if (jar.fingerprint(tables) != metadata["tables_sha256"]
            or jar.fingerprint(jar.COTD_FEW_SHOT) != decomposition["prompt_sha256"]):
        raise ValueError(f"{dataset}: Iterative-JAR archive fingerprints differ")
    original_predictions = read_json(archive)
    if jar.fingerprint(decomposition) != metadata["decompositions_sha256"]:
        if original_replay is None:
            raise ValueError(f"{dataset}: provide a full verified replay for an aligned decomposition file")
        replay_meta = read_json(original_replay.with_suffix(".metadata.json"))
        if (replay_meta["decompositions_sha256"] != jar.fingerprint(decomposition)
                or any(replay_meta[key] != metadata[key] for key in
                       ("questions_sha256", "tables_sha256", "encoder", "K", "candidate_count",
                        "lambda_cov", "lambda_coarse", "batch_size"))):
            raise ValueError(f"{dataset}: replay settings differ from the archive")
        for expected, reproduced in zip(original_predictions, read_json(original_replay), strict=True):
            if any(expected[key] != reproduced[key] for key in ("question_id", "db_id", "question", "DB_result")):
                raise ValueError(f"{dataset}: replay differs at question {expected['question_id']}")
    for row, archived in zip(rows, original_predictions, strict=True):
        if (row["question_id"], row["gold_db"], row["original"]) != (
            archived["question_id"], archived["db_id"], archived["question"]
        ):
            raise ValueError(f"{dataset}: Iterative-JAR archive differs at question {row['question_id']}")

    workload = [
        {"question_id": row["question_id"], "db_id": row["gold_db"],
         "wording": wording, "question": row[wording]}
        for row in rows
        for wording in WORDINGS
    ]
    provenance = {
        "dataset": dataset,
        "questions": len(rows),
        "distinct_gold_db_sql_pairs": sql_targets,
        "candidate_database_ids": sorted({table["db_id"] for table in tables}),
        "candidate_tables": len(tables),
        "inputs": {
            "questions": describe_input(paths["questions"]),
            "paraphrases": describe_input(paths["paraphrases"]),
            "schemas": describe_input(source / "dev_tables.json"),
            "hybrid_predictions": describe_input(hybrid_dir / "predictions.json"),
            "jar_archive": describe_input(archive),
            "jar_archive_metadata": describe_input(archive_metadata),
            "jar_archive_decompositions": describe_input(archive_decomp),
        },
        "encoder_revision": metadata["encoder"]["revision"],
        "ranking": {key: metadata[key] for key in ("K", "candidate_count", "lambda_cov", "lambda_coarse", "batch_size")},
        "decomposition": {key: decomposition[key] for key in ("model", "temperature", "max_tokens", "prompt_sha256")},
        "paired_questions_sha256": jar.fingerprint([row["question"] for row in workload]),
    }
    if original_replay is not None:
        provenance["inputs"]["jar_archive_replay"] = describe_input(original_replay)
    return workload, provenance, hybrid_predictions, original_predictions


def prepare(workload, provenance, directory):
    schemas = read_json(ROOT / provenance["inputs"]["schemas"]["path"])
    directory.mkdir(parents=True, exist_ok=True)
    for path, data in (
        (directory / "manifest.json", provenance),
        (directory / "dev.json", workload),
        (directory / "dev_tables.json", schemas),
    ):
        if path.exists() and read_json(path) != data:
            raise ValueError(f"Existing workload differs at {path}")
        if not path.exists():
            jar.write_json(path, data)
    print(f"{provenance['dataset']}: staged {len(workload)} wordings", flush=True)


def report(workload, provenance, rows, archive, directory):
    if read_json(directory / "manifest.json") != provenance:
        raise ValueError("Current inputs differ from the prepared manifest")
    questions, tables = jar.load_benchmark(directory)
    if questions != workload:
        raise ValueError("Staged wordings differ from the paired workload")
    concepts, decomp = jar.load_decompositions(directory / "decompositions.json", workload)
    if any(decomp[key] != value for key, value in provenance["decomposition"].items()):
        raise ValueError("Live decompositions differ from the archived configuration")
    metadata = read_json(directory / "jar_predictions.metadata.json")
    archived_metadata = read_json(ROOT / provenance["inputs"]["jar_archive_metadata"]["path"])
    if (metadata["questions_sha256"] != provenance["paired_questions_sha256"]
            or metadata["tables_sha256"] != jar.fingerprint(tables)
            or metadata["tables_sha256"] != archived_metadata["tables_sha256"]
            or metadata["decompositions_sha256"] != jar.fingerprint(decomp)
            or metadata["encoder"]["revision"] != provenance["encoder_revision"]
            or any(metadata[key] != value for key, value in provenance["ranking"].items())):
        raise ValueError("Iterative-JAR ranking metadata differs from the planned configuration")
    predictions = read_json(directory / "jar_predictions.json")
    paired = {row["question_id"]: dict(row) for row in rows}
    for source, prediction, group in zip(workload, predictions, concepts, strict=True):
        if any(prediction[key] != value for key, value in source.items()):
            raise ValueError(f"Iterative-JAR prediction and input differ at {source}")
        row = paired[source["question_id"]]
        wording = source["wording"]
        row[f"iterative_jar_{wording}"] = prediction["DB_result"]
        row[f"iterative_jar_{wording}_concepts"] = group
    for row, archived in zip(paired.values(), archive, strict=True):
        row["iterative_jar_archive_original"] = archived["DB_result"]

    combined = list(paired.values())
    methods = ("full_hybrid", "full_hybrid_no_values", "iterative_jar")
    summary = {
        **provenance,
        "metrics": {method: summarize(combined, method) for method in methods},
        "by_value_wording": {
            label: {
                method: summarize([row for row in combined if row["value_wording"] == label], method)
                for method in methods
            }
            for label in sorted({row["value_wording"] for row in combined})
        },
        "jar_archive_correct_original": sum(row["DB_result"] == row["db_id"] for row in archive),
        "jar_fresh_original_archive_agreement": sum(
            row["iterative_jar_original"] == row["iterative_jar_archive_original"] for row in combined
        ),
    }
    jar.write_json(directory / "summary.json", summary)
    jar.write_json(directory / "paired_predictions.json", combined)
    with (directory / "paired_predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fields = [key for key in combined[0] if not key.endswith("_concepts")]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)
    for method, result in summary["metrics"].items():
        print(f"{provenance['dataset']}/{method}: {result['original']['correct']} -> "
              f"{result['paraphrase']['correct']} exact matches out of {len(combined)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "report"))
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--hybrid-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paraphrases", type=Path)
    parser.add_argument("--original-decompositions", type=Path)
    parser.add_argument("--original-replay", type=Path)
    args = parser.parse_args()
    workload, provenance, rows, archive = paired_workload(
        args.dataset, args.hybrid_dir.resolve(), args.paraphrases.resolve() if args.paraphrases else None,
        args.original_decompositions.resolve() if args.original_decompositions else None,
        args.original_replay.resolve() if args.original_replay else None,
    )
    if args.phase == "prepare":
        prepare(workload, provenance, args.output_dir)
    else:
        report(workload, provenance, rows, archive, args.output_dir)
