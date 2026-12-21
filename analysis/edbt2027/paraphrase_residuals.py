"""Audit clone-distinguishing BM25 evidence in archived paraphrase pairs."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data_manipulation import add_char4_tokens, normalize_and_stem_text

DATASETS = {
    "SPIDERdev1.0-ambiguous": "SPIDERdev1",
    "ARCHER-ambiguous": "ARCHER",
    "BIRDdev-ambiguous": "BIRDdev",
    "SPIDERtrain-ambiguous": "SPIDERtrain",
    "BEAVER-ambiguous": "BEAVER",
}
METHODS = ("full_hybrid", "full_hybrid_no_values", "iterative_jar")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def family(database):
    name, separator, suffix = database.rpartition("_")
    return name if separator and suffix in {"1", "2", "3"} else database


normalize_value = lru_cache(maxsize=32_768)(normalize_and_stem_text)


def grams(text):
    return {token for token in add_char4_tokens(text).split() if token.startswith("char4:")}


def catalog_evidence(documents, clone_ids):
    values, terms, siblings = defaultdict(set), defaultdict(set), defaultdict(set)
    for database in clone_ids:
        siblings[family(database)].add(database)
    for doc in documents:
        database = doc["db"]
        if database not in clone_ids:
            raise ValueError(f"Unknown database in BM25 documents: {database}")
        doc_terms = set(doc["bm25_text"].split())
        terms[database].update(doc_terms)
        for column_values in doc["top_values"].values():
            for value in column_values:
                if not isinstance(value, str):
                    continue
                normalized = normalize_value(value)
                if normalized and doc_terms.issuperset(normalized.split()):
                    values[database].add(normalized)
    evidence = {}
    for database, gold_terms in terms.items():
        other_clones = siblings[family(database)] - {database}
        if len(other_clones) != 2 or not other_clones.issubset(terms):
            raise ValueError(f"Expected two indexed siblings for {database}")
        gold_only = values[database].difference(*(values[other] for other in other_clones))
        value_grams = {gram for value in gold_only for gram in grams(value)}
        gold_only_grams = (value_grams & gold_terms).difference(*(terms[other] for other in other_clones))
        evidence[database] = gold_only, gold_only_grams
    return evidence


def lexical_matches(question, evidence):
    values, distinctive_grams = evidence
    normalized = normalize_and_stem_text(question)
    phrase = f" {normalized} "
    exact = sorted(value for value in values if f" {value} " in phrase)
    char4 = sorted(grams(normalized) & distinctive_grams)
    category = "exact" if exact else "char4_only" if char4 else "no_residual"
    return {"category": category, "exact_values_normalized": exact, "char4_tokens": char4}


def score_group(rows, method, before=None):
    before = before or f"{method}_original"
    n = len(rows)
    out = {"questions": n}
    for wording, key in (("original", before), ("paraphrase", f"{method}_paraphrase")):
        correct = sum(row[key] == row["gold_db"] for row in rows)
        hits = sum(family(row[key]) == family(row["gold_db"]) for row in rows)
        out[wording] = {
            "correct": correct, "accuracy": correct / n if n else None,
            "family_correct": hits, "family_accuracy": hits / n if n else None,
            "clone_given_family": correct / hits if hits else None,
        }
    out["correct_to_wrong"] = sum(row[before] == row["gold_db"] != row[f"{method}_paraphrase"] for row in rows)
    out["wrong_to_correct"] = sum(row[before] != row["gold_db"] == row[f"{method}_paraphrase"] for row in rows)
    return out


def audit(dataset, pairs, output, replay=None):
    folder = ROOT / "datasets" / dataset
    source, documents, metadata = (folder / name for name in ("dev.json", "doc.json", "ambiguity_metadata.json"))
    archive = ROOT / "results_DB_retrieval_JARiterative" / "DB_retrieval" / f"{DATASETS[dataset]}_DB_extractor_ambiguous.json"
    clone_ids = {name for row in read(metadata)["databases"] for name in row.get("clones", {})}
    evidence = catalog_evidence(read(documents), clone_ids)
    rows = read(pairs)
    if not rows:
        raise ValueError("No paired predictions")
    replay_rows = read(replay) if replay else None
    originals = read(archive)
    if replay_rows is not None and originals != replay_rows:
        for stored, regenerated in zip(originals, replay_rows, strict=True):
            for key in ("question_id", "db_id", "question", "DB_result"):
                if stored[key] != regenerated[key]:
                    raise ValueError(f"Archive replay differs on {key} at {stored['question_id']}")
    for index, (row, question, stored) in enumerate(zip(rows, read(source), originals, strict=True)):
        expected = (question.get("question_id", index), question["db_id"], question["question"])
        if expected != (row["question_id"], row["gold_db"], row["original"]) or expected != (
            stored["question_id"], stored["db_id"], stored["question"]
        ):
            raise ValueError(f"Misaligned question at index {index}")
        if row.get("iterative_jar_archive_original", stored["DB_result"]) != stored["DB_result"]:
            raise ValueError(f"Iterative-JAR archive differs at question {row['question_id']}")
        row["iterative_jar_archive_original"] = stored["DB_result"]
        for wording in ("original", "paraphrase"):
            row[f"bm25_evidence_{wording}"] = lexical_matches(row[wording], evidence[row["gold_db"]])

    groups = {"all": rows}
    for name in ("exact", "char4_only", "no_residual"):
        groups[name] = [row for row in rows if row["bm25_evidence_paraphrase"]["category"] == name]
    groups["lost_residual"] = [
        row for row in groups["no_residual"] if row["bm25_evidence_original"]["category"] != "no_residual"
    ]
    metrics = {}
    for name, subset in groups.items():
        metrics[name] = {
            method: score_group(subset, method, "iterative_jar_archive_original" if method == "iterative_jar" else None)
            for method in METHODS
        }
    jar_differences = [
        {key: row.get(key) for key in ("question_id", "gold_db", "original", "iterative_jar_original",
                                       "iterative_jar_archive_original", "iterative_jar_original_concepts")}
        for row in rows if row["iterative_jar_original"] != row["iterative_jar_archive_original"]
    ]
    inputs = [source, documents, metadata, archive, pairs] + ([replay] if replay else [])
    details = {
        "dataset": dataset, "questions": len(rows),
        "gold_rule": "Indexed top_values normalized as in BM25, with the two sibling clones as the contrast set.",
        "char4_rule": "Value-derived 4-grams indexed in gold and absent from both complete sibling BM25 documents.",
        "group_rule": ("The paraphrase selects the group. Both wordings use the same group. "
                       "The lost_residual subset also requires a match in the original."),
        "inputs_sha256": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path):
                          hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "groups": metrics, "iterative_jar_disagreements_from_archive": jar_differences,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, artifact in (("summary", details), ("paired_predictions", rows)):
        (output / f"{name}.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "paraphrase_group", "method", "wording", "questions",
                         "correct", "accuracy", "family_correct", "family_accuracy", "clone_given_family"])
        for name, values in metrics.items():
            for method, result in values.items():
                for wording in ("original", "paraphrase"):
                    writer.writerow([dataset, name, method, wording, result["questions"], *result[wording].values()])
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--archive-replay", type=Path)
    args = parser.parse_args()
    result = audit(args.dataset, args.pairs.resolve(), args.output_dir.resolve(),
                   args.archive_replay.resolve() if args.archive_replay else None)
    print(result["dataset"], {name: values["full_hybrid"]["questions"] for name, values in result["groups"].items()})
