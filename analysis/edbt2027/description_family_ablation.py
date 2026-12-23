"""Isolate the effect of replacing clone-specific database descriptions with family descriptions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from optimized_efficiency import prepare_embedder, environment
from priority2_data import ROOT, read, write_csv
from retrieval_performance import build_catalog, retriever, score_queries
from retrieval_sensitivity import BASELINE, PUBLISHED, accuracy, changes, check_reference, predict, published_inputs
from sqale_full_audit import fingerprint, save


DATASETS = ("ARCHER-ambiguous", "SPIDERtrain-ambiguous", "BEAVER-ambiguous")
CACHE = ROOT / "results_EDBT2027" / "sensitivity" / "weight_grid"


def family(name):
    return name.rsplit("_", 1)[0]


def normalize(raw, names):
    return np.asarray([list(retriever.min_max_normalize(dict(zip(names, row.tolist(), strict=True))).values())
                       for row in raw], dtype=np.float64)


def run_dataset(dataset, embedder, output):
    folder = output / dataset
    folder.mkdir()
    inputs = published_inputs(dataset)
    cache = CACHE / dataset
    manifest = read(cache / "inputs.json")
    for label, path in inputs.items():
        if fingerprint(path) != manifest["inputs"][label]["sha256"]:
            raise ValueError(f"Archived input changed: {dataset}/{label}")
    with np.load(cache / "scores.npz", allow_pickle=False) as archive:
        scores = {key: archive[key] for key in ("names", "gold", "description", "dense_table", BASELINE)}
    names = scores["names"].tolist()
    samples = read(inputs["questions"])
    descriptions = read(inputs["descriptions"])
    original_by_id = {row["name"]: row["description"] for row in descriptions}
    if names != sorted(original_by_id) or scores["gold"].tolist() != [row["db_id"] for row in samples]:
        raise ValueError(f"Cached candidates or gold labels differ: {dataset}")

    schemas = read(inputs["questions"].with_name("dev_tables.json"))
    groups = defaultdict(list)
    for schema in schemas:
        groups[family(schema["db_id"])].append(schema)
    for base, clones in groups.items():
        if {s["db_id"] for s in clones} != {f"{base}_{suffix}" for suffix in (1, 2, 3)}:
            raise ValueError(f"Incomplete clone family: {base}")
        if any((s["table_names"], s["column_names"]) != (clones[0]["table_names"], clones[0]["column_names"]) for s in clones):
            raise ValueError(f"Different schemas in clone family: {base}")

    baseline = predict(scores, PUBLISHED)
    check_reference(inputs, samples, baseline)
    queries = embedder.get_sentences_embeddings([retriever.QUERY_INSTRUCTION + q["question"] for q in samples])
    original_order = [row["name"] for row in descriptions]
    columns = [original_order.index(name) for name in names]

    def description_scores(rows):
        vectors = retriever.build_description_embeddings(embedder, rows)
        return retriever.cosine_score_matrix(queries, vectors, "Description").numpy()[:, columns]

    original_raw = description_scores(descriptions)
    reconstructed = normalize(original_raw, names)
    np.testing.assert_allclose(reconstructed, scores["description"], rtol=0, atol=1e-5)
    if not np.array_equal(predict({**scores, "description": reconstructed}, PUBLISHED), baseline):
        raise ValueError(f"Reconstructed baseline differs: {dataset}")

    # Match the production family-reuse protocol: clone _1 is the representative
    # and its identifier is replaced in the copies for clones _2 and _3.
    reused = []
    for name in original_order:
        representative = family(name) + "_1"
        text = original_by_id[representative]
        reused.append({"name": name, "description": text.replace(representative, name)})
    save(folder / "family_descriptions.json", reused)
    reused_raw = description_scores(reused)
    # Literal shared text gives all three clones exactly the same description
    # similarity, including the absence of ID-token variation.
    shared_columns = [names.index(family(name) + "_1") for name in names]
    literal_raw = original_raw[:, shared_columns]
    variants = {"original": scores["description"], "family_reuse": normalize(reused_raw, names),
                "literal_shared": normalize(literal_raw, names)}
    predictions = {label: predict({**scores, "description": channel}, PUBLISHED) for label, channel in variants.items()}
    np.savez_compressed(folder / "description_scores.npz", names=scores["names"], **variants)
    summary = [{"dataset": dataset, "condition": label, "questions": len(samples), "families": len(groups),
                "databases": len(names), **accuracy(values, scores["gold"], ambiguous=True),
                **changes(values, baseline, scores["gold"])} for label, values in predictions.items()]
    details = [{"dataset": dataset, "question_id": retriever.sample_question_id(q, i), "gold_db": q["db_id"],
                **{label: str(values[i]) for label, values in predictions.items()}} for i, q in enumerate(samples)]
    save(folder / "manifest.json", {"environment": environment(embedder), "weights": PUBLISHED,
         "inputs": {label: {"path": path.relative_to(ROOT).as_posix(), "sha256": fingerprint(path)} for label, path in inputs.items()},
         "cached_channel_scores_sha256": fingerprint(cache / "scores.npz"), "cached_input_manifest_sha256": fingerprint(cache / "inputs.json"),
         "baseline_prediction_agreement": len(samples), "baseline_max_description_score_gap": float(np.max(np.abs(reconstructed - scores["description"]))),
         "family_reuse_rule": "Reuse clone _1 description, replace its database identifier with each target clone ID.",
         "literal_shared_rule": "Give all three clones the raw description similarity of clone _1 before min-max normalization."})
    return summary, details


def verify_full_retrieval(embedder, output):
    with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    verification = []
    for dataset in DATASETS:
        inputs = published_inputs(dataset)
        documents, descriptions, samples = (read(inputs[label]) for label in ("documents", "descriptions", "questions"))
        catalog = build_catalog(embedder, documents, descriptions, {})
        questions = [sample["question"] for sample in samples]
        expected = [r for r in records if r["dataset"] == dataset]
        if [(str(retriever.sample_question_id(q, i)), q["db_id"]) for i, q in enumerate(samples)] != [
            (r["question_id"], r["gold_db"]) for r in expected
        ]:
            raise ValueError(f"Prediction rows misaligned: {dataset}")
        reused = read(output / dataset / "family_descriptions.json")
        if [r["name"] for r in reused] != catalog.names:
            raise ValueError(f"Reused descriptions misaligned: {dataset}")
        # Rebuild the table and BM25 channels through the original retrieval path.
        full = score_queries(embedder, catalog, questions)
        query_vectors = embedder.get_sentences_embeddings([retriever.QUERY_INSTRUCTION + question for question in questions])
        raw = retriever.cosine_score_matrix(query_vectors, catalog.descriptions, "Description").numpy()
        reused_vectors = retriever.build_description_embeddings(embedder, reused)
        reused_raw = retriever.cosine_score_matrix(query_vectors, reused_vectors, "Description").numpy()
        columns = [catalog.names.index(family(name) + "_1") for name in catalog.names]
        variants = {"original": [db for db, _ in full]}
        for label, matrix in (("family_reuse", reused_raw), ("literal_shared", raw[:, columns])):
            channel = normalize(matrix, catalog.names)
            variants[label] = [retriever.select_database(catalog.names, dict(zip(catalog.names, desc, strict=True)),
                               dense, bm25) for desc, (_, (_, dense, bm25)) in zip(channel, full, strict=True)]
        for label, actual in variants.items():
            mismatches = [r["question_id"] for prediction, r in zip(actual, expected, strict=True) if prediction != r[label]]
            if mismatches:
                raise ValueError(f"Full retrieval differs for {dataset}/{label}: {mismatches}")
            verification.append({"dataset": dataset, "condition": label, "verified_predictions": len(actual)})
            print(f"Full retrieval: {dataset}/{label}, {len(actual)}/{len(actual)} verified", flush=True)
    save(output / "verification.json", verification)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Rebuild the original retriever and verify all saved predictions")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    embedder = prepare_embedder()
    if args.verify:
        verify_full_retrieval(embedder, output)
        return
    output.mkdir(parents=True, exist_ok=False)
    summary, details = [], []
    for dataset in DATASETS:
        rows, predictions = run_dataset(dataset, embedder, output)
        summary.extend(rows)
        details.extend(predictions)
        for row in rows:
            print(row, flush=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "predictions.csv", details)


if __name__ == "__main__":
    main()
