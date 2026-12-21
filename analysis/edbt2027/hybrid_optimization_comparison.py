"""Paired comparison of the published and exact optimized Hybrid-DB implementations."""

import argparse
import gc
import io
import json
import pickle
import random
import statistics
from pathlib import Path

import numpy as np
import torch

from priority2_data import ROOT, read, write_csv
from retrieval_performance import Catalog, build_catalog, measure, retriever, score_queries
from sqale_full_audit import CorpusBuilder, ExactBM25, fingerprint, save


DATASETS = (
    "SPIDERdev1", "SPIDERdev1-ambiguous", "BIRDdev", "BIRDdev-ambiguous",
    "SPIDERtrain", "SPIDERtrain-ambiguous", "ARCHER", "ARCHER-ambiguous",
    "BEAVER", "BEAVER-ambiguous",
)
REFERENCE = ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval"


def build_optimized(embedder, documents, descriptions):
    names = [row["name"] for row in descriptions]
    builder = CorpusBuilder(names)
    for doc in documents:
        builder.add(doc)
    sparse = ExactBM25(builder.vocab, np.asarray(builder.lengths), np.asarray(builder.db),
                       builder.posting_index(), len(names))
    description_vectors = retriever.build_description_embeddings(embedder, descriptions)
    unique = embedder.get_sentences_embeddings(list(builder.text_ids))
    table_vectors = unique[torch.as_tensor(np.asarray(builder.doc_text), dtype=torch.long, device=embedder.device)]
    catalog = Catalog(names, documents, sparse, retriever.build_table_indices_by_db(documents),
                      description_vectors, table_vectors)
    return catalog, len(builder.text_ids)


def optimized_sparse(question, catalog):
    return dict(zip(catalog.names, catalog.bm25.score(question).tolist(), strict=True))


def score_optimized(embedder, catalog, questions):
    vectors = embedder.get_sentences_embeddings([retriever.QUERY_INSTRUCTION + q for q in questions])
    descriptions = retriever.cosine_score_matrix(vectors, catalog.descriptions, "Description")
    tables = retriever.aggregate_table_embedding_scores(
        retriever.cosine_score_matrix(vectors, catalog.tables, "Table"),
        catalog.table_indices, catalog.names,
    )
    results = []
    for question, desc, dense in zip(questions, descriptions, tables, strict=True):
        channels = retriever.normalize_database_scores(
            dict(zip(catalog.names, desc.tolist(), strict=True)),
            dict(zip(catalog.names, dense.tolist(), strict=True)),
            optimized_sparse(question, catalog),
        )
        results.append((retriever.select_database(catalog.names, *channels), channels))
    return results


def dense_payload(catalog):
    return sum(v.numel() * v.element_size() for v in (catalog.descriptions, catalog.tables))


def array_file_size(array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.tell()


def index_bytes(original, optimized):
    legacy = dense_payload(original) + len(pickle.dumps(
        (original.bm25, original.names, original.table_indices), protocol=4,
    ))
    sparse = optimized.bm25
    arrays = (sparse.postings.indices, sparse.postings.indptr, sparse.postings.data, sparse.lengths, sparse.db)
    compact = (dense_payload(optimized) + sum(array_file_size(a) for a in arrays) +
               len((json.dumps(sparse.vocab, ensure_ascii=False, indent=2) + "\n").encode()) +
               len((json.dumps(optimized.names, ensure_ascii=False, indent=2) + "\n").encode()))
    return legacy, compact


def paired_timings(embedder, sample, original, optimized, repeats):
    timings = {"original": [], "optimized": [], "original_bm25": [], "optimized_bm25": []}
    for question in sample[:min(4, len(sample))]:
        score_queries(embedder, original, [question])
        score_optimized(embedder, optimized, [question])
    for repeat in range(repeats):
        for i, question in enumerate(sample):
            tasks = (
                ("original", lambda: score_queries(embedder, original, [question])),
                ("optimized", lambda: score_optimized(embedder, optimized, [question])),
                ("original_bm25", lambda: retriever.get_bm25_db_scores(question, original.documents,
                                                                      original.bm25, original.names)),
                ("optimized_bm25", lambda: optimized_sparse(question, optimized)),
            )
            # Alternate execution order to balance shared warm caches and clock drift.
            if (repeat + i) % 2:
                tasks = tasks[::-1]
            row = {}
            for name, operation in tasks:
                value, elapsed = measure(embedder.device, operation)
                timings[name].append(elapsed)
                row[name] = value
            if row["original"][0][0] != row["optimized"][0][0]:
                raise ValueError(f"Single-query prediction mismatch: {question}")
            np.testing.assert_allclose(list(row["original_bm25"].values()),
                                       list(row["optimized_bm25"].values()), rtol=1e-12, atol=1e-12)
    return timings


def evaluate(dataset, embedder, output, repeats, latency_count):
    folder = output / dataset
    folder.mkdir(parents=True, exist_ok=True)
    paths = retriever.get_dataset_paths(dataset)
    reference = REFERENCE / paths["result_file_path"].name
    manifest = {label: {"path": str(path.relative_to(ROOT)), "sha256": fingerprint(path)}
                for label, path in {**{k: paths[k] for k in ("doc_path", "descriptions_path", "questions_path")},
                                    "archive": reference}.items()}
    docs, desc, workload, archive = (read(p) for p in (paths["doc_path"], paths["descriptions_path"],
                                                       paths["questions_path"], reference))
    for i, (q, r) in enumerate(zip(workload, archive, strict=True)):
        if (retriever.sample_question_id(q, i), q["question"], q["db_id"]) != (
            r["question_id"], r["question"], r["db_id"]
        ):
            raise ValueError(f"{dataset}: archived workload mismatch at {i}")
    names = [row["name"] for row in desc]
    if len(set(names)) != len(names) or {doc["db"] for doc in docs} != set(names):
        raise ValueError(f"{dataset}: catalog inventory mismatch")

    builds = {"original": [], "optimized": []}
    # Warm up both implementations before measuring builds.
    for repeat in range(repeats):
        order = ["original", "optimized"] if repeat % 2 == 0 else ["optimized", "original"]
        for name in order:
            if name == "original":
                original, elapsed = measure(embedder.device, lambda: build_catalog(embedder, docs, desc, {}))
            else:
                (optimized, unique_texts), elapsed = measure(embedder.device, lambda: build_optimized(embedder, docs, desc))
            builds[name].append(elapsed)
        if repeat + 1 != repeats:
            del original, optimized
            gc.collect()

    questions = [q["question"] for q in workload]
    full_old, old_full_s = measure(embedder.device, lambda: score_queries(embedder, original, questions))
    full_new, new_full_s = measure(embedder.device, lambda: score_optimized(embedder, optimized, questions))
    maximum_gap = np.zeros(3)
    predictions = []
    disagreements = []
    for i, (row, old, new, ref) in enumerate(zip(workload, full_old, full_new, archive, strict=True)):
        for channel in range(3):
            a = np.asarray(list(old[1][channel].values()))
            b = np.asarray(list(new[1][channel].values()))
            maximum_gap[channel] = max(maximum_gap[channel], float(np.max(np.abs(a - b))))
        record = {"question_id": ref["question_id"], "gold": row["db_id"], "archive": ref["DB_result"],
                  "original": old[0], "optimized": new[0]}
        predictions.append(record)
        if old[0] != new[0] or new[0] != ref["DB_result"]:
            disagreements.append(record)
    if maximum_gap[2] > 1e-10:
        raise ValueError(f"{dataset}: normalized BM25 differs by {maximum_gap[2]}")
    del full_old, full_new

    positions = random.Random(2027).sample(range(len(workload)), min(latency_count, len(workload)))
    timing = paired_timings(embedder, [questions[i] for i in positions], original, optimized, repeats)
    old_bytes, new_bytes = index_bytes(original, optimized)
    n = len(predictions)
    result = {
        "dataset": dataset, "databases": len(names), "tables": len(docs), "unique_dense_texts": unique_texts,
        "questions": n, "latency_questions": len(positions), "repeats": repeats,
        "original_correct": sum(r["original"] == r["gold"] for r in predictions),
        "optimized_correct": sum(r["optimized"] == r["gold"] for r in predictions),
        "original_archive_agreement": sum(r["original"] == r["archive"] for r in predictions),
        "optimized_archive_agreement": sum(r["optimized"] == r["archive"] for r in predictions),
        "optimized_original_agreement": sum(r["optimized"] == r["original"] for r in predictions),
        "max_normalized_description_gap": maximum_gap[0],
        "max_normalized_dense_gap": maximum_gap[1], "max_normalized_bm25_gap": maximum_gap[2],
        "original_build_median_s": statistics.median(builds["original"]),
        "optimized_build_median_s": statistics.median(builds["optimized"]),
        "original_index_payload_bytes": old_bytes, "optimized_index_payload_bytes": new_bytes,
        "original_full_workload_s": old_full_s, "optimized_full_workload_s": new_full_s,
    }
    for name, samples in timing.items():
        result[f"{name}_median_ms"] = 1000 * statistics.median(samples)
        result[f"{name}_p95_ms"] = 1000 * statistics.quantiles(samples, n=100, method="inclusive")[94]
    write_csv(folder / "predictions.csv", predictions)
    if disagreements:
        write_csv(folder / "disagreements.csv", disagreements)
    save(folder / "timings.json", {"build_seconds": builds, "query_indices": positions, "latency_seconds": timing})
    save(folder / "inputs.json", manifest)
    save(folder / "summary.json", result)
    print(json.dumps(result), flush=True)
    return result


def run(output, repeats, latency_count):
    output.mkdir(parents=True, exist_ok=True)
    retriever.validate_hyperparameters()
    embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, "cuda")
    if embedder.device.type != "cuda":
        raise RuntimeError("The benchmark requires the RTX 3080 CUDA environment")
    save(output / "environment.json", {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(embedder.device),
                                      "encoder": retriever.EMBEDDING_MODEL_NAME, "seed": 2027})
    results = []
    for dataset in DATASETS:
        results.append(evaluate(dataset, embedder, output, repeats, latency_count))
        write_csv(output / "summary.csv", results)
    if any(r["optimized_archive_agreement"] != r["questions"] or r["optimized_original_agreement"] != r["questions"]
           for r in results):
        raise ValueError("Prediction disagreements require inspection; detailed outputs are retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--latency-questions", type=int, default=50)
    args = parser.parse_args()
    run(args.output_dir, args.repeats, args.latency_questions)
