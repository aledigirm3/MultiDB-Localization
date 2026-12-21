"""Census the archived SQaLE3 catalog and time a bounded family sample."""

import argparse
import pickle
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

from priority2_data import ROOT, iter_array, read, write_csv
from retrieval_performance import build_catalog, measure, retriever, save_json, score_queries

DATASET = "SQALE3-ambiguous"
ARCHIVE = ROOT / "results_EDBT2027" / "sqale" / "historical"


def run(output, seed, families_per_tertile, question_count):
    output.mkdir(parents=True, exist_ok=True)
    paths = retriever.get_dataset_paths(DATASET)
    descriptions = read(paths["descriptions_path"])
    names = {row["name"] for row in descriptions}
    families = {name.rsplit("_", 1)[0] for name in names}
    if {f"{family}_{suffix}" for family in families for suffix in (1, 2, 3)} != names:
        raise ValueError("Missing or unexpected clone IDs in the descriptions")

    tables_by_family = Counter()
    schema_file = paths["questions_path"].with_name("dev_tables.json")
    for row in iter_array(schema_file):
        if row["db_id"] not in names:
            raise ValueError(f"Unknown schema {row['db_id']}")
        tables_by_family[row["db_id"].rsplit("_", 1)[0]] += len(row["table_names"])
    if set(tables_by_family) != families:
        raise ValueError("Schema and description catalog differ")
    ranked = sorted(families, key=lambda family: (tables_by_family[family], family))
    rng = random.Random(seed)
    groups = [ranked[i * len(ranked) // 3:(i + 1) * len(ranked) // 3] for i in range(3)]
    picked = [rng.sample(group, families_per_tertile) for group in groups]
    included = {f"{family}_{suffix}" for group in picked for family in group for suffix in (1, 2, 3)}
    doc_source = paths["doc_path"]
    docs, counts = [], Counter()
    start = perf_counter()
    for row in iter_array(doc_source):
        name = row["db"]
        counts[name] += 1
        if name in included:
            docs.append(row)
    scan_s = perf_counter() - start
    table_count = counts.total()
    if set(counts) != names or table_count != tables_by_family.total():
        raise ValueError("Document and schema catalog differ")
    selected = [row for row in descriptions if row["name"] in included]
    only_sample = len(docs)
    if only_sample != sum(tables_by_family[family] for group in picked for family in group):
        raise ValueError("Sample table counts do not match")
    print(f"Full census: {len(names)} databases, {table_count} tables in {scan_s:.1f} s. Sample: {only_sample} tables.", flush=True)

    rows = read(paths["questions_path"])
    sample = rng.sample(range(len(rows)), question_count)
    start = perf_counter()
    embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, "cuda")
    load_s = perf_counter() - start
    timings = {}
    catalog = build_catalog(embedder, docs, selected, timings)
    score_queries(embedder, catalog, [rows[sample[0]]["question"]])
    observations = []
    for index in sample:
        row = rows[index]
        result, elapsed = measure(embedder.device, lambda: score_queries(embedder, catalog, [row["question"]]))
        observations.append({"row": index, "question_id": row.get("question_id", index),
                             "gold_db": row["db_id"], "gold_in_sample": int(row["db_id"] in included),
                             "predicted_db": result[0][0], "seconds": elapsed})
    values = sorted(r["seconds"] for r in observations)
    timings["total_s"] = sum(timings.values())
    dense_width = catalog.tables.shape[1]
    if catalog.descriptions.shape[1] != dense_width or catalog.descriptions.dtype != catalog.tables.dtype:
        raise ValueError("Dense feature shape differs across the two channels")
    dense_bytes_per_vector = dense_width * catalog.tables.element_size()
    sample_sparse_bytes = len(pickle.dumps((catalog.bm25, catalog.table_indices), protocol=pickle.HIGHEST_PROTOCOL))
    historic = (ARCHIVE / "SQALE3_hybrid.stdout.log").read_text(encoding="utf-8-sig")
    historic_s = float(re.search(r"Time:\s*([\d.]+)s", historic).group(1))
    historic_rows = read(ARCHIVE / "SQALE3_DB_extractor_ambiguous.json")
    for reference, source in zip(historic_rows, rows, strict=True):
        if (reference["question"], reference["db_id"]) != (source["question"], source["db_id"]):
            raise ValueError("Historical run refers to another workload")
    save_json(output / "sqale_efficiency.json", {
        "catalog": DATASET, "seed": seed, "full_databases": len(names), "full_families": len(families),
        "full_tables": table_count, "full_questions": len(rows),
        "full_document_file_bytes": doc_source.stat().st_size, "full_document_stream_scan_s": scan_s,
        "model": retriever.EMBEDDING_MODEL_NAME, "model_load_s": load_s,
        "dense_vector_dimensions": dense_width, "dense_vector_dtype": str(catalog.tables.dtype),
        "full_dense_payload_bytes": (table_count + len(names)) * dense_bytes_per_vector,
        "historical_full_run_s": historic_s, "historical_full_run_s_per_question_amortized": historic_s / len(rows),
        "sample_database_ids": sorted(included), "sample_families_by_table_count_tertile": picked,
        "sample_tables": only_sample, "sample_questions": question_count,
        "sample_index_build": timings, "sample_sparse_bytes": sample_sparse_bytes,
        "sample_dense_payload_bytes": (only_sample + len(included)) * dense_bytes_per_vector,
        "sample_latency_median_s": statistics.median(values),
        "sample_latency_p95_s": statistics.quantiles(values, n=100, method="inclusive")[94],
    })
    write_csv(output / "sqale_sample_latencies.csv", observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--families-per-tertile", default=3, type=int)
    parser.add_argument("--questions", default=24, type=int)
    parser.add_argument("--seed", default=2027, type=int)
    args = parser.parse_args()
    if args.families_per_tertile < 1 or args.questions < 2:
        parser.error("Use at least one family per stratum and two timing queries")
    run(args.output_dir, args.seed, args.families_per_tertile, args.questions)
