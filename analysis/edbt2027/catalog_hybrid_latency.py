"""Time Hybrid-DB on the same questions and catalogs as the catalog-wide LLM."""

import argparse
import json
import statistics
from pathlib import Path

from priority2_data import ROOT, read, write_csv
from retrieval_performance import build_catalog, measure, retriever, score_queries

PAIRED_CATALOGS = ("SPIDERdev1.0", "BIRDdev", "SPIDERtrain-ambiguous")


def run(journal, output):
    observed = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    retriever.validate_hyperparameters()
    embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, "cuda")
    results, details = [], []
    for dataset in PAIRED_CATALOGS:
        traces = [r for r in observed if r["catalog"] == dataset]
        if len(traces) != 50 or len({r["row"] for r in traces}) != len(traces):
            raise ValueError(f"{dataset}: expected 50 distinct catalog-wide LLM observations")
        dataset_id = dataset.removesuffix(".0")
        paths = retriever.get_dataset_paths(dataset_id)
        workload, documents, descriptions = (read(paths[name]) for name in
                                              ("questions_path", "doc_path", "descriptions_path"))
        if {d["db"] for d in documents} != {d["name"] for d in descriptions}:
            raise ValueError(f"{dataset}: catalog inventories differ")
        rank_file = paths["result_file_path"].name
        reference = read(ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval" / rank_file)
        timings = {}
        catalog = build_catalog(embedder, documents, descriptions, timings)
        score_queries(embedder, catalog, [workload[traces[0]["row"]]["question"]])
        rows = []
        for trace in traces:
            i = trace["row"]
            query, archived = workload[i], reference[i]
            if (query["question"], query["db_id"], query.get("question_id", i)) != (
                archived["question"], trace["gold"], trace["question_id"]
            ) or archived["db_id"] != trace["gold"]:
                raise ValueError(f"{dataset}/{i}: input and predictions differ")
            answer, seconds = measure(embedder.device, lambda: score_queries(embedder, catalog, [query["question"]]))
            rows.append({"catalog": dataset, "row": i, "question_id": trace["question_id"], "gold": trace["gold"],
                         "prediction": answer[0][0], "archived_prediction": archived["DB_result"], "latency_s": seconds})
        details.extend(rows)
        seconds = [r["latency_s"] for r in rows]
        results.append({
            "catalog": dataset, "databases": len(descriptions), "tables": len(documents), "questions": len(rows),
            "median_latency_s": statistics.median(seconds),
            "p95_latency_s": statistics.quantiles(seconds, n=100, method="inclusive")[94],
            "accuracy_count": sum(r["prediction"] == r["gold"] for r in rows),
            "archived_id_agreement": sum(r["prediction"] == r["archived_prediction"] for r in rows),
            "index_build_s": sum(timings.values()),
        })
    write_csv(output / "catalog_hybrid_summary.csv", results)
    write_csv(output / "catalog_hybrid_requests.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.journal, args.output_dir)
