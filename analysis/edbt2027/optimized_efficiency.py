"""Repeat the nested-catalog and catalog-wide LLM comparisons with exact optimized Hybrid-DB."""

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

from hybrid_optimization_comparison import array_file_size, build_optimized, dense_payload, score_optimized
from priority2_data import ROOT, read, write_csv
from retrieval_performance import BATCH_SIZES, CATALOG_SIZES, gpu_peak, measure, retriever, sample_rss
from sqale_full_audit import fingerprint, save


ARCHIVE = ROOT / "results_EDBT2027" / "efficiency"
CURVE = ARCHIVE / "initial" / "spidertrain_retrieval_2026-11-27"
PAIRED = ARCHIVE / "priority2"
CATALOGS = ("SPIDERdev1.0", "BIRDdev", "SPIDERtrain-ambiguous")
MODEL_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"


def index_bytes(catalog):
    sparse = catalog.bm25
    arrays = (sparse.postings.indices, sparse.postings.indptr, sparse.postings.data, sparse.lengths, sparse.db)
    return (dense_payload(catalog) + sum(array_file_size(a) for a in arrays)
            + len((json.dumps(sparse.vocab, ensure_ascii=False, indent=2) + "\n").encode())
            + len((json.dumps(catalog.names, ensure_ascii=False, indent=2) + "\n").encode()))


def prepare_embedder():
    retriever.validate_hyperparameters()
    if not torch.cuda.is_available():
        raise RuntimeError("The archived timing protocol requires CUDA")
    embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, "cuda")
    revision = embedder.model[0].auto_model.config._commit_hash
    if revision != MODEL_REVISION:
        raise ValueError(f"Unexpected model revision: {revision}")
    return embedder


def environment(embedder):
    return {"platform": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(embedder.device),
            "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
            "model": retriever.EMBEDDING_MODEL_NAME, "model_revision": MODEL_REVISION}


def timed_questions(embedder, catalog, questions, expected, repeats):
    observations = []
    for repeat in range(repeats):
        for i, question in enumerate(questions):
            scored, seconds = measure(embedder.device, lambda: score_optimized(embedder, catalog, [question]))
            prediction = scored[0][0]
            if prediction != expected[i]:
                raise ValueError(f"Prediction {i} differs: {prediction} vs {expected[i]}")
            observations.append({"repeat": repeat + 1, "position": i, "prediction": prediction, "latency_s": seconds})
    return observations


def latency_summary(observations):
    seconds = [row["latency_s"] for row in observations]
    return {"p50_ms": 1000 * statistics.median(seconds), "p95_ms": 1000 * float(np.percentile(seconds, 95))}


def run_curve_worker(size, repeats, output):
    workload = read(CURVE / "workload.json")
    for source in workload["inputs"].values():
        if fingerprint(ROOT / source["path"]) != source["sha256"]:
            raise ValueError(f"Archived workload changed: {source['path']}")
    names = set(workload["candidate_order"][:size])
    documents = [r for r in read(ROOT / workload["inputs"]["documents"]["path"]) if r["db"] in names]
    descriptions = [r for r in read(ROOT / workload["inputs"]["descriptions"]["path"]) if r["name"] in names]
    samples = workload["samples"]
    questions = [r["question"] for r in samples]
    original = read(CURVE / f"catalog_{size}.json")
    if (len(descriptions) != size or {r["db"] for r in documents} != names
            or names != set(original["candidate_ids"])):
        raise ValueError(f"Catalog changed: {size}")
    expected = []
    for sample, prediction in zip(samples, original["predictions"], strict=True):
        if (sample["question_id"], sample["db_id"]) != (prediction["question_id"], prediction["db_id"]):
            raise ValueError("Scalability workload alignment changed")
        expected.append(prediction["predicted_db_id"])
    with sample_rss() as setup_memory:
        embedder = prepare_embedder()
        (catalog, unique_texts), build_s = measure(embedder.device, lambda: build_optimized(embedder, documents, descriptions))
    setup_gpu = gpu_peak(embedder.device)
    for question in workload["warmup_questions"]:
        score_optimized(embedder, catalog, [question])
    for batch in BATCH_SIZES[1:]:
        score_optimized(embedder, catalog, questions[:batch])
    torch.cuda.synchronize(embedder.device)
    torch.cuda.reset_peak_memory_stats(embedder.device)
    throughput = {}
    with sample_rss() as query_memory:
        observations = timed_questions(embedder, catalog, questions, expected, repeats)
        for batch in BATCH_SIZES:
            def score_batches():
                return [db for start in range(0, len(questions), batch)
                        for db, _ in score_optimized(embedder, catalog, questions[start:start + batch])]
            rates = []
            for _ in range(repeats):
                predictions, seconds = measure(embedder.device, score_batches)
                if predictions != expected:
                    raise ValueError(f"Batch {batch}: predictions differ in catalog {size}")
                rates.append(len(questions) / seconds)
            throughput[str(batch)] = rates
    query_gpu = gpu_peak(embedder.device)
    summary = {"databases": size, "tables": len(documents), "questions": len(samples), "repeats": repeats,
               "unique_dense_texts": unique_texts, "index_build_s": build_s, "index_bytes_est": index_bytes(catalog),
               "setup_peak_cpu_bytes": setup_memory["rss_bytes"], "setup_peak_gpu_torch_bytes": setup_gpu,
               "query_peak_cpu_bytes": query_memory["rss_bytes"], "query_peak_gpu_torch_bytes": query_gpu,
               **latency_summary(observations), **{f"qps_batch_{batch}": statistics.median(rates) for batch, rates in throughput.items()},
               "original_prediction_agreement": len(expected)}
    save(output / f"catalog_{size}.json", {"summary": summary, "environment": environment(embedder),
         "candidate_ids": catalog.names, "inputs": workload["inputs"], "samples": samples,
         "expected_predictions": expected, "observations": observations, "throughput_repeats_qps": throughput})
    print(summary, flush=True)


def run_paired(output, repeats):
    journal = [json.loads(line) for line in (PAIRED / "catalog_llm_requests.jsonl").read_text(encoding="utf-8").splitlines()]
    with (PAIRED / "catalog_hybrid_requests.csv").open(encoding="utf-8-sig", newline="") as handle:
        old = {(r["catalog"], int(r["row"])): r for r in csv.DictReader(handle)}
    embedder = prepare_embedder()
    summaries, details = [], []
    inputs = {}
    for name in CATALOGS:
        traces = [r for r in journal if r["catalog"] == name]
        if len(traces) != 50 or len({r["row"] for r in traces}) != 50:
            raise ValueError(f"Unexpected archived LLM sample: {name}")
        paths = retriever.get_dataset_paths(name.removesuffix(".0"))
        workload, documents, descriptions = (read(paths[k]) for k in ("questions_path", "doc_path", "descriptions_path"))
        reference = ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval" / paths["result_file_path"].name
        archived = read(reference)
        inputs[name] = {str(path.relative_to(ROOT)): fingerprint(path) for path in
                        (paths["questions_path"], paths["doc_path"], paths["descriptions_path"], reference)}
        (catalog, unique_texts), build_s = measure(embedder.device, lambda: build_optimized(embedder, documents, descriptions))
        questions, expected = [], []
        for trace in traces:
            i = trace["row"]
            previous, source, ref = old[name, i], workload[i], archived[i]
            if not (source["question"] == ref["question"] and source["db_id"] == ref["db_id"] == trace["gold"] == previous["gold"]
                    and str(source.get("question_id", i)) == str(trace["question_id"]) == previous["question_id"]
                    and ref["DB_result"] == previous["prediction"] == previous["archived_prediction"]):
                raise ValueError(f"Paired workload alignment changed: {name}/{i}")
            questions.append(source["question"])
            expected.append(ref["DB_result"])
        score_optimized(embedder, catalog, [questions[0]])
        observations = timed_questions(embedder, catalog, questions, expected, repeats)
        for obs in observations:
            trace = traces[obs["position"]]
            details.append({"catalog": name, "row": trace["row"], "question_id": trace["question_id"],
                            "gold": trace["gold"], **obs, "archived_prediction": expected[obs["position"]],
                            "llm_prediction": trace["prediction"], "llm_latency_s": trace["latency_s"]})
        llm_s = [r["latency_s"] for r in traces]
        summaries.append({"catalog": name, "databases": len(descriptions), "tables": len(documents), "questions": len(traces),
                          "hybrid_repeats": repeats, "unique_dense_texts": unique_texts, "index_build_s": build_s,
                          **latency_summary(observations), "median_llm_input_tokens": statistics.median(r["input_tokens"] for r in traces),
                          "llm_p50_ms": 1000 * statistics.median(llm_s), "llm_p95_ms": 1000 * statistics.quantiles(llm_s, n=100, method="inclusive")[94],
                          "hybrid_correct": sum(p == r["gold"] for p, r in zip(expected, traces, strict=True)),
                          "llm_correct": sum(r["prediction"] == r["gold"] for r in traces), "original_prediction_agreement": len(expected)})
        print(summaries[-1], flush=True)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "requests.csv", details)
    save(output / "manifest.json", {"environment": environment(embedder), "inputs": inputs,
         "llm_journal_sha256": fingerprint(PAIRED / "catalog_llm_requests.jsonl"), "previous_hybrid_sha256": fingerprint(PAIRED / "catalog_hybrid_requests.csv")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--curve-worker", type=int, choices=CATALOG_SIZES)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    output = args.output_dir.resolve()
    if args.curve_worker:
        run_curve_worker(args.curve_worker, args.repeats, output)
        return
    output.mkdir(parents=True, exist_ok=False)
    curve = output / "curve"
    paired = output / "paired"
    curve.mkdir()
    paired.mkdir()
    for size in CATALOG_SIZES:
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--output-dir", str(curve),
                        "--repeats", str(args.repeats), "--curve-worker", str(size)], check=True)
    write_csv(curve / "summary.csv", [read(curve / f"catalog_{size}.json")["summary"] for size in CATALOG_SIZES])
    run_paired(paired, args.repeats)


if __name__ == "__main__":
    main()
