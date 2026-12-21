"""Measure Hybrid-DB setup and query costs on nested Spider train catalogs."""

import argparse
import csv
import hashlib
import json
import pickle
import platform
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "DB_retrieval"))
import DB_extractor as retriever

DATASET = "SPIDERtrain"
CATALOG_SIZES = (20, 50, 100, 140)
BATCH_SIZES = (1, 16, 64)
GOLD_DATABASES = 16
QUESTIONS_PER_DATABASE = 8
SEED = 42
REFERENCE = (
    ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval"
    / "SPIDERtrain_DB_extractor.json"
)


@dataclass
class Catalog:
    names: list
    documents: list
    bm25: object
    table_indices: dict
    descriptions: torch.Tensor
    tables: torch.Tensor


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def define_workload():
    paths = retriever.get_dataset_paths(DATASET)
    inputs = {
        "documents": Path(paths["doc_path"]),
        "descriptions": Path(paths["descriptions_path"]),
        "questions": Path(paths["questions_path"]),
        "reference": REFERENCE,
    }
    descriptions = read_json(inputs["descriptions"])
    questions = read_json(inputs["questions"])
    reference = read_json(inputs["reference"])
    rows_by_db = defaultdict(list)
    for index, (sample, archived) in enumerate(zip(questions, reference, strict=True)):
        key = (retriever.sample_question_id(sample, index), sample["db_id"], sample["question"])
        if key != (archived["question_id"], archived["db_id"], archived["question"]):
            raise ValueError(f"Archive and Spider train differ at question {index}.")
        rows_by_db[sample["db_id"]].append({
            "question_id": key[0],
            "db_id": key[1],
            "question": key[2],
            "archived_db_id": archived["DB_result"],
        })

    database_ids = {row["name"] for row in descriptions}
    if len(database_ids) != CATALOG_SIZES[-1] or not rows_by_db.keys() <= database_ids:
        raise ValueError("Unexpected Spider train catalog.")
    rng = random.Random(SEED)
    eligible = sorted(db for db, rows in rows_by_db.items() if len(rows) > QUESTIONS_PER_DATABASE)
    gold = rng.sample(eligible, GOLD_DATABASES)
    distractors = sorted(database_ids - set(gold))
    rng.shuffle(distractors)
    samples, warmups = [], []
    for db_id in gold:
        rows = rng.sample(rows_by_db[db_id], QUESTIONS_PER_DATABASE + 1)
        samples.extend(rows[:-1])
        warmups.append(rows[-1]["question"])
    return {
        "dataset": DATASET,
        "seed": SEED,
        "inputs": {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in inputs.items()
        },
        "gold_database_ids": gold,
        "candidate_order": gold + distractors,
        "samples": samples,
        "warmup_questions": warmups,
    }


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(device, function):
    synchronize(device)
    start = perf_counter()
    result = function()
    synchronize(device)
    return result, perf_counter() - start


@contextmanager
def sample_rss():
    process = psutil.Process()
    peak = {"rss_bytes": process.memory_info().rss}
    stop = Event()

    def poll():
        while not stop.wait(0.01):
            peak["rss_bytes"] = max(peak["rss_bytes"], process.memory_info().rss)

    thread = Thread(target=poll)
    thread.start()
    try:
        yield peak
    finally:
        stop.set()
        thread.join()
        peak["rss_bytes"] = max(peak["rss_bytes"], process.memory_info().rss)


def gpu_peak(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    return None


def time_stage(device, timings, name, function):
    result, elapsed = measure(device, function)
    timings[name] = elapsed
    return result


def build_catalog(embedder, documents, descriptions, timings):
    device = embedder.device
    bm25 = time_stage(device, timings, "bm25_build_s", lambda: retriever.build_bm25(documents))
    table_indices = time_stage(
        device, timings, "table_mapping_s", lambda: retriever.build_table_indices_by_db(documents)
    )
    description_vectors = time_stage(
        device, timings, "description_encoding_s",
        lambda: retriever.build_description_embeddings(embedder, descriptions),
    )
    table_vectors = time_stage(
        device, timings, "table_encoding_s",
        lambda: retriever.build_table_embeddings(embedder, documents),
    )
    return Catalog(
        [row["name"] for row in descriptions], documents, bm25,
        table_indices, description_vectors, table_vectors,
    )


def score_queries(embedder, catalog, questions, timings=None):
    def run(name, operation):
        if timings is None:
            return operation()
        return time_stage(embedder.device, timings, name, operation)

    query_vectors = run("query_encoding_s", lambda: embedder.get_sentences_embeddings([
        retriever.QUERY_INSTRUCTION + question for question in questions
    ]))
    description_scores = run("description_scoring_s", lambda: retriever.cosine_score_matrix(
        query_vectors, catalog.descriptions, "Description"
    ))
    table_scores = run("dense_table_scoring_s", lambda: retriever.aggregate_table_embedding_scores(
        retriever.cosine_score_matrix(query_vectors, catalog.tables, "Table"),
        catalog.table_indices, catalog.names,
    ))
    bm25_scores = run("bm25_scoring_s", lambda: [
        retriever.get_bm25_db_scores(question, catalog.documents, catalog.bm25, catalog.names)
        for question in questions
    ])

    def fuse():
        results = []
        for desc, dense, sparse in zip(description_scores, table_scores, bm25_scores, strict=True):
            channels = retriever.normalize_database_scores(
                dict(zip(catalog.names, desc.tolist(), strict=True)),
                dict(zip(catalog.names, dense.tolist(), strict=True)),
                sparse,
            )
            results.append((retriever.select_database(catalog.names, *channels), channels))
        return results

    return run("normalization_and_fusion_s", fuse)


def evaluate_catalog(workload, size, repeats, device_name, output_dir):
    retriever.validate_hyperparameters()
    ids = set(workload["candidate_order"][:size])
    paths = workload["inputs"]
    load_start = perf_counter()
    documents = [
        row for row in read_json(ROOT / paths["documents"]["path"]) if row["db"] in ids
    ]
    descriptions = [
        row for row in read_json(ROOT / paths["descriptions"]["path"]) if row["name"] in ids
    ]
    input_load_s = perf_counter() - load_start
    if len(descriptions) != size or ids != {row["db"] for row in documents}:
        raise ValueError(f"Incomplete catalog for {size} databases.")
    samples = workload["samples"]
    questions = [row["question"] for row in samples]
    warmups = workload["warmup_questions"]
    timings = {}

    with sample_rss() as prep_memory:
        start = perf_counter()
        embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, device_name)
        synchronize(embedder.device)
        model_load_s = perf_counter() - start
        catalog, index_build_s = measure(
            embedder.device, lambda: build_catalog(embedder, documents, descriptions, timings)
        )
    prep_gpu = gpu_peak(embedder.device)

    for question in warmups:
        score_queries(embedder, catalog, [question])
    for batch_size in BATCH_SIZES[1:]:
        score_queries(embedder, catalog, questions[:batch_size])
    synchronize(embedder.device)
    if embedder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(embedder.device)

    latencies_ms, throughput, first_predictions = [], {}, None
    with sample_rss() as online_memory:
        for _ in range(repeats):
            predictions = []
            for question in questions:
                scored, elapsed = measure(embedder.device, lambda: score_queries(embedder, catalog, [question]))
                predictions.append(scored[0][0])
                latencies_ms.append(elapsed * 1000)
            if first_predictions is None:
                first_predictions = predictions
            if predictions != first_predictions:
                raise ValueError(f"Repeated single-query rankings differ for size {size}.")

        for batch_size in BATCH_SIZES:
            def run_batches():
                predictions = []
                for start in range(0, len(questions), batch_size):
                    scored = score_queries(embedder, catalog, questions[start:start + batch_size])
                    predictions.extend(db for db, _ in scored)
                return predictions

            rates = []
            for _ in range(repeats):
                predictions, elapsed = measure(embedder.device, run_batches)
                if predictions != first_predictions:
                    raise ValueError(f"Batch {batch_size} and single-query rankings differ for size {size}.")
                rates.append(len(questions) / elapsed)
            throughput[str(batch_size)] = rates
    online_gpu = gpu_peak(embedder.device)

    diagnostics = {}
    scored = score_queries(embedder, catalog, questions, timings=diagnostics)
    if [db_id for db_id, _ in scored] != first_predictions:
        raise ValueError(f"Diagnostic scoring changed the rankings for size {size}.")
    if size == CATALOG_SIZES[-1]:
        expected = [row["archived_db_id"] for row in samples]
        if first_predictions != expected:
            mismatched = [row["question_id"] for row, actual, old in zip(
                samples, first_predictions, expected, strict=True
            ) if actual != old]
            raise ValueError(f"Full catalog differs from the archive for questions {mismatched}.")

    online = {
        "latency_ms_p50": statistics.median(latencies_ms),
        "latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "throughput_qps": {batch: statistics.median(rates) for batch, rates in throughput.items()},
        "peak_cpu_rss_bytes": online_memory["rss_bytes"],
        "peak_gpu_torch_bytes": online_gpu,
    }
    summary = {
        "databases": size,
        "tables": len(documents),
        "questions": len(questions),
        "repeats": repeats,
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": psutil.cpu_count(),
            "system_ram_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(embedder.device),
            "gpu": torch.cuda.get_device_name(embedder.device) if embedder.device.type == "cuda" else None,
            "embedding_model": retriever.EMBEDDING_MODEL_NAME,
        },
        "offline": {
            "load_full_input_and_filter_s": input_load_s,
            "model_load_s": model_load_s,
            "index_build_s": index_build_s,
            **timings,
            "dense_vector_bytes": sum(v.numel() * v.element_size() for v in (catalog.descriptions, catalog.tables)),
            "bm25_and_mapping_pickle_bytes": len(pickle.dumps(
                (catalog.bm25, catalog.names, catalog.table_indices), protocol=4
            )),
            "peak_cpu_rss_bytes": prep_memory["rss_bytes"],
            "peak_gpu_torch_bytes": prep_gpu,
        },
        "online": online,
        "diagnostic_batch_timing_s": diagnostics,
        "full_catalog_archive_agreement": len(questions) if size == CATALOG_SIZES[-1] else None,
    }
    save_json(output_dir / f"catalog_{size}.json", {
        "summary": summary,
        "candidate_ids": catalog.names,
        "latency_samples_ms": latencies_ms,
        "throughput_repeats_qps": throughput,
        "channel_order": ["description", "dense_table", "bm25"],
        "predictions": [
            {
                "question_id": sample["question_id"],
                "db_id": sample["db_id"],
                "predicted_db_id": db_id,
                "normalized_scores": [[channel[name] for name in catalog.names] for channel in channels],
            }
            for sample, (db_id, channels) in zip(samples, scored, strict=True)
        ],
    })


def write_summary(output_dir, summaries):
    save_json(output_dir / "summary.json", summaries)
    rows = []
    for result in summaries:
        offline, online = result["offline"], result["online"]
        rows.append({
            "databases": result["databases"],
            "tables": result["tables"],
            "questions": result["questions"],
            "index_build_s": offline["index_build_s"],
            "index_bytes": offline["dense_vector_bytes"] + offline["bm25_and_mapping_pickle_bytes"],
            "setup_peak_cpu_bytes": offline["peak_cpu_rss_bytes"],
            "setup_peak_gpu_torch_bytes": offline["peak_gpu_torch_bytes"],
            "query_peak_cpu_bytes": online["peak_cpu_rss_bytes"],
            "query_peak_gpu_torch_bytes": online["peak_gpu_torch_bytes"],
            "p50_ms": online["latency_ms_p50"],
            "p95_ms": online["latency_ms_p95"],
            **{f"qps_batch_{batch}": rate for batch, rate in online["throughput_qps"].items()},
        })
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--worker-size", type=int, choices=CATALOG_SIZES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu to run on CPU.")

    output_dir = args.output_dir.resolve()
    if args.worker_size is not None:
        workload = read_json(output_dir / "workload.json")
        evaluate_catalog(workload, args.worker_size, args.repeats, args.device, output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=False)
    save_json(output_dir / "workload.json", define_workload())
    summaries = []
    for size in CATALOG_SIZES:
        print(f"Measuring {size} databases in a fresh process.", flush=True)
        subprocess.run([
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--output-dir", str(output_dir), "--repeats", str(args.repeats),
            "--device", args.device, "--worker-size", str(size),
        ], check=True)
        summaries.append(read_json(output_dir / f"catalog_{size}.json")["summary"])
        write_summary(output_dir, summaries)
    print(f"Results saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
