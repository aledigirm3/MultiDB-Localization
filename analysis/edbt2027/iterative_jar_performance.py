"""Time the archived Iterative-JAR K=1 adapter on the Hybrid-DB workload."""

import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from retrieval_performance import (
    BATCH_SIZES, CATALOG_SIZES, ROOT, gpu_peak, measure, read_json,
    sample_rss, save_json, synchronize,
)

ADAPTER = ROOT / "src" / "DB_retrieval" / "iterative_jar"
sys.path.insert(0, str(ADAPTER))
import iterative_jar_k1 as jar

ARCHIVE = ROOT / "results_DB_retrieval_JARiterative"
PREDICTIONS = ARCHIVE / "DB_retrieval" / "SPIDERtrain_DB_extractor.json"
METADATA = PREDICTIONS.with_suffix(".metadata.json")
DECOMPOSITIONS = ARCHIVE / "iterative_jar" / "SPIDERtrain_decomp.json"


def load_inputs(workload_path):
    workload = read_json(workload_path)
    if workload["dataset"] != "SPIDERtrain":
        raise ValueError("This benchmark matches the Spider train Hybrid-DB workload.")
    questions, tables = jar.load_benchmark(ROOT / "datasets" / "SPIDERtrain")
    concepts, decomposition = jar.load_decompositions(DECOMPOSITIONS, questions)
    metadata = read_json(METADATA)
    if (
        jar.fingerprint(tables) != metadata["tables_sha256"]
        or jar.fingerprint(decomposition) != metadata["decompositions_sha256"]
        or jar.fingerprint(jar.COTD_FEW_SHOT) != decomposition["prompt_sha256"]
    ):
        raise ValueError("The schema or decompositions differ from the Iterative-JAR archive.")

    rows_by_id = {}
    concepts_by_text = {}
    for index, (question, group, archived) in enumerate(zip(
        questions, concepts, read_json(PREDICTIONS), strict=True,
    )):
        key = (question.get("question_id", index), question["question"], question["db_id"])
        if key != (archived["question_id"], archived["question"], archived["db_id"]):
            raise ValueError(f"Unaligned archived question at position {index}.")
        rows_by_id[key[0]] = (key[1:], group, archived["DB_result"])
        concepts_by_text.setdefault(question["question"], group)

    samples = []
    for row in workload["samples"]:
        key, group, expected = rows_by_id[row["question_id"]]
        if key != (row["question"], row["db_id"]):
            raise ValueError(f"Unaligned Hybrid-DB sample {row['question_id']}.")
        samples.append({**row, "concepts": group, "jar_db_id": expected})
    warmups = [(text, concepts_by_text[text]) for text in workload["warmup_questions"]]
    return workload, tables, samples, warmups, metadata, decomposition


class Catalog:
    def __init__(self, encoder, tables, metadata):
        self.encoder = encoder
        self.tables = tables
        self.table_vectors = encoder.encode_uncached([jar.table_text(table) for table in tables])
        self.column_vectors = encoder.encode_uncached([
            column for table in tables for column in jar.column_texts(table)
        ])
        self.offsets = np.cumsum([0] + [len(table["columns"]) for table in tables]).tolist()
        self.candidate_count = metadata["candidate_count"]
        self.lambda_cov = metadata["lambda_cov"]
        self.lambda_coarse = metadata["lambda_coarse"]

    def score(self, queries):
        encoded_questions = self.encoder.encode_uncached([question for question, _ in queries])
        encoded_concepts = self.encoder.encode_uncached([
            concept for _, group in queries for concept in group
        ])
        result, offset = [], 0
        for index, (_, group) in enumerate(queries):
            end = offset + len(group)
            table, _, _ = jar.rank_one(
                encoded_questions[index], encoded_concepts[offset:end],
                self.table_vectors, self.column_vectors, self.offsets,
                self.candidate_count, self.lambda_cov, self.lambda_coarse,
            )
            result.append(self.tables[table]["db_id"])
            offset = end
        return result

    def index_bytes(self):
        mapping = (self.offsets, [(table["db_id"], table["name"]) for table in self.tables])
        return self.table_vectors.nbytes + self.column_vectors.nbytes + len(pickle.dumps(mapping, protocol=4))


def prepare(tables, metadata, device):
    started = perf_counter()
    encoder = jar.ContrieverEncoder(
        str(device), metadata["batch_size"], metadata["encoder"]["revision"],
    )
    synchronize(device)
    load_s = perf_counter() - started
    catalog, build_s = measure(device, lambda: Catalog(encoder, tables, metadata))
    return catalog, load_s, build_s


def latency_summary(times_ms):
    return {
        "p50_ms": statistics.median(times_ms),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }


def archive_agreement(samples, predictions):
    match = [row["question_id"] for row, prediction in zip(samples, predictions, strict=True)
             if row["jar_db_id"] != prediction]
    return {"matches": len(samples) - len(match), "mismatched_question_ids": match}


def local_worker(args):
    workload, all_tables, samples, warmups, metadata, _ = load_inputs(args.workload)
    size = args.catalog_size
    ids = set(workload["candidate_order"][:size])
    tables = [table for table in all_tables if table["db_id"] in ids]
    if ids != {table["db_id"] for table in tables} or not {row["db_id"] for row in samples} <= ids:
        raise ValueError("The nested catalog lacks a candidate or gold database.")
    device = torch.device(args.device)
    with sample_rss() as setup_memory:
        catalog, load_s, build_s = prepare(tables, metadata, device)
    prep_gpu = gpu_peak(device)
    queries = [(row["question"], row["concepts"]) for row in samples]

    for query in warmups:
        catalog.score([query])
    for batch_size in BATCH_SIZES[1:]:
        catalog.score(queries[:batch_size])
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    predictions = None
    times_ms, rates = [], {}
    with sample_rss() as query_memory:
        for _ in range(args.repeats):
            current = []
            for query in queries:
                scored, elapsed = measure(device, lambda: catalog.score([query]))
                current.extend(scored)
                times_ms.append(elapsed * 1000)
            if predictions is None:
                predictions = current
            if current != predictions:
                raise ValueError(f"Single-query results differ between repeats at {size} databases.")

        for batch_size in BATCH_SIZES:
            def batch_pass():
                return [
                    prediction
                    for start in range(0, len(queries), batch_size)
                    for prediction in catalog.score(queries[start:start + batch_size])
                ]

            rates[batch_size] = []
            for _ in range(args.repeats):
                current, elapsed = measure(device, batch_pass)
                if current != predictions:
                    raise ValueError(f"Batch {batch_size} changes predictions at {size} databases.")
                rates[batch_size].append(len(queries) / elapsed)

    report = {
        "databases": size,
        "tables": len(tables),
        "columns": len(catalog.column_vectors),
        "questions": len(queries),
        "repeats": args.repeats,
        "model_load_s": load_s,
        "index_build_s": build_s,
        "index_bytes": catalog.index_bytes(),
        "setup_peak_cpu_bytes": setup_memory["rss_bytes"],
        "setup_peak_gpu_torch_bytes": prep_gpu,
        "query_peak_cpu_bytes": query_memory["rss_bytes"],
        "query_peak_gpu_torch_bytes": gpu_peak(device),
        **latency_summary(times_ms),
        **{f"qps_batch_{batch}": statistics.median(values) for batch, values in rates.items()},
        "db_accuracy": sum(db == row["db_id"] for db, row in zip(predictions, samples, strict=True)) / len(samples),
    }
    agreement = archive_agreement(samples, predictions) if size == CATALOG_SIZES[-1] else None
    save_json(args.output_dir / f"catalog_{size}.json", {
        "summary": report,
        "encoder": catalog.encoder.identity,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "candidate_database_ids": workload["candidate_order"][:size],
        "full_catalog_archive_agreement": agreement,
        "latency_samples_ms": times_ms,
        "throughput_repeats_qps": rates,
        "predictions": [
            {"question_id": row["question_id"], "db_id": row["db_id"], "predicted_db_id": db}
            for row, db in zip(samples, predictions, strict=True)
        ],
    })
    if agreement and agreement["mismatched_question_ids"]:
        raise ValueError("Full catalog changed archived predictions. Inspect catalog_140.json.")


def local_benchmark(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for size in CATALOG_SIZES:
        print(f"Measuring Iterative-JAR on {size} databases.", flush=True)
        subprocess.run([
            sys.executable, "-B", str(Path(__file__).resolve()), "local",
            "--workload", str(args.workload), "--output-dir", str(args.output_dir),
            "--device", args.device, "--repeats", str(args.repeats), "--catalog-size", str(size),
        ], check=True)
        rows.append(read_json(args.output_dir / f"catalog_{size}.json")["summary"])
        save_json(args.output_dir / "summary.json", rows)
        with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def live_benchmark(args):
    from llm import get_bedrock_client, query_bedrock

    os.environ["AWS_MAX_ATTEMPTS"] = "1"
    client = get_bedrock_client()
    if not hasattr(client, "converse"):
        raise RuntimeError("The configured botocore version lacks Bedrock Converse.")
    workload, tables, all_samples, warmups, metadata, decomposition = load_inputs(args.workload)
    samples = all_samples[:args.questions]
    manifest = {
        "dataset": workload["dataset"],
        "workload_sha256": hashlib.sha256(args.workload.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(Path(jar.__file__).read_bytes()).hexdigest(),
        "experiment_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "question_ids": [row["question_id"] for row in samples],
        "databases": len(workload["candidate_order"]),
        "tables": len(tables),
        "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device) if args.device == "cuda" else None,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "model": decomposition["model"],
        "temperature": decomposition["temperature"],
        "max_tokens": decomposition["max_tokens"],
        "region": client.meta.region_name,
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Existing live run uses a different workload or configuration.")
    save_json(manifest_path, manifest)
    log_path = out / "queries.jsonl"
    records = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
    ] if log_path.is_file() else []
    if [row["question_id"] for row in records] != manifest["question_ids"][:len(records)]:
        raise ValueError("Live checkpoint is misaligned.")
    device = torch.device(args.device)
    catalog, _, _ = prepare(tables, metadata, device)

    def live_score(question, record):
        def observe(response, region):
            record.update({
                "usage": response.get("usage"),
                "bedrock_service_ms": response.get("metrics", {}).get("latencyMs"),
                "sdk_retries": response.get("ResponseMetadata", {}).get("RetryAttempts"),
                "region": region,
            })

        def ask(messages, **kwargs):
            return query_bedrock(messages, response_observer=observe, **kwargs)

        start = perf_counter()
        try:
            item = jar.decompose_question(question, ask, decomposition["model"], decomposition["max_tokens"])
        except ValueError:
            record["status"] = "invalid_decomposition"
            return None
        finally:
            record["decomposition_ms"] = (perf_counter() - start) * 1000
        record["status"] = "ok"
        record["concepts"] = item["concepts"]
        return catalog.score([(question, item["concepts"])])[0]

    for question, archived_concepts in warmups:
        catalog.score([(question, archived_concepts)])
    if len(records) < len(samples):
        # A separate warm-up query initializes the request path and GPU kernels.
        warmup, _ = measure(device, lambda: live_score(warmups[0][0], {}))
        if warmup is None:
            raise RuntimeError("The live warm-up returned an invalid decomposition.")
    print(f"Timed live queries: {len(records)}/{len(samples)}.", flush=True)
    for row in samples[len(records):]:
        record = {"question_id": row["question_id"], "db_id": row["db_id"]}
        predicted, elapsed = measure(device, lambda: live_score(row["question"], record))
        record.update({"predicted_db_id": predicted, "elapsed_ms": elapsed * 1000})
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        records.append(record)
        if len(records) % 8 == 0:
            print(f"Timed live queries: {len(records)}/{len(samples)}.", flush=True)

    elapsed_ms = [row["elapsed_ms"] for row in records]
    successful = [row for row in records if row["status"] == "ok"]
    if not successful:
        raise RuntimeError("The live benchmark did not return a valid database prediction.")
    usage = [row["usage"] for row in records if row.get("usage") is not None]
    predictions = [row["predicted_db_id"] for row in records]
    summary = {
        "questions": len(records),
        "successful_questions": len(successful),
        **latency_summary([row["elapsed_ms"] for row in successful]),
        "qps_batch_1": len(successful) * 1000 / sum(elapsed_ms),
        "decomposition": latency_summary([row["decomposition_ms"] for row in successful]),
        "local_retrieval": latency_summary([row["elapsed_ms"] - row["decomposition_ms"] for row in successful]),
        "queries_with_usage": len(usage),
        "input_tokens": sum(row["inputTokens"] for row in usage),
        "output_tokens": sum(row["outputTokens"] for row in usage),
        "db_accuracy": sum(db == row["db_id"] for db, row in zip(predictions, samples, strict=True)) / len(samples),
        "archive_agreement": archive_agreement(samples, predictions),
    }
    save_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("local", "live"))
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--questions", type=int, default=128)
    parser.add_argument("--catalog-size", type=int, choices=CATALOG_SIZES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or not 1 <= args.questions <= 128:
        parser.error("--repeats must be positive and --questions must be between 1 and 128.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    args.workload = args.workload.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.mode == "live":
        live_benchmark(args)
    elif args.catalog_size is None:
        local_benchmark(args)
    else:
        local_worker(args)


if __name__ == "__main__":
    main()
