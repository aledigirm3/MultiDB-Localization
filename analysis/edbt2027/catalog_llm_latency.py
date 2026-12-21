"""Time the published catalog-wide DB selection on a fixed sample per catalog."""

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src_DB_retrieval_baseline"))
from DB_extractor_llm import SYSTEM_PROMPT, build_database_catalog, build_user_prompt, clean_llm_db_result
from llm import DEFAULT_MAX_TOKENS, convert_messages_for_bedrock, extract_text_from_response, get_bedrock_client

CATALOGS = ("SPIDERdev1.0", "BIRDdev", "SPIDERtrain-ambiguous")
MODEL = "openai.gpt-oss-120b-1:0"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def percentile(values, p):
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1] if len(values) > 1 else values[0]


def run(output, count, seed, budget):
    output.mkdir(parents=True, exist_ok=True)
    journal = output / "requests.jsonl"
    records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    completed = {(row["catalog"], row["row"]): row for row in records}
    client = get_bedrock_client()
    if client.meta.region_name != "eu-central-1":
        raise ValueError("This benchmark expects the Frankfurt Bedrock endpoint")
    spent = sum(row["estimated_usd"] for row in records)
    summaries = []
    for dataset in CATALOGS:
        folder = ROOT / "datasets" / dataset
        workload = read(folder / "dev.json")
        catalog = build_database_catalog(read(folder / "doc.json"))
        positions = random.Random(seed).sample(range(len(workload)), count)
        if any(row["catalog"] == dataset and row["row"] not in positions for row in records):
            raise ValueError(f"{dataset}: existing journal uses a different sample")
        trials = []
        for position in positions:
            question = workload[position]
            started = perf_counter()
            prompt = build_user_prompt(question["question"], catalog)
            signature = hashlib.sha256((SYSTEM_PROMPT + "\0" + prompt).encode("utf-8")).hexdigest()
            previous = completed.get((dataset, position))
            if previous is not None:
                if previous["prompt_sha256"] != signature or previous["seed"] != seed or previous["gold"] != question["db_id"]:
                    raise ValueError(f"{dataset}/{position}: journal and request disagree")
                trials.append(previous)
                continue
            # The longest configured prompt is about 113K tokens.
            if spent + (130_000 * .20 + DEFAULT_MAX_TOKENS * .79) / 1_000_000 > budget:
                raise RuntimeError(f"Budget reached at {spent:.3f} USD")
            system, messages = convert_messages_for_bedrock([
                {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt},
            ])
            response = client.converse(modelId=MODEL, system=system, messages=messages,
                                       inferenceConfig={"maxTokens": DEFAULT_MAX_TOKENS, "temperature": 0.0})
            prediction = clean_llm_db_result(extract_text_from_response(response), list(catalog))
            elapsed = perf_counter() - started
            usage = response["usage"]
            cost = (.20 * usage["inputTokens"] + .79 * usage["outputTokens"]) / 1_000_000
            row = {
                "catalog": dataset, "row": position, "seed": seed, "question_id": question.get("question_id", position),
                "gold": question["db_id"], "prediction": prediction, "prompt_sha256": signature,
                "latency_s": elapsed, "service_ms": response.get("metrics", {}).get("latencyMs"),
                "sdk_retries": response.get("ResponseMetadata", {}).get("RetryAttempts"),
                "stop_reason": response.get("stopReason"), "input_tokens": usage["inputTokens"],
                "output_tokens": usage["outputTokens"], "estimated_usd": cost,
            }
            spent += cost
            with journal.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")
            trials.append(row)
            if len(trials) == 1 or len(trials) % 5 == 0:
                print(f"{dataset}: {len(trials)}/{count}, {elapsed:.2f} s, {usage['inputTokens']} input tokens", flush=True)
        times = [r["latency_s"] for r in trials]
        clean_times = [r["latency_s"] for r in trials if r["sdk_retries"] == 0]
        summaries.append({
            "catalog": dataset, "databases": len(catalog), "tables": sum(map(len, catalog.values())),
            "questions": len(trials), "median_input_tokens": statistics.median(r["input_tokens"] for r in trials),
            "input_tokens_total": sum(r["input_tokens"] for r in trials),
            "output_tokens_total": sum(r["output_tokens"] for r in trials),
            "median_latency_s": statistics.median(times), "p95_latency_s": percentile(times, 95),
            "sdk_no_retry_requests": len(clean_times),
            "median_latency_no_retry_s": statistics.median(clean_times) if clean_times else None,
            "invalid_database_ids": sum(r["prediction"] == "ERROR" for r in trials),
            "correct": sum(r["gold"] == r["prediction"] for r in trials),
            "estimated_usd": sum(r["estimated_usd"] for r in trials),
        })
        with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--budget-usd", type=float, default=4.0)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    run(args.output_dir, args.count, args.seed, args.budget_usd)
