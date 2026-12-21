"""Measure Bedrock usage for DB and table descriptions on a Spider train sample."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter

from botocore.exceptions import ClientError, ConnectionError, NoCredentialsError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from DB_retrieval.generate_DB_descriptions import PROMPT_PATH as DB_PROMPT, generate_DB_descriptions
from llm import get_bedrock_client, query_bedrock
from schema_linking.tables_extraction.generate_table_descriptions import (
    PROMPT_PATH as TABLE_PROMPT,
    generate_table_descriptions,
)

SCHEMA_PATH = ROOT / "datasets" / "SPIDERtrain" / "dev_tables.json"
FATAL_SERVICE_CODES = {
    "AccessDeniedException", "ExpiredTokenException", "ResourceNotFoundException",
    "UnrecognizedClientException", "ValidationException",
}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def column_count(schema):
    return sum(table_index >= 0 for table_index, _ in schema["column_names"])


def select_databases(schemas, per_stratum, seed):
    ranked = sorted(schemas, key=lambda schema: (column_count(schema), schema["db_id"]))
    rng = random.Random(seed)
    result = []
    for index, label in enumerate(("small", "medium", "large")):
        group = ranked[index * len(ranked) // 3:(index + 1) * len(ranked) // 3]
        result.extend((label, schema) for schema in rng.sample(group, per_stratum))
    return result


def measure_job(output_dir, schema_path, database, stage):
    attempts = []
    provider_failure = None

    def measured_query(messages, **kwargs):
        nonlocal provider_failure
        if provider_failure is not None:
            raise RuntimeError("Bedrock failed; the remaining calls in this job were skipped.")

        record = {
            "database": database,
            "stage": stage,
            "attempt": len(attempts) + 1,
        }

        def observe_response(response, region):
            metadata = response.get("ResponseMetadata", {})
            record.update({
                "region": region,
                "model": kwargs.get("model_id", "openai.gpt-oss-120b-1:0"),
                "service_tier": response.get("serviceTier", {}).get("type"),
                "usage": response.get("usage"),
                "service_latency_ms": response.get("metrics", {}).get("latencyMs"),
                "stop_reason": response.get("stopReason"),
                "sdk_retries": metadata.get("RetryAttempts"),
            })

        start = perf_counter()
        try:
            return query_bedrock(messages, response_observer=observe_response, **kwargs)
        except Exception as error:
            record["error_type"] = type(error).__name__
            if isinstance(error, ClientError):
                code = error.response["Error"]["Code"]
                record["aws_error_code"] = code
                if code in FATAL_SERVICE_CODES:
                    provider_failure = code
            elif isinstance(error, (ConnectionError, NoCredentialsError)):
                provider_failure = type(error).__name__
            raise
        finally:
            record["wall_s"] = perf_counter() - start
            attempts.append(record)
            with (output_dir / "attempts.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    started = perf_counter()
    target = output_dir / f"{database}_{stage}.json"
    error_type = None
    try:
        if stage == "database":
            generate_DB_descriptions(schema_path, target, query_function=measured_query)
            succeeded = True
        else:
            succeeded = not generate_table_descriptions(schema_path, target, query_function=measured_query)
    except Exception as error:
        succeeded = False
        error_type = type(error).__name__

    usage_records = [attempt["usage"] for attempt in attempts if attempt.get("usage") is not None]
    return {
        "database": database,
        "stage": stage,
        "success": succeeded,
        "error_type": error_type,
        "provider_failure": provider_failure,
        "wall_s": perf_counter() - started,
        "attempts": len(attempts),
        "attempts_with_reported_usage": len(usage_records),
        "input_tokens_reported": sum(usage["inputTokens"] for usage in usage_records),
        "output_tokens_reported": sum(usage["outputTokens"] for usage in usage_records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--per-stratum", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.environ["AWS_MAX_ATTEMPTS"] = "1"
    client = get_bedrock_client()
    if not hasattr(client, "converse"):
        parser.error("Bedrock Converse is unavailable in this Python environment. Use the project's botocore version.")
    schemas = json.loads(SCHEMA_PATH.read_bytes())
    sample = select_databases(schemas, args.per_stratum, args.seed)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    save_json(output_dir / "sample.json", {
        "seed": args.seed,
        "per_stratum": args.per_stratum,
        "region": client.meta.region_name,
        "size_measure": "column_count_tertiles",
        "schema_sha256": hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest(),
        "database_prompt_sha256": hashlib.sha256(DB_PROMPT.read_bytes()).hexdigest(),
        "table_prompt_sha256": hashlib.sha256(TABLE_PROMPT.read_bytes()).hexdigest(),
        "databases": [
            {"db_id": schema["db_id"], "stratum": stratum,
             "tables": len(schema["table_names"]), "columns": column_count(schema)}
            for stratum, schema in sample
        ],
    })
    jobs = []
    for _, schema in sample:
        database = schema["db_id"]
        single_schema = output_dir / f"{database}_schema.json"
        save_json(single_schema, [schema])
        for stage in ("database", "table"):
            job = measure_job(output_dir, single_schema, database, stage)
            jobs.append(job)
            save_json(output_dir / "summary.json", jobs)
            if job["provider_failure"]:
                sys.exit(f"Bedrock unavailable: {job['provider_failure']}")
    if not all(job["success"] for job in jobs):
        sys.exit(f"Some descriptions failed validation. See {output_dir / 'summary.json'}.")
    print(f"Results saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
