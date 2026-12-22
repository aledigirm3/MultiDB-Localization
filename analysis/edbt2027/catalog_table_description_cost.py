"""Estimate table-description preparation for all evaluation catalogs.

Use the existing table-description prompt and parser. Generate each family's
tables once, partitioning large schemas into bounded requests.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from collections import defaultdict
from time import perf_counter

from catalog_description_cost import MODEL, tokenizer, tokens
from priority2_data import ROOT, iter_array, read, write_csv

sys.path.insert(0, str(ROOT / "src"))
from llm import convert_messages_for_bedrock, extract_text_from_response, get_bedrock_client
from schema_linking.tables_extraction.generate_table_descriptions import (
    MAX_OUTPUT_TOKENS, PROMPT_PATH, _parse_llm_response,
)

PROMPT = PROMPT_PATH.read_text(encoding="utf-8")
MAX_TABLES = 32
MAX_INPUT = 5_000
SEED = 2027
INPUT_RATE = .20 / 1_000_000
OUTPUT_RATE = .79 / 1_000_000
BASE_PLAN = ROOT / "results_EDBT2027" / "efficiency" / "priority2" / "description_plan.json"


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def schema_tables(schema):
    names = schema["table_names"]
    tables = {name: [] for name in names}
    for index, name in schema["column_names"][1:]:
        tables[names[index]].append(name)
    return tables


def chunks(tk, database, tables, system_tokens):
    items = list(tables.items())

    def bounded(group):
        payload = {"database_name": database, "tables": dict(group)}
        user = json.dumps(payload, indent=2, ensure_ascii=False)
        input_count = tokens(tk, user) + system_tokens
        if input_count > MAX_INPUT and len(group) > 1:
            middle = len(group) // 2
            yield from bounded(group[:middle])
            yield from bounded(group[middle:])
        else:
            yield {"payload": payload, "input_tokens_local": input_count, "tables": len(group)}

    for start in range(0, len(items), MAX_TABLES):
        yield from bounded(items[start:start + MAX_TABLES])


def inventory(output):
    plan_path = output / "table_description_plan.json"
    if plan_path.exists():
        return read(plan_path)
    tk = tokenizer()
    system_tokens = tokens(tk, PROMPT)
    base = read(BASE_PLAN)
    result = {"seed": SEED, "model": MODEL, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
              "max_tables_per_request": MAX_TABLES, "target_input_tokens_per_request": MAX_INPUT, "catalogs": {}}
    for catalog, original in base.items():
        ambiguous = catalog.endswith("-ambiguous")
        source = ROOT / "datasets" / catalog / "dev_tables.json"
        units, families, catalog_tables = [], 0, 0
        for schema in iter_array(source):
            db = schema["db_id"]
            if ambiguous and not db.endswith("_1"):
                continue
            families += 1
            tables = schema_tables(schema)
            catalog_tables += len(tables)
            if not tables or any(not columns for columns in tables.values()):
                raise ValueError(f"{catalog}/{db}: empty schema or table")
            for idx, part in enumerate(chunks(tk, db, tables, system_tokens)):
                units.append({"database": db, "part": idx, **part})
        if families != original["families"]:
            raise ValueError(f"{catalog}: unexpected number of families")
        rng = random.Random(SEED)
        units.sort(key=lambda item: (item["input_tokens_local"], item["database"], item["part"]))
        strata = []
        for number in range(3):
            group = units[number * len(units) // 3:(number + 1) * len(units) // 3]
            if not group:
                continue
            count = min(len(group), 4 if catalog == "SQALE3-ambiguous" else 2)
            strata.append({
                "stratum": number, "population_requests": len(group),
                "population_tables": sum(item["tables"] for item in group),
                "population_local_input_tokens": sum(item["input_tokens_local"] for item in group),
                "sample": rng.sample(group, count),
            })
        result["catalogs"][catalog] = {
            "families": families, "unique_tables": catalog_tables, "planned_requests": len(units),
            "local_input_tokens": sum(item["input_tokens_local"] for item in units), "strata": strata,
        }
        print(f"{catalog}: {families} families, {catalog_tables} tables, {len(units)} requests, "
              f"{sum(len(s['sample']) for s in strata)} sampled", flush=True)
    save(plan_path, result)
    return result


def measure(output, budget):
    plan = inventory(output)
    client = get_bedrock_client()
    if client.meta.region_name != "eu-central-1":
        raise ValueError("Expected Bedrock Frankfurt")
    journal = output / "table_description_calls.jsonl"
    records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    spent = sum(row["estimated_usd"] for row in records)
    estimates = []
    for catalog, population in plan["catalogs"].items():
        estimate = {
            "catalog": catalog, "families": population["families"], "unique_tables": population["unique_tables"],
            "planned_requests": population["planned_requests"], "sampled_requests": 0, "observed_calls": 0,
            "observed_input_tokens": 0, "observed_output_tokens": 0, "observed_serial_s": 0.0,
            "observed_cost_usd": 0.0, "input_tokens_est": 0, "output_tokens_est": 0, "serial_s_est": 0.0,
        }
        for stratum in population["strata"]:
            stratum_records = []
            for case in stratum["sample"]:
                identity = (catalog, case["database"], case["part"])
                previous = [r for r in records if (r["catalog"], r["database"], r["part"]) == identity]
                user = json.dumps(case["payload"], indent=2, ensure_ascii=False)
                signature = hashlib.sha256((PROMPT + "\0" + user).encode()).hexdigest()
                if any(r["prompt_sha256"] != signature for r in previous):
                    raise ValueError(f"Existing measurements for {identity} use a different prompt")
                if not any(r["valid"] for r in previous):
                    for attempt in range(len(previous) + 1, 4):
                        if spent + INPUT_RATE * (case["input_tokens_local"] + 1000) + OUTPUT_RATE * MAX_OUTPUT_TOKENS > budget:
                            raise RuntimeError(f"Estimated budget reached at {spent:.3f} USD")
                        attempt_user = user
                        if previous:
                            attempt_user += ("\n\nThe previous response was invalid: " + previous[-1]["error"]
                                             + "\nReturn the complete corrected JSON object.")
                        system, messages = convert_messages_for_bedrock([
                            {"role": "system", "content": PROMPT}, {"role": "user", "content": attempt_user},
                        ])
                        started = perf_counter()
                        response = client.converse(modelId=MODEL, system=system, messages=messages,
                                                   inferenceConfig={"maxTokens": MAX_OUTPUT_TOKENS, "temperature": .1})
                        elapsed = perf_counter() - started
                        usage = response["usage"]
                        cost = INPUT_RATE * usage["inputTokens"] + OUTPUT_RATE * usage["outputTokens"]
                        text = extract_text_from_response(response)
                        error = ""
                        try:
                            _parse_llm_response(text, case["payload"])
                            if response["stopReason"] != "end_turn":
                                raise ValueError(f"Unexpected stop reason {response['stopReason']}")
                        except (ValueError, KeyError, TypeError) as failure:
                            error = str(failure)
                        row = {
                            "catalog": catalog, "database": case["database"], "part": case["part"],
                            "stratum": stratum["stratum"], "tables": case["tables"], "attempt": attempt,
                            "prompt_sha256": signature, "input_tokens_local": case["input_tokens_local"],
                            "input_tokens": usage["inputTokens"], "output_tokens": usage["outputTokens"],
                            "serial_s": elapsed, "estimated_usd": cost, "valid": not error, "error": error,
                            "stop_reason": response["stopReason"], "response": text,
                        }
                        spent += cost
                        with journal.open("a", encoding="utf-8") as file:
                            file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        previous.append(row)
                        records.append(row)
                        print(f"{catalog}/{case['database']} part {case['part']}: "
                              f"{elapsed:.2f} s, {usage['outputTokens']} output, valid={not error}; "
                              f"total USD {spent:.3f}", flush=True)
                        if not error:
                            break
                if not any(r["valid"] for r in previous):
                    raise RuntimeError(f"Invalid descriptions after three attempts: {identity}")
                stratum_records.append(previous)

            count = len(stratum_records)
            attempts = [row for unit in stratum_records for row in unit]
            local = sum(unit[0]["input_tokens_local"] for unit in stratum_records)
            actual_input = sum(row["input_tokens"] for row in attempts)
            actual_output = sum(row["output_tokens"] for row in attempts)
            actual_seconds = sum(row["serial_s"] for row in attempts)
            population_count = stratum["population_requests"]
            # Use exact local input census and observed service/retry overhead.
            estimate["input_tokens_est"] += round(stratum["population_local_input_tokens"]
                                                   + (actual_input - local) / count * population_count)
            # Stratified mean of complete requests, including any measured retry.
            estimate["output_tokens_est"] += round(actual_output / count * population_count)
            estimate["serial_s_est"] += actual_seconds / count * population_count
            estimate["sampled_requests"] += count
            estimate["observed_calls"] += len(attempts)
            estimate["observed_input_tokens"] += actual_input
            estimate["observed_output_tokens"] += actual_output
            estimate["observed_serial_s"] += actual_seconds
            estimate["observed_cost_usd"] += sum(row["estimated_usd"] for row in attempts)
        estimate["cost_usd_est"] = (INPUT_RATE * estimate["input_tokens_est"]
                                     + OUTPUT_RATE * estimate["output_tokens_est"])
        estimates.append(estimate)
        write_csv(output / "table_description_cost_estimates.csv", estimates)


def verify(output):
    """Recompute all projected totals and stratified sampling standard errors."""
    plan = read(output / "table_description_plan.json")
    grouped = defaultdict(list)
    with (output / "table_description_calls.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            grouped[row["catalog"], row["database"], row["part"]].append(row)
    with (output / "table_description_cost_estimates.csv").open(encoding="utf-8-sig", newline="") as file:
        estimates = {row["catalog"]: row for row in csv.DictReader(file)}
    if set(estimates) != set(plan["catalogs"]):
        raise ValueError("Incomplete catalog estimates")
    standard_errors = []
    for catalog, data in plan["catalogs"].items():
        target = estimates[catalog]
        total_input, total_output, total_seconds = 0, 0, 0.0
        cost_variance = time_variance = output_variance = 0.0
        for stratum in data["strata"]:
            units = [grouped.pop((catalog, s["database"], s["part"])) for s in stratum["sample"]]
            if any(not unit[-1]["valid"] or sum(r["valid"] for r in unit) != 1 for unit in units):
                raise ValueError(f"{catalog}: incomplete or duplicated successful request")
            inputs = [sum(r["input_tokens"] for r in unit) for unit in units]
            outputs = [sum(r["output_tokens"] for r in unit) for unit in units]
            elapsed = [sum(r["serial_s"] for r in unit) for unit in units]
            overhead = [observed - unit[0]["input_tokens_local"] for observed, unit in zip(inputs, units, strict=True)]
            cost_adjustments = [INPUT_RATE * extra + OUTPUT_RATE * generated
                                for extra, generated in zip(overhead, outputs, strict=True)]
            n, N = len(units), stratum["population_requests"]
            total_input += round(stratum["population_local_input_tokens"] + N * statistics.mean(overhead))
            total_output += round(N * statistics.mean(outputs))
            total_seconds += N * statistics.mean(elapsed)
            if n < N:
                factor = N * N * (1 - n / N) / n
                cost_variance += factor * statistics.variance(cost_adjustments)
                time_variance += factor * statistics.variance(elapsed)
                output_variance += factor * statistics.variance(outputs)
        if (total_input != int(target["input_tokens_est"]) or total_output != int(target["output_tokens_est"])
                or not math.isclose(total_seconds, float(target["serial_s_est"]), rel_tol=1e-12)
                or not math.isclose(INPUT_RATE * total_input + OUTPUT_RATE * total_output,
                                    float(target["cost_usd_est"]), rel_tol=1e-12)):
            raise ValueError(f"{catalog}: estimates do not match the saved calls")
        standard_errors.append({"catalog": catalog, "cost_usd_se": math.sqrt(cost_variance),
                                "serial_s_se": math.sqrt(time_variance), "output_token_se": math.sqrt(output_variance)})
    if grouped:
        raise ValueError("Unexpected call records outside the sampling plan")
    write_csv(output / "sampling_standard_errors.csv", standard_errors)
    print(f"Verified the estimates for all {len(estimates)} catalogs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "measure", "verify"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--budget-usd", type=float, default=2.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "inventory":
        inventory(args.output_dir)
    elif args.stage == "measure":
        measure(args.output_dir, args.budget_usd)
        verify(args.output_dir)
    else:
        verify(args.output_dir)
