"""Reconstruct offline description budgets from artifacts and a small live sample."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from priority2_data import CATALOGS, ROOT, iter_array, read, write_csv

sys.path.insert(0, str(ROOT / "src"))
from llm import convert_messages_for_bedrock, extract_text_from_response, get_bedrock_client

DESCRIPTION_DIR = ROOT / "src" / "DB_retrieval" / "DB_descriptions"
PROMPT = (DESCRIPTION_DIR.parent / "DB_description_prompt.txt").read_text(encoding="utf-8")
MODEL = "openai.gpt-oss-120b-1:0"
TOKENIZER = "openai/gpt-oss-120b"
TOKENIZER_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"


def save(path, payload):
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION, local_files_only=True)


def tokens(tk, text):
    return len(tk.encode(text, add_special_tokens=False, verbose=False))


def schema_prompt(schema):
    names = schema["table_names"]
    tables = {name: [] for name in names}
    for index, name in schema["column_names"][1:]:
        tables[names[index]].append(name)
    return json.dumps({"database_name": schema["db_id"], "tables": tables}, indent=2)


def inventory(output, seed):
    tk = tokenizer()
    system_tokens = tokens(tk, PROMPT)
    output.mkdir(parents=True, exist_ok=True)
    catalogs = {}
    for dataset in CATALOGS:
        for ambiguous in (False, True):
            name = dataset + ("-ambiguous" if ambiguous else "")
            stem = dataset.removesuffix(".0")
            suffix = "_ambiguous" if ambiguous else ""
            source = DESCRIPTION_DIR / f"{stem}_DB_descriptions{suffix}.json"
            if not source.exists():
                continue
            descriptions = {row["name"]: row["description"] for row in read(source)}
            groups = defaultdict(list)
            for db in descriptions:
                groups[db.rsplit("_", 1)[0] if ambiguous else db].append(db)
            replicated = {
                group: len({descriptions[db].replace(db, "<clone>") for db in databases}) == 1
                for group, databases in groups.items()
            } if ambiguous else dict.fromkeys(groups, False)
            if ambiguous and any(set(databases) != {f"{group}_{suffix}" for suffix in (1, 2, 3)}
                                 for group, databases in groups.items()):
                raise ValueError(f"{name}: unexpected clone IDs")
            representative_ids = {f"{group}_1" if ambiguous else group for group in groups}
            historic_ids = {db for group, databases in groups.items()
                            for db in ([f"{group}_1"] if replicated[group] else databases)}
            schema_file = ROOT / "datasets" / name / "dev_tables.json"
            keeps = {}
            for schema in iter_array(schema_file):
                db = schema["db_id"]
                if db in historic_ids:
                    prompt = schema_prompt(schema)
                    keeps[db] = {
                        "input": tokens(tk, prompt) + system_tokens,
                        "visible_output": tokens(tk, json.dumps({"name": db, "description": descriptions[db]},
                                                                ensure_ascii=False)),
                    }
                    if db in representative_ids:
                        keeps[db]["prompt"] = prompt
            if set(keeps) != historic_ids:
                raise ValueError(f"{name}: descriptions and schemas do not align")
            ordered = sorted(representative_ids, key=lambda db: (keeps[db]["input"], db))
            samples = []
            rng = random.Random(seed)
            strata = [ordered[i * len(ordered) // 3:(i + 1) * len(ordered) // 3] for i in range(3)]
            for number, stratum in enumerate(strata):
                if not stratum:
                    continue
                size = min(len(stratum), 3 if dataset == "SQALE3" else 1)
                chosen = rng.sample(stratum, size)
                historical = [
                    db for representative in stratum for db in
                    (groups[representative[:-2] if ambiguous else representative])
                    if db in historic_ids
                ]
                samples.append({
                    "stratum": number, "families": len(stratum), "archive_responses": len(historical),
                    "input_tokens_local_family": sum(keeps[db]["input"] for db in stratum),
                    "visible_output_tokens_family": sum(keeps[db]["visible_output"] for db in stratum),
                    "input_tokens_local_archive": sum(keeps[db]["input"] for db in historical),
                    "visible_output_tokens_archive": sum(keeps[db]["visible_output"] for db in historical),
                    "sample": [{"database": db, "input_tokens_local": keeps[db]["input"],
                                "prompt": keeps[db]["prompt"]} for db in chosen],
                })
            catalogs[name] = {"database_ids": len(descriptions), "families": len(groups),
                              "verifiably_replicated_families": sum(replicated.values()), "strata": samples}
            save(output / "description_plan.json", catalogs)
            print(f"{name}: {len(groups)} families, {len(historic_ids)} archived source descriptions, "
                  f"{sum(len(s['sample']) for s in samples)} measurements planned", flush=True)


def measure(output, budget):
    tk = tokenizer()
    client = get_bedrock_client()
    if client.meta.region_name != "eu-central-1":
        raise ValueError("This benchmark expects the Frankfurt Bedrock endpoint")
    plan = read(output / "description_plan.json")
    journal = output / "description_calls.jsonl"
    records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    seen = {(r["catalog"], r["database"]): r for r in records}
    spent = sum(r["estimated_usd"] for r in records)
    estimates = []
    for name, catalog in plan.items():
        report = {"catalog": name, "database_ids": catalog["database_ids"], "families": catalog["families"],
                  "replicated_families_in_archive": catalog["verifiably_replicated_families"],
                  "live_sample_calls": 0, "archive_source_descriptions": 0,
                  "family_input_tokens_est": 0, "family_output_tokens_est": 0, "family_serial_call_s_est": 0,
                  "archive_input_tokens_est": 0, "archive_output_tokens_est": 0, "archive_serial_call_s_est": 0}
        for stratum in catalog["strata"]:
            observed = []
            for case in stratum["sample"]:
                db = case["database"]
                key = name, db
                if key not in seen:
                    if spent + (.20 * (case["input_tokens_local"] + 128) + .79 * 30_000) / 1_000_000 > budget:
                        raise RuntimeError(f"Budget reached at {spent:.3f} USD")
                    system, conversation = convert_messages_for_bedrock([
                        {"role": "system", "content": PROMPT}, {"role": "user", "content": case["prompt"]},
                    ])
                    started = perf_counter()
                    response = client.converse(modelId=MODEL, system=system, messages=conversation,
                                               inferenceConfig={"maxTokens": 30_000, "temperature": 0.1})
                    elapsed = perf_counter() - started
                    usage = response["usage"]
                    cost = (.20 * usage["inputTokens"] + .79 * usage["outputTokens"]) / 1_000_000
                    row = {"catalog": name, "database": db, "stratum": stratum["stratum"],
                           "input_tokens_local": case["input_tokens_local"], "input_tokens": usage["inputTokens"],
                           "output_tokens": usage["outputTokens"],
                           "visible_output_tokens": tokens(tk, extract_text_from_response(response)),
                           "serial_call_s": elapsed, "estimated_usd": cost,
                           "stop_reason": response.get("stopReason"),
                           "sdk_retries": response.get("ResponseMetadata", {}).get("RetryAttempts")}
                    spent += cost
                    with journal.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(row) + "\n")
                    seen[key] = row
                observed.append(seen[key])
            count = len(observed)
            overhead = sum(r["input_tokens"] - r["input_tokens_local"] for r in observed) / count
            hidden = sum(max(0, r["output_tokens"] - r["visible_output_tokens"]) for r in observed) / count
            seconds = sum(r["serial_call_s"] for r in observed) / count
            report["live_sample_calls"] += count
            report["archive_source_descriptions"] += stratum["archive_responses"]
            for label, pop in (("family", stratum["families"]), ("archive", stratum["archive_responses"])):
                report[f"{label}_input_tokens_est"] += round(stratum[f"input_tokens_local_{label}"] + pop * overhead)
                report[f"{label}_output_tokens_est"] += round(stratum[f"visible_output_tokens_{label}"] + pop * hidden)
                report[f"{label}_serial_call_s_est"] += pop * seconds
        for label in ("family", "archive"):
            report[f"{label}_cost_usd_est"] = (.20 * report[f"{label}_input_tokens_est"]
                                              + .79 * report[f"{label}_output_tokens_est"]) / 1_000_000
        estimates.append(report)
        write_csv(output / "description_cost_estimates.csv", estimates)
        print(f"{name}: {report['live_sample_calls']} measured calls; USD {spent:.3f} measured in total", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "measure"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--budget-usd", type=float, default=2.0)
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory(args.output_dir, args.seed)
    else:
        measure(args.output_dir, args.budget_usd)
