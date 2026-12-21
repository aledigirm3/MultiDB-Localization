"""Estimate archived R/SR linking usage and aggregate measured DIN and SQL usage."""

import csv
import argparse
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from run import DATASETS, ROOT, load_benchmark, select_tables, select_attributes, parse_table_selection
from schemas import DIN_EXAMPLES, DIN_INSTRUCTION

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catalog_description_cost import tokenizer, tokens

CALLS = ROOT / "results_EDBT2027" / "downstream" / "point4" / "calls.jsonl"
OUTPUT = ROOT / "results" / "edbt2027" / "downstream" / "linking_tokens"
STAGES = ("reselect_tables", "reselect_r", "reselect_sr")


def load_calls(path):
    if path.suffix == ".sqlite":
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            return {(qid, stage): json.loads(response) for qid, stage, response in
                    db.execute("SELECT question, stage, response FROM calls")}
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    calls = {(row["question"], row["stage"]): row["response"] for row in rows}
    if len(calls) != len(rows):
        raise ValueError("Duplicate calls in the archived ledger")
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=Path, default=CALLS, help="Archived JSONL or original SQLite checkpoint")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tk = tokenizer()
    calls = load_calls(args.calls)

    def encode(messages):
        return sum(tokens(tk, message["content"]) for message in messages)

    def selection_tokens(items):
        return tokens(tk, ",".join(sorted(set(item.strip() for item in items))))

    def table_messages(question, context):
        return select_tables(question, context, query_function=lambda messages: messages)

    def attribute_messages(question, schema_text, arm):
        return select_attributes(question, schema_text, arm, query_function=lambda messages: messages)

    static_tokens = {
        "table_selector_system": tokens(tk, table_messages("", "")[0]["content"]),
        "r_selector_system": tokens(tk, attribute_messages("", "", "r")[0]["content"]),
        "sr_selector_system": tokens(tk, attribute_messages("", "", "sr")[0]["content"]),
        "din_instruction_and_examples": tokens(tk, DIN_INSTRUCTION + DIN_EXAMPLES),
    }

    measured, archived = defaultdict(Counter), defaultdict(Counter)
    overheads = defaultdict(list)
    output_residuals = defaultdict(list)
    archived_output = defaultdict(Counter)
    details = []
    for dataset in DATASETS:
        questions, schemas, descriptions, contexts = load_benchmark(dataset, {})
        for q in questions:
            schema = schemas[q.db_id]
            local = {"reselect_tables": encode(table_messages(q.text, contexts[q.db_id]))}
            if q.needs_rerun:
                # Reconstruct the exact schema passed to the measured re-linking calls.
                response = calls[q.id, "reselect_tables"]["text"]
                selected = set(parse_table_selection(response, q.text, descriptions[q.db_id]))
                visible = {"reselect_tables": selection_tokens(selected)}
                tables = [t for t in descriptions[q.db_id] if t in selected]
                for arm in ("r", "sr"):
                    if tables:
                        stage = f"reselect_{arm}"
                        local[stage] = encode(attribute_messages(q.text, schema.attributes_input(tables), arm))
                        visible[stage] = selection_tokens(calls[q.id, stage]["text"].split(","))
            else:
                visible = {"reselect_tables": selection_tokens(q.archives["r"]["TAB_result"])}
                for arm in ("r", "sr"):
                    tables = q.archives[arm]["TAB_result"]
                    if "NONE" not in tables:
                        stage = f"reselect_{arm}"
                        local[stage] = encode(attribute_messages(q.text, schema.attributes_input(tables), arm))
                        visible[stage] = selection_tokens(q.archives[arm]["ATT_result"])
            for stage, count in local.items():
                record = {"dataset": dataset, "question": q.id, "stage": stage, "local_input_tokens": count,
                          "measured": int(q.needs_rerun), "measured_input_tokens": None,
                          "reconstructed_selection_tokens": visible[stage], "measured_output_tokens": None}
                if q.needs_rerun:
                    usage = calls[q.id, stage]["usage"]
                    overheads[stage].append(usage["inputTokens"] - count)
                    output_residuals[dataset, stage].append(usage["outputTokens"] - visible[stage])
                    measured[stage].update({"calls": 1, "input_tokens": usage["inputTokens"],
                                            "output_tokens": usage["outputTokens"]})
                    record["measured_input_tokens"] = usage["inputTokens"]
                    record["measured_output_tokens"] = usage["outputTokens"]
                else:
                    archived[stage].update({"calls": 1, "local_input_tokens": count})
                    archived_output[dataset, stage].update({"calls": 1, "selection_tokens": visible[stage]})
                details.append(record)

    # All measured calls must be represented exactly once.
    for stage in STAGES:
        all_stage_calls = [value for (_, label), value in calls.items() if label == stage]
        if (len(all_stage_calls) != measured[stage]["calls"] or
                sum(r["usage"]["inputTokens"] for r in all_stage_calls) != measured[stage]["input_tokens"] or
                sum(r["usage"]["outputTokens"] for r in all_stage_calls) != measured[stage]["output_tokens"]):
            raise ValueError(f"{stage}: reconstructed measured calls do not match the checkpoint")

    report = []
    calibration = []
    for stage in STAGES:
        observed = overheads[stage]
        overhead = statistics.median(observed)
        total = measured[stage]["input_tokens"] + archived[stage]["local_input_tokens"] + round(
            overhead * archived[stage]["calls"])
        total_output = measured[stage]["output_tokens"]
        archived_selection_tokens = 0
        for dataset in DATASETS:
            saved = archived_output[dataset, stage]
            residuals = output_residuals[dataset, stage]
            mean_residual = statistics.mean(residuals)
            estimated_output = saved["selection_tokens"] + round(saved["calls"] * mean_residual)
            total_output += estimated_output
            archived_selection_tokens += saved["selection_tokens"]
            calibration.append({"dataset": dataset, "stage": stage, "measured_calls": len(residuals),
                                "mean_output_residual": mean_residual,
                                "archived_calls": saved["calls"],
                                "archived_selection_tokens": saved["selection_tokens"],
                                "estimated_archived_output_tokens": estimated_output})
        report.append({
            "stage": stage, "measured_calls": measured[stage]["calls"], "measured_input_tokens": measured[stage]["input_tokens"],
            "archived_calls": archived[stage]["calls"], "archived_local_input_tokens": archived[stage]["local_input_tokens"],
            "service_overhead_median": overhead, "service_overhead_min": min(observed),
            "service_overhead_max": max(observed), "all_calls": measured[stage]["calls"] + archived[stage]["calls"],
            "estimated_total_input_tokens": total,
            "measured_output_tokens": measured[stage]["output_tokens"],
            "archived_selection_tokens": archived_selection_tokens,
            "estimated_total_output_tokens": total_output,
        })

    for label in ("link_din", "sql_full", "sql_r", "sql_sr", "sql_din"):
        observed = [value for (_, stage), value in calls.items() if stage == label]
        report.append({"stage": label, "measured_calls": len(observed),
                       "measured_input_tokens": sum(r["usage"]["inputTokens"] for r in observed),
                       "archived_calls": 0, "archived_local_input_tokens": 0,
                       "service_overhead_median": None, "service_overhead_min": None, "service_overhead_max": None,
                       "all_calls": len(observed),
                       "estimated_total_input_tokens": sum(r["usage"]["inputTokens"] for r in observed),
                       "measured_output_tokens": sum(r["usage"]["outputTokens"] for r in observed),
                       "archived_selection_tokens": 0,
                       "estimated_total_output_tokens": sum(r["usage"]["outputTokens"] for r in observed)})

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for path, rows in ((output / "stages.csv", report), (output / "per_question.csv", details),
                       (output / "output_calibration.csv", calibration)):
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "static_prompt_tokens.json").write_text(json.dumps(static_tokens, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(static_tokens, indent=2))
    for row in report:
        print(row)


if __name__ == "__main__":
    main()
