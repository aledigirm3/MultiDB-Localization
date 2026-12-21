"""Adapt the official DBCopilot router to the ten EDBT benchmark catalogs."""

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import traceback
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import ModuleType

from dbcopilot_catalogs import (
    CATALOGS, HYBRID_DIR, ROOT, audit_predictions, convert_schemas, exclusive_run, load_upstream_file, pin_json,
    read_json, retrieval_metrics, sample_schemas, sampling_profile, sha256,
    test_workloads, write_json,
)

ASSETS = ROOT / "results" / "edbt2027" / "dbcopilot" / "assets"
UPSTREAM_REVISION = "17a75d46008e1935854b4f03bece8cf6079797ab"
MODELS = {
    "questioner": ("wangtianshu/schema-questioner", "c37518028509ccb962e0ce2d9ef5e131f88270e3"),
    "t5-base": ("google-t5/t5-base", "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"),
}
GENERATION = {
    "num_beams": 10, "num_beam_groups": 10, "num_return_sequences": 10,
    "max_new_tokens": 30, "diversity_penalty": 2.0, "length_penalty": 2.0,
}
DECODER_REVISION = "terminal-schema-v1"
SEED = 123


def load_upstream(assets):
    directory = assets / "upstream"
    revision = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Unexpected DBCopilot checkout {revision}")
    sys.path.insert(0, str(assets / "python"))
    # The upstream package initializer imports the end-to-end SQL and Lightning stack.
    # Expose its package path to load only the official routing modules in this process.
    upstream_package = ModuleType("src")
    upstream_package.__path__ = [str(directory / "src")]
    sys.modules["src"] = upstream_package
    from src.utils import collators, helpers
    decoder = load_upstream_file(
        directory / "src" / "models" / "modules" / "constraint_decoder.py",
        "dbcopilot_upstream_constraint_decoder",
    )
    return directory, collators, helpers, decoder.ConstraintDecoder


def prepare(dataset, directory, upstream):
    directory.mkdir(parents=True, exist_ok=True)
    source = ROOT / "datasets" / dataset / "dev_tables.json"
    _, schemas = convert_schemas(source, directory / "raw", upstream)
    workloads, inputs = test_workloads(dataset, set(schemas))
    pin_json(directory / "schemas.json", schemas)
    manifest = {
        "dataset": dataset,
        "upstream_revision": UPSTREAM_REVISION,
        "schema_sha256": sha256(source),
        "converted_schema_sha256": sha256(directory / "schemas.json"),
        "candidate_database_ids": sorted(schemas),
        "candidate_tables": sum(len(tables) for tables in schemas.values()),
        "test_questions": {label: len(rows) for label, rows in workloads.items()},
        "test_inputs": inputs,
        "graph_source": "upstream prepare_data.py and schema2graph",
        "questioner_trained_on_source_workload": dataset.startswith("SPIDERtrain"),
    }
    pin_json(directory / "manifest.json", manifest)
    return schemas, workloads, manifest


def build_graph(schemas, helpers):
    upstream_graph = helpers.schema2graph(schemas)
    graph = type(upstream_graph)()
    graph.add_nodes_from(sorted(upstream_graph))
    graph.add_edges_from(sorted(upstream_graph.edges))
    return graph


def read_jsonl(path, *, resume=False):
    if not path.exists():
        return []
    with path.open("r+b" if resume else "rb") as file:
        rows = []
        while True:
            offset = file.tell()
            line = file.readline()
            if not line:
                return rows
            if resume and not line.endswith(b"\n"):
                print(f"Discarding one interrupted write at byte {offset} in {path.name}", flush=True)
                file.truncate(offset)
                return rows
            rows.append(json.loads(line))


def generate_bounded(items, operation):
    import torch

    try:
        return operation(items)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    middle = len(items) // 2
    print(f"GPU memory limit: splitting generation batch of {len(items)}", flush=True)
    return generate_bounded(items[:middle], operation) + generate_bounded(items[middle:], operation)


def synthesize(schemas, graph, helpers, collators, profile, directory, args):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source = args.assets_dir / "questioner"
    path = directory / "synthetic.jsonl"
    settings = {
        "sample_count": args.samples,
        "seed": 42,
        "generation_batch_size": args.synthesis_batch,
        "questioner": MODELS["questioner"][0],
        "revision": MODELS["questioner"][1],
        "weights_sha256": sha256(source / "model.safetensors"),
        "sampling_profile": profile,
        "device": args.device,
        "torch": str(torch.__version__),
    }
    pin_json(directory / "synthesis_manifest.json", settings)
    if (directory / "synthetic_summary.json").exists():
        if read_json(directory / "synthetic_summary.json")["sha256"] != sha256(path):
            raise ValueError("Completed synthetic dataset changed")
        return

    sampler = sample_schemas(graph, helpers.snode, schemas, profile, args.samples, settings["seed"])
    cache, db_counts, table_counts = {}, Counter(), Counter()
    completed = read_jsonl(path, resume=True)
    for index, row in enumerate(completed):
        if row["index"] != index or next(sampler, None) != row["schema"] or not row["question"].strip():
            raise ValueError(f"Synthesis checkpoint does not match at sample {index}")
        cache[helpers.stringize_schema(row["schema"])] = row["question"]
        db_counts[row["schema"]["database"]] += 1
        table_counts.update((row["schema"]["database"], table["name"]) for table in row["schema"]["metadata"])

    start = perf_counter()
    if len(completed) < args.samples:
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        questioner = AutoModelForSeq2SeqLM.from_pretrained(source, local_files_only=True).to(args.device).eval()
        if questioner.generation_config.do_sample:
            raise ValueError("Synthesis caching requires the checkpoint's deterministic decoding")
        collate = collators.Schema2TextCollator(tokenizer=tokenizer, model_mode="seq2seq", max_length=256)
        from itertools import islice

        def generate_questions(items):
            batch = collate([{"schema": schema} for _, schema in items]).to(args.device)
            outputs = questioner.generate(**batch, max_new_tokens=128)
            return tokenizer.batch_decode(outputs, skip_special_tokens=True)

        with torch.inference_mode(), path.open("a", encoding="utf-8") as file:
            for offset in range(len(completed), args.samples, args.synthesis_batch):
                group = list(islice(sampler, args.synthesis_batch))
                unique = {helpers.stringize_schema(schema): schema for schema in group}
                missing = [(key, schema) for key, schema in unique.items() if key not in cache]
                if missing:
                    texts = generate_bounded(missing, generate_questions)
                    for (key, _), question in zip(missing, texts, strict=True):
                        if not question.strip():
                            raise ValueError(f"Questioner emitted an empty question in batch {offset}")
                        cache[key] = question
                lines = []
                for index, schema in enumerate(group, start=offset):
                    question = cache[helpers.stringize_schema(schema)]
                    lines.append(json.dumps({"index": index, "schema": schema, "question": question}, ensure_ascii=False))
                    db_counts[schema["database"]] += 1
                    table_counts.update((schema["database"], table["name"]) for table in schema["metadata"])
                file.write("\n".join(lines) + "\n")
                file.flush()
                if (offset // args.synthesis_batch) % 20 == 0:
                    print(f"{directory.name}: synthesized {offset + len(group)}/{args.samples}", flush=True)
        del questioner
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    report = {
        "questions": sum(db_counts.values()),
        "distinct_schema_prompts": len(cache),
        "distinct_synthetic_questions": len(set(cache.values())),
        "db_samples": dict(db_counts),
        "covered_tables": len(table_counts),
        "total_tables": sum(len(tables) for tables in schemas.values()),
        "sha256": sha256(path),
        "last_session_seconds": perf_counter() - start,
    }
    if report["questions"] != args.samples:
        raise ValueError("Synthetic corpus does not satisfy the requested size")
    if any(row["index"] != i for i, row in enumerate(read_jsonl(path))):
        raise ValueError("Synthetic corpus is not an ordered, unique list of sample indices")
    if args.samples == 100_000 and report["covered_tables"] != report["total_tables"]:
        raise ValueError("The paper-size synthetic corpus did not cover every catalog table")
    write_json(directory / "synthetic_summary.json", report)
    print(f"{directory.name}: synthetic corpus complete", flush=True)


def latest_complete_checkpoint(directory):
    if not directory.is_dir():
        return None
    numbers = sorted(
        (int(path.name.removeprefix("checkpoint-")) for path in directory.glob("checkpoint-*")
         if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()),
        reverse=True,
    )
    expected = ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")
    from safetensors import SafetensorError, safe_open

    for step in numbers:
        checkpoint = directory / f"checkpoint-{step}"
        try:
            if all((checkpoint / name).stat().st_size > 0 for name in expected):
                state = read_json(checkpoint / "trainer_state.json")
                weights = checkpoint / "model.safetensors"
                with safe_open(weights, framework="pt", device="cpu") as model:
                    has_shared_embedding = "shared.weight" in model.keys()
                if (state["global_step"] == step and has_shared_embedding
                        and all(zipfile.is_zipfile(checkpoint / name) for name in expected[1:4])):
                    return str(checkpoint)
        except (OSError, ValueError, KeyError, SafetensorError):
            pass
        print(f"Ignoring incomplete checkpoint {checkpoint.name}", flush=True)
    if numbers:
        raise ValueError(f"No complete training checkpoint in {directory}")
    return None


def train(graph, collators, directory, args):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    path = directory / "synthetic.jsonl"
    corpus = read_json(directory / "synthetic_summary.json")
    if corpus["sha256"] != sha256(path) or corpus["questions"] != args.samples:
        raise ValueError("Training input differs from completed synthesis")
    source = args.assets_dir / "t5-base"
    final = directory / "router"
    manifest_path = directory / "train_manifest.json"
    prior = read_json(manifest_path) if manifest_path.exists() else {}
    use_activation_checkpointing = prior.get("activation_checkpointing", False) if prior else args.device == "cuda"
    settings = {
        "base_model": MODELS["t5-base"][0],
        "base_revision": MODELS["t5-base"][1],
        "base_weights_sha256": sha256(source / "model.safetensors"),
        "synthetic_sha256": corpus["sha256"],
        "seed": SEED, "validation_fraction": 0.1, "epochs": args.epochs,
        "microbatch": args.train_batch, "gradient_accumulation": args.accumulation,
        "learning_rate": 5e-5, "optimizer": "AdamW", "scheduler": "linear",
        "precision": args.precision, "device": args.device,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
    }
    if use_activation_checkpointing or "activation_checkpointing" in prior:
        settings["activation_checkpointing"] = use_activation_checkpointing
    pin_json(manifest_path, settings)
    if final.exists():
        if not (final / "model.safetensors").exists() or not (directory / "train_summary.json").exists():
            raise ValueError(f"Final training artifact is incomplete: {final}")
        report = read_json(directory / "train_summary.json")
        if "model_sha256" in report and sha256(final / "model.safetensors") != report["model_sha256"]:
            raise ValueError(f"Final router differs from the training record: {final}")
        return
    set_seed(SEED)
    started = perf_counter()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(source, local_files_only=True)
    if tokenizer.sep_token is None:
        tokenizer.add_special_tokens({"sep_token": "<sep>"})
    model.resize_token_embeddings(len(tokenizer))
    collate = collators.Text2SchemaCollator(tokenizer, max_length=256, relational=True, G=graph)
    entries = read_jsonl(path)
    if len(entries) != args.samples:
        raise ValueError("Synthetic corpus record count changed")
    split = np.random.default_rng(SEED).permutation(len(entries))
    count_val = max(1, int(np.ceil(len(entries) * 0.1)))
    validation = [entries[i] for i in split[:count_val]]
    training = [entries[i] for i in split[count_val:]]
    checkpoints = directory / "checkpoints"
    training_args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch, per_device_eval_batch_size=args.train_batch,
        gradient_accumulation_steps=args.accumulation, learning_rate=5e-5,
        lr_scheduler_type="linear", warmup_steps=0, weight_decay=0.0, optim="adamw_torch",
        max_grad_norm=0.0, seed=SEED, report_to=[], remove_unused_columns=False,
        bf16=args.precision == "bf16", use_cpu=args.device == "cpu",
        gradient_checkpointing=use_activation_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_activation_checkpointing else None,
        eval_strategy="epoch", save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=2, logging_steps=25, disable_tqdm=True,
    )
    trainer = Trainer(
        model=model, args=training_args, data_collator=collate,
        train_dataset=training, eval_dataset=validation, processing_class=tokenizer,
    )
    restart = latest_complete_checkpoint(checkpoints)
    if restart:
        print(f"{directory.name}: resuming from {Path(restart).name}", flush=True)
    outcome = trainer.train(resume_from_checkpoint=restart)
    if outcome.global_step != trainer.state.max_steps:
        raise ValueError("Trainer ended before the planned optimizer steps were complete")
    temporary = directory / "router_in_progress"
    trainer.save_model(str(temporary))
    tokenizer.save_pretrained(temporary)
    write_json(directory / "train_summary.json", {
        "training_questions": len(training), "validation_questions": len(validation),
        "global_step": outcome.global_step, "epochs": trainer.state.epoch,
        "model_sha256": sha256(temporary / "model.safetensors"),
        "elapsed_seconds": perf_counter() - started, "metrics": outcome.metrics,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None,
        "log": trainer.state.log_history,
    })
    temporary.rename(final)
    print(f"{directory.name}: router trained for {trainer.state.global_step} optimizer steps", flush=True)
    del trainer, model
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


def hybrid_reference(dataset, rows):
    source = HYBRID_DIR / CATALOGS[dataset]
    archive = read_json(source)
    if len(archive) != len(rows):
        return {"status": "different_length", "archive_questions": len(archive)}
    for row, archived in zip(rows, archive, strict=True):
        if any(row[key] != archived.get(key) for key in ("question_id", "question", "db_id")):
            return {"status": "different_input", "first_mismatch": row["question_id"]}
    hits = sum(row["db_id"] == row["DB_result"] for row in archive)
    return {"status": "aligned", "correct": hits, "db_recall_at_1": hits / len(archive),
            "sha256": sha256(source)}


def terminal_aware_prefix(constraint, tokenizer, graph, node_type):
    """Prevent a table separator if the graph permits no subsequent table."""
    separator = tokenizer.sep_token_id

    @lru_cache(maxsize=16_384)
    def allowed(prefix):
        candidates = constraint(prefix)
        if separator not in candidates:
            return candidates
        database, tables = constraint.get_exist_schemas(prefix)
        if database is None:
            return candidates
        last_separator = max(i for i, token in enumerate(prefix) if token == separator)
        table = tokenizer.decode(prefix[last_separator + 1:])
        selected = {*tables, table}
        if any(neighbor.name not in selected for name in selected for neighbor in graph[node_type(name, database)]):
            return candidates
        return [token for token in candidates if token != separator]

    return allowed


def evaluate(dataset, schemas, graph, helpers, constraint_decoder, workloads, directory, args):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    final = directory / "router"
    model_hash = sha256(final / "model.safetensors")
    pin_json(directory / "evaluation_manifest.json", {
        "checkpoint_sha256": model_hash,
        "generation": GENERATION,
        "decoder_revision": DECODER_REVISION,
        "device": args.device,
        "batch_size": args.eval_batch,
    })
    tokenizer = AutoTokenizer.from_pretrained(final, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(final, local_files_only=True).to(args.device).eval()
    allowed = constraint_decoder(tokenizer=tokenizer, G=graph)
    allowed_for_prefix = terminal_aware_prefix(allowed, tokenizer, graph, helpers.Node)
    summary = {"dataset": dataset, "checkpoint_sha256": model_hash, "workloads": {}}
    audits = {}
    tables_by_db = {db: {table["name"] for table in tables} for db, tables in schemas.items()}

    def generate_ranked_schemas(group):
        batch = tokenizer(
            [row["question"] for row in group], padding=True, truncation=True, max_length=256,
            return_tensors="pt",
        ).to(args.device)
        tokens = model.generate(
            **batch, prefix_allowed_tokens_fn=lambda _, ids: allowed_for_prefix(tuple(ids.tolist())), **GENERATION,
        )
        return tokenizer.batch_decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    for name, rows in workloads.items():
        log_path = directory / f"{name}_predictions.jsonl"
        records = read_jsonl(log_path, resume=True)
        if len(records) > len(rows) or any(
            any(record[key] != row[key] for key in row)
            for record, row in zip(records, rows)
        ):
            raise ValueError(f"Wrong prediction checkpoint for {name}")
        batches = range(len(records), len(rows), args.eval_batch)
        with torch.inference_mode(), log_path.open("a", encoding="utf-8") as file:
            for offset in batches:
                group = rows[offset:offset + args.eval_batch]
                all_text = generate_bounded(group, generate_ranked_schemas)
                for index, row in enumerate(group):
                    start = index * GENERATION["num_return_sequences"]
                    texts = all_text[start:start + GENERATION["num_return_sequences"]]
                    predicted = []
                    for text in texts:
                        for special in (tokenizer.bos_token, tokenizer.pad_token, tokenizer.eos_token):
                            if special is not None:
                                text = text.replace(special, "")
                        predicted.append(helpers.deserialize_schema(text.strip(), tokenizer.sep_token))
                    db_ids = list(dict.fromkeys(item["database"] for item in predicted))
                    record = {**row, "DB_result": db_ids[0], "candidate_DBs": db_ids, "candidate_schemas": predicted}
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records.append(record)
                file.flush()
                if (offset // args.eval_batch) % 50 == 0:
                    print(f"{dataset}/{name}: ranked {len(records)}/{len(rows)}", flush=True)
        metrics = retrieval_metrics(records, dataset.endswith("-ambiguous"))
        metrics["invalid_database_predictions"] = sum(row["DB_result"] not in schemas for row in records)
        metrics["invalid_schema_sequences"] = sum(
            item["database"] not in tables_by_db or not tables_by_db[item["database"]].issuperset(item["tables"])
            for row in records for item in row["candidate_schemas"]
        )
        summary["workloads"][name] = metrics
        predictions_path = directory / f"{name}_predictions.json"
        write_json(predictions_path, records)
        audits[name] = audit_predictions(
            predictions_path, rows, metrics, ambiguous=dataset.endswith("-ambiguous"),
            sequence_count=GENERATION["num_return_sequences"],
        )
    summary["hybrid_original_reference"] = hybrid_reference(dataset, workloads["original"])
    if "paraphrase" in workloads:
        original, para = (read_json(directory / f"{name}_predictions.json") for name in ("original", "paraphrase"))
        changes = Counter()
        paired = []
        for before, after in zip(original, para, strict=True):
            pair = (before["question_id"], before["db_id"])
            if pair != (after["question_id"], after["db_id"]):
                raise ValueError("Prediction pairs do not match")
            changes[(before["DB_result"] == pair[1], after["DB_result"] == pair[1])] += 1
            paired.append({"question_id": pair[0], "db_id": pair[1],
                           "original": before["question"], "paraphrase": after["question"],
                           "dbcopilot_original": before["DB_result"], "dbcopilot_paraphrase": after["DB_result"]})
        summary["paired"] = {"correct_to_wrong": changes[(True, False)],
                             "wrong_to_correct": changes[(False, True)],
                             "changed_db": sum(r["dbcopilot_original"] != r["dbcopilot_paraphrase"] for r in paired)}
        write_json(directory / "paired_predictions.json", paired)
    write_json(directory / "audit.json", {"checkpoint_sha256": model_hash, "workloads": audits})
    write_json(directory / "summary.json", summary)


def report_matrix(output, datasets):
    results = []
    for dataset in datasets:
        directory = output / dataset
        path = directory / "summary.json"
        if not path.exists():
            continue
        summary = read_json(path)
        audit_path = directory / "audit.json"
        if audit_path.is_file():
            audit = read_json(audit_path)
            if audit["checkpoint_sha256"] != summary["checkpoint_sha256"]:
                raise ValueError(f"Audit points to a different checkpoint in {dataset}")
            for record in audit["workloads"].values():
                if sha256(directory / record["file"]) != record["sha256"]:
                    raise ValueError(f"Predictions changed since the audit in {dataset}")
        manifest = read_json(directory / "manifest.json")
        training = read_json(directory / "train_manifest.json")
        synthesis = read_json(directory / "synthesis_manifest.json")
        for wording, metrics in summary["workloads"].items():
            fields = {
                "dataset": dataset, "wording": wording,
                "db_candidates": len(manifest["candidate_database_ids"]),
                "synthetic_questions": synthesis["sample_count"], "epochs": training["epochs"],
                "questioner_trained_on_source_workload": manifest["questioner_trained_on_source_workload"],
                "db_recall_at_1": metrics["db_recall_at_1"], "db_recall_at_5": metrics["db_recall_at_5"],
                "correct": metrics["correct"], "questions": metrics["questions"],
                "family_accuracy": metrics.get("family_accuracy"),
                "checkpoint_sha256": summary["checkpoint_sha256"],
                "audit_verified": audit_path.is_file(),
            }
            results.append(fields)
    if results:
        path = output / "matrix.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        temporary.replace(path)


def run_catalog(dataset, upstream, collators, helpers, constraint_decoder, profile, args):
    directory = args.output_dir / dataset
    schemas, workloads, manifest = prepare(dataset, directory, upstream)
    print(f"{dataset}: {len(schemas)} DBs, {manifest['test_questions']}", flush=True)
    graph = build_graph(schemas, helpers)
    if args.stage in {"all", "synthesize"}:
        synthesize(schemas, graph, helpers, collators, profile, directory, args)
    if args.stage in {"all", "train"}:
        train(graph, collators, directory, args)
    if args.stage in {"all", "evaluate"}:
        evaluate(dataset, schemas, graph, helpers, constraint_decoder, workloads, directory, args)
        report_matrix(args.output_dir, CATALOGS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, nargs="+", choices=["all", *CATALOGS])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--assets-dir", default=ASSETS, type=Path)
    parser.add_argument("--stage", default="all", choices=("all", "prepare", "synthesize", "train", "evaluate"))
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--synthesis-batch", type=int, default=64)
    parser.add_argument("--train-batch", type=int, default=32)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    if args.samples < 2 or min(args.epochs, args.synthesis_batch, args.train_batch,
                              args.accumulation, args.eval_batch, args.save_steps) < 1:
        parser.error("Use at least two synthetic samples and positive training/generation settings")
    if "all" in args.dataset and args.dataset != ["all"]:
        parser.error("Use either all or a list of individual catalogs")
    if len(args.dataset) != len(set(args.dataset)):
        parser.error("List each catalog at most once")
    datasets = tuple(CATALOGS) if args.dataset == ["all"] else tuple(args.dataset)
    args.assets_dir = args.assets_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    with exclusive_run(args.output_dir):
        run(args, datasets)


def run(args, datasets):
    write_json(args.output_dir / "active_queue.json", {
        "datasets": list(datasets), "stage": args.stage, "worker_pid": os.getpid(),
    })
    upstream, collators, helpers, constraint_decoder = load_upstream(args.assets_dir)
    needs_synthesis = args.stage in {"all", "synthesize"}
    profile = sampling_profile(args.output_dir, upstream) if needs_synthesis else None
    failures = []
    if len(datasets) > 1:
        write_json(args.output_dir / f"{args.stage}_failures.json", failures)
    for dataset in datasets:
        try:
            run_catalog(dataset, upstream, collators, helpers, constraint_decoder, profile, args)
        except Exception as exc:
            if len(datasets) == 1:
                raise
            failures.append({"dataset": dataset, "error": repr(exc)})
            print(f"{dataset}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            write_json(args.output_dir / f"{args.stage}_failures.json", failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
