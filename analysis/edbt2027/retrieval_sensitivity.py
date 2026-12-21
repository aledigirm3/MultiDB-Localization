"""Measure fusion-weight sensitivity and a 2x2 BM25 ablation for EDBT R1 D3."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from retrieval_performance import ROOT, build_catalog, read_json, save_json, score_queries, retriever
from data_manipulation import build_bm25_text
from DB_extractor_ablation import DATASETS, REFERENCE_DIR, source_family
from tune_DB_retrieval import build_weight_configs

WEIGHT_NAMES = ("DESCRIPTION_WEIGHT", "TABLE_WEIGHT", "BM25_WEIGHT")
PUBLISHED = tuple(getattr(retriever, name) for name in WEIGHT_NAMES)
GRID = [tuple(config[name] for name in WEIGHT_NAMES) for config in build_weight_configs()]
BM25_CASES = {
    "drop_digits_two_values": (False, 2),
    "drop_digits_one_value": (False, 1),
    "keep_digits_two_values": (True, 2),
    "keep_digits_one_value": (True, 1),
}
BASELINE = "drop_digits_two_values"


def published_inputs(dataset):
    paths = retriever.get_dataset_paths(dataset)
    return {
        "documents": paths["doc_path"],
        "descriptions": paths["descriptions_path"],
        "questions": paths["questions_path"],
        "reference": REFERENCE_DIR / paths["result_file_path"].name,
    }


def validation_inputs(dataset_dir):
    return {
        "documents": dataset_dir / "doc.json",
        "descriptions": dataset_dir / "descriptions.json",
        "questions": dataset_dir / "dev.json",
    }


def fingerprint(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_reference(inputs, samples, predictions):
    if "reference" not in inputs:
        return
    for index, (sample, predicted, expected) in enumerate(
        zip(samples, predictions, read_json(inputs["reference"]), strict=True)
    ):
        actual_key = (retriever.sample_question_id(sample, index), sample["question"], sample["db_id"], str(predicted))
        expected_key = (expected["question_id"], expected["question"], expected["db_id"], expected["DB_result"])
        if actual_key != expected_key:
            raise ValueError(f"Full hybrid differs from {inputs['reference'].name} at index {index}.")


def predict(scores, weights, bm25_case=BASELINE):
    result = (
        weights[0] * scores["description"] + weights[1] * scores["dense_table"]
        + weights[2] * scores[bm25_case]
    )
    return scores["names"][np.argmax(result, axis=1)]


def collect_scores(inputs, output, get_embedder, device, ablate_bm25):
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "scores.npz"
    manifest_path = output / "inputs.json"
    manifest = {
        "inputs": {
            name: {"path": str(path), "sha256": fingerprint(path)}
            for name, path in inputs.items()
        },
        "embedding_model": retriever.EMBEDDING_MODEL_NAME,
        "device": device,
        "torch": str(torch.__version__),
        "retriever_sha256": fingerprint(Path(retriever.__file__)),
        "preprocessing_sha256": fingerprint(ROOT / "src" / "data_manipulation.py"),
        "benchmark_scorer_sha256": fingerprint(Path(score_queries.__code__.co_filename)),
        "experiment_sha256": fingerprint(Path(__file__)),
        "channels": ["description", "dense_table", BASELINE],
        "bm25_cases": list(BM25_CASES) if ablate_bm25 else [BASELINE],
    }
    samples = read_json(inputs["questions"])
    if cache.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError(f"Input changes invalidate the cache in {output}. Use a new directory.")
        with np.load(cache, allow_pickle=False) as saved:
            scores = {key: saved[key] for key in saved.files}
        check_reference(inputs, samples, predict(scores, PUBLISHED))
        return scores

    documents = read_json(inputs["documents"])
    descriptions = read_json(inputs["descriptions"])
    if any(build_bm25_text(row) != row["bm25_text"] for row in documents):
        raise ValueError(f"Regenerated published BM25 text differs from {inputs['documents']}.")
    questions = [row["question"] for row in samples]
    embedder = get_embedder()
    catalog = build_catalog(embedder, documents, descriptions, {})
    names = sorted(catalog.names)
    gold = np.asarray([row["db_id"] for row in samples])
    if not set(gold) <= set(names):
        raise ValueError(f"Gold databases absent from {inputs['descriptions']}.")

    scored = score_queries(embedder, catalog, questions)
    matrices = np.asarray([
        [[channel[name] for name in names] for channel in channels]
        for _, channels in scored
    ], dtype=np.float64)
    scores = {
        "names": np.asarray(names),
        "gold": gold,
        "description": matrices[:, 0, :],
        "dense_table": matrices[:, 1, :],
        BASELINE: matrices[:, 2, :],
    }
    fused = predict(scores, PUBLISHED)
    if fused.tolist() != [db_id for db_id, _ in scored]:
        raise ValueError(f"Cached score fusion differs from the retriever for {inputs['questions']}.")
    check_reference(inputs, samples, fused)
    del scored

    if ablate_bm25:
        for case, (keep_digits, repetitions) in BM25_CASES.items():
            if case == BASELINE:
                continue
            variant_documents = [
                {**row, "bm25_text": build_bm25_text(
                    row, keep_digit_tokens=keep_digits, value_repetitions=repetitions,
                )}
                for row in documents
            ]
            index = retriever.build_bm25(variant_documents)
            matrix = np.empty_like(scores[BASELINE])
            for i, question in enumerate(questions):
                raw = retriever.get_bm25_db_scores(
                    question, variant_documents, index, catalog.names,
                    keep_digit_tokens=keep_digits,
                )
                normalized = retriever.normalize_bm25_scores(raw)
                matrix[i] = [normalized[name] for name in names]
            scores[case] = matrix

    save_json(manifest_path, manifest)
    temporary = output / "scores.tmp.npz"
    np.savez_compressed(temporary, **scores)
    temporary.replace(cache)
    return scores


def accuracy(predicted, gold, ambiguous):
    correct = int(np.count_nonzero(predicted == gold))
    result = {"correct": correct, "accuracy": correct / len(gold)}
    if ambiguous:
        families = sum(source_family(pred) == source_family(expected) for pred, expected in zip(predicted, gold, strict=True))
        result.update({
            "family_correct": families,
            "family_accuracy": families / len(gold),
            "clone_given_family": correct / families if families else None,
        })
    return result


def changes(predicted, baseline, gold):
    shifted = predicted == gold
    original = baseline == gold
    return {
        "predictions_changed": int(np.count_nonzero(predicted != baseline)),
        "wrong_to_correct": int(np.count_nonzero(shifted & ~original)),
        "correct_to_wrong": int(np.count_nonzero(original & ~shifted)),
    }


def grid_results(scores, ambiguous):
    return [
        {"weights": weights, **accuracy(predict(scores, weights), scores["gold"], ambiguous)}
        for weights in GRID
    ]


def distance(weights):
    return sum(abs(current - original) for current, original in zip(weights, PUBLISHED, strict=True))


def best_weights(rows):
    return min(rows, key=lambda row: (-row["correct"], round(distance(row["weights"]), 8), row["weights"]))


def evaluate(scores, output, ambiguous, weights_from_validation):
    gold = scores["gold"]
    published = predict(scores, PUBLISHED)
    grid_rows = grid_results(scores, ambiguous)
    save_json(output / "weight_grid.json", grid_rows)
    neighbors = [row for row in grid_rows if distance(row["weights"]) <= 0.10000001]
    cases = {}
    for case in BM25_CASES:
        predicted = predict(scores, PUBLISHED, case)
        cases[case] = {**accuracy(predicted, gold, ambiguous), **changes(predicted, published, gold)}
    result = {
        "questions": len(gold),
        "candidate_databases": len(scores["names"]),
        "published": {"weights": PUBLISHED, **accuracy(published, gold, ambiguous)},
        "within_one_weight_transfer_accuracy_range": [
            min(row["accuracy"] for row in neighbors), max(row["accuracy"] for row in neighbors),
        ],
        "best_on_this_workload_descriptive_only": best_weights(grid_rows),
        "bm25": cases,
    }
    if weights_from_validation is not None:
        predicted = predict(scores, weights_from_validation)
        result["birdtrain_ambiguous_weights"] = {
            "weights": weights_from_validation,
            **accuracy(predicted, gold, ambiguous),
            **changes(predicted, published, gold),
        }
    save_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, help="The dataset directory written by birdtrain_validation.py.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    retriever.validate_hyperparameters()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    embedder = None

    def get_embedder():
        nonlocal embedder
        if embedder is None:
            embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, args.device)
        return embedder

    report = {"datasets": {}}
    weights_from_validation = None
    if args.validation_dir is not None:
        directory = args.validation_dir.resolve()
        validation_out = output / "BIRDtrain-ambiguous-validation"
        inputs = validation_inputs(directory)
        family_ids = {source_family(row["name"]) for row in read_json(inputs["descriptions"])}
        bird_dev_ids = {row["name"] for row in read_json(published_inputs("BIRDdev")["descriptions"])}
        if family_ids & bird_dev_ids:
            raise ValueError("BIRD validation families overlap BIRD dev.")
        scores = collect_scores(inputs, validation_out, get_embedder, args.device, ablate_bm25=False)
        grid = grid_results(scores, ambiguous=True)
        selected = best_weights(grid)
        weights_from_validation = selected["weights"]
        save_json(validation_out / "weight_grid.json", grid)
        report["validation"] = {
            "questions": len(scores["gold"]),
            "families": len(family_ids),
            "candidate_clones": len(scores["names"]),
            "published": accuracy(predict(scores, PUBLISHED), scores["gold"], ambiguous=True),
            "selected": selected,
        }
        print(f"Selected {weights_from_validation} on {len(scores['gold'])} BIRD train ambiguous questions.", flush=True)

    for dataset in DATASETS:
        print(f"Scoring {dataset}.", flush=True)
        directory = output / dataset
        scores = collect_scores(published_inputs(dataset), directory, get_embedder, args.device, ablate_bm25=True)
        report["datasets"][dataset] = evaluate(scores, directory, dataset.endswith("-ambiguous"), weights_from_validation)
        save_json(output / "summary.json", report)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
