"""Verify archived EDBT results without running GPU inference or calling Bedrock."""

import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

if __package__:
    from . import sqale_family_diagnostics
else:
    import sqale_family_diagnostics


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results_EDBT2027"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def family(db):
    return db.rsplit("_", 1)[0]


def verify_hashes():
    manifest = read_json(ARCHIVE / "manifest.json")
    paths = {path.relative_to(ARCHIVE).as_posix() for path in ARCHIVE.rglob("*") if path.is_file()}
    require(paths == set(manifest["files"]) | {"manifest.json"}, "Unexpected or missing archive file")
    for name, info in manifest["files"].items():
        path = ARCHIVE / name
        require(path.stat().st_size == info["bytes"], f"Size differs: {name}")
        with path.open("rb") as handle:
            require(hashlib.file_digest(handle, "sha256").hexdigest() == info["sha256"], f"Hash differs: {name}")
    print(f"Verified {len(manifest['files'])} archive file hashes.")


def verify_sqale():
    directory = ARCHIVE / "sqale" / "full"
    predictions = read_csv(directory / "predictions.csv")
    errors = read_csv(directory / "family_errors.csv")
    summary = read_json(directory / "family_audit.json")
    require(len(predictions) == 4281 and all(r["archive"] == r["full_hybrid"] for r in predictions), "SQaLE3 replay differs")
    expected_errors = {r["question_id"] for r in predictions if family(r["gold"]) != family(r["archive"])}
    require(len(errors) == len(expected_errors) == 2401 and {r["question_id"] for r in errors} == expected_errors, "Family errors differ")
    require(sum(int(row["any_channel_top1"]) for row in errors) == summary["any_channel_top1"] == 506, "Channel top-1 count differs")
    for channel, metrics in summary["gold_family_rank"].items():
        ranks = [int(row[f"{channel}_rank"]) for row in errors]
        require(statistics.median(ranks) == metrics["median"], f"Median rank differs: {channel}")
        for k in (1, 5, 10):
            require(sum(r <= k for r in ranks) == metrics[f"top{k}"], f"Top-{k} rank differs: {channel}")
    for row in read_csv(directory / "channel_ablation.csv"):
        column = row["configuration"]
        exact = sum(p[column] == p["gold"] for p in predictions)
        family_correct = sum(family(p[column]) == family(p["gold"]) for p in predictions)
        require((exact, family_correct) == (int(row["correct"]), int(row["family_correct"])), f"Ablation differs: {column}")
    smaller = read_csv(ARCHIVE / "sqale" / "optimization" / "predictions.csv")
    require(len(smaller) == 14617 and all(row["archive"] == row["original"] == row["optimized"] for row in smaller), "Optimized predictions differ")
    print("Verified 18,898 Hybrid-DB predictions, 2,401 SQaLE3 family errors and seven ablations.")


def verify_sqale_family_diagnostics():
    directory = ARCHIVE / "sqale" / "family_diagnostics"
    for name, regenerated in sqale_family_diagnostics.reproduce().items():
        require(regenerated == (directory / name).read_bytes(), f"SQaLE3 diagnostic differs: {name}")
    stats = read_json(directory / "summary.json")
    groups = stats["errors"]
    require(
        (stats["questions"], stats["correct_family"], stats["exact"]) == (4281, 1880, 1731),
        "SQaLE3 family or clone accuracy differs",
    )
    require(
        (groups["single_wins"]["n"], groups["table_top10"]["n"], groups["neither_table_top10"]["n"])
        == (506, 829, 1066),
        "SQaLE3 error groups differ",
    )
    require(groups["neither_table_top10"]["missed_by_all_pairs"] == 1058, "SQaLE3 pair failures differ")
    require(
        (groups["all"]["dense_bm25_recovered"], stats["no_description_losses"]) == (318, 130),
        "SQaLE3 description comparison differs",
    )
    require(
        (groups["all"]["near_schema"], groups["all"]["expected_pct"], groups["all"]["uniform_pct"])
        == (1213, 15.2278, 9.8664),
        "SQaLE3 lexical similarity or reference rates differ",
    )
    print(
        "Reproduced 4,281 SQaLE3 diagnostics including 2,401 wrong-family predictions and reference rates."
    )


def verify_paraphrases():
    directory = ARCHIVE / "paraphrases" / "point2"
    predictions = read_csv(directory / "paired_predictions.csv")
    require(len(predictions) == 838, "Incorrect paraphrase count")
    for metric in read_csv(directory / "metrics.csv"):
        group = metric["paraphrase_group"]
        selected = [r for r in predictions if r["dataset"] == metric["dataset"] and (
            group == "all" or r["residual_paraphrase"] == group or
            (group == "lost_residual" and r["residual_original"] != "no_residual" and r["residual_paraphrase"] == "no_residual"))]
        column = f"{metric['method']}_{metric['wording']}"
        exact = sum(r[column] == r["gold_db"] for r in selected)
        families = sum(family(r[column]) == family(r["gold_db"]) for r in selected)
        require((len(selected), exact, families) == tuple(int(metric[k]) for k in ("questions", "correct", "family_correct")), f"Paraphrase metric differs: {metric}")
    print("Verified 838 paraphrase pairs across every reported subgroup.")


def verify_sql():
    directory = ARCHIVE / "downstream" / "point4"
    summary = read_json(directory / "full" / "summary.json")
    predictions = {dataset: read_jsonl(directory / "full" / dataset / "predictions.jsonl")
                   for dataset in ("SPIDERdev1.0", "BIRDdev", "ARCHER")}
    require(sum(map(len, predictions.values())) == 3086, "SQL workload size differs")
    require(sum(r["recomputed_rs"] for rows in predictions.values() for r in rows) == 80, "R/SR repair count differs")
    for metric in summary["scores"]:
        outcomes = [r["arms"][metric["arm"]] for r in predictions[metric["dataset"]]]
        require(len(outcomes) == metric["planned"] and sum(r["correct"] for r in outcomes) == metric["correct"], "SQL score differs")
    calls = read_jsonl(directory / "calls.jsonl")
    require(len(calls) == len({(r["question"], r["stage"]) for r in calls}) == 15663, "SQL call count differs")
    usage = Counter()
    for call in calls:
        tokens = call["response"]["usage"]
        usage.update({(call["stage"], "calls"): 1, (call["stage"], "input_tokens"): tokens["inputTokens"],
                      (call["stage"], "output_tokens"): tokens["outputTokens"]})
    for row in read_csv(ARCHIVE / "downstream" / "linking_tokens" / "stages.csv"):
        for key in ("calls", "input_tokens", "output_tokens"):
            require(usage[row["stage"], key] == int(row[f"measured_{key}"]), f"Logged SQL usage differs: {row['stage']}/{key}")
    print("Verified 12,344 SQL outcomes and all 15,663 measured calls.")


def verify_sensitivity():
    # NumPy is the only additional dependency for this score-cache replay.
    import numpy as np
    for path in sorted((ARCHIVE / "sensitivity" / "weight_grid").glob("*/scores.npz")):
        with np.load(path, allow_pickle=False) as saved:
            scores = {key: saved[key] for key in saved.files}
        for row in read_json(path.with_name("weight_grid.json")):
            d, t, b = row["weights"]
            fused = d * scores["description"] + t * scores["dense_table"] + b * scores["drop_digits_two_values"]
            predicted = scores["names"][np.argmax(fused, axis=1)]
            require(int(np.count_nonzero(predicted == scores["gold"])) == row["correct"], f"Weight-grid score differs: {path.parent.name}")
    print("Verified archived sensitivity weight grids from their cached channel scores.")


def verify_optimized_efficiency():
    efficiency = ARCHIVE / "efficiency"
    directory = efficiency / "optimized_followup"
    original = efficiency / "initial" / "spidertrain_retrieval_2026-11-27"
    for size in (20, 50, 100, 140):
        measured = read_json(directory / "curve" / f"catalog_{size}.json")
        expected = [r["predicted_db_id"] for r in read_json(original / f"catalog_{size}.json")["predictions"]]
        rows = measured["observations"]
        require(len(expected) == 128 and len(rows) == 384 and len({(r["repeat"], r["position"]) for r in rows}) == 384,
                f"Incorrect optimized curve workload: {size}")
        require(all(r["prediction"] == expected[r["position"]] for r in rows), f"Optimized curve predictions differ: {size}")
    original_pairs = {(r["catalog"], r["row"]): r for r in read_csv(efficiency / "priority2" / "catalog_hybrid_requests.csv")}
    llm_calls = {(r["catalog"], str(r["row"])): r for r in read_jsonl(efficiency / "priority2" / "catalog_llm_requests.jsonl")}
    paired = read_csv(directory / "paired" / "requests.csv")
    require(len(paired) == 450 and len({(r["catalog"], r["row"], r["repeat"]) for r in paired}) == 450,
            "Incorrect optimized paired workload")
    for row in paired:
        key = row["catalog"], row["row"]
        require(row["prediction"] == original_pairs[key]["prediction"] and row["llm_prediction"] == llm_calls[key]["prediction"]
                and float(row["llm_latency_s"]) == llm_calls[key]["latency_s"], f"Paired comparison differs: {key}")
    print("Verified optimized scalability and LLM comparison on 662 distinct catalog-question pairs.")


def verify_description_family():
    import numpy as np
    sensitivity = ARCHIVE / "sensitivity"
    directory = sensitivity / "description_family"
    predictions = read_csv(directory / "predictions.csv")
    metrics = read_csv(directory / "summary.csv")
    require(len(predictions) == 678 and len(metrics) == 9, "Unexpected family-description workload")
    for metric in metrics:
        dataset, condition = metric["dataset"], metric["condition"]
        rows = [r for r in predictions if r["dataset"] == dataset]
        with np.load(sensitivity / "weight_grid" / dataset / "scores.npz", allow_pickle=False) as scores, \
                np.load(directory / dataset / "description_scores.npz", allow_pickle=False) as description:
            require(np.array_equal(scores["names"], description["names"]), f"Candidate IDs differ: {dataset}")
            fused = .25 * description[condition] + .50 * scores["dense_table"] + .25 * scores["drop_digits_two_values"]
            actual = scores["names"][np.argmax(fused, axis=1)].tolist()
            require(actual == [r[condition] for r in rows], f"Family-description predictions differ: {dataset}/{condition}")
        require(sum(p == r["gold_db"] for p, r in zip(actual, rows, strict=True)) == int(metric["correct"]),
                f"Family-description accuracy differs: {dataset}/{condition}")
        require(sum(family(p) == family(r["gold_db"]) for p, r in zip(actual, rows, strict=True)) == int(metric["family_correct"]),
                f"Family-description family accuracy differs: {dataset}/{condition}")
    print("Verified 2,034 predictions for the shared family-description experiment.")


def verify_bird_within_family_errors():
    import numpy as np
    directory = ARCHIVE / "workload" / "bird_within_family_errors"
    details = read_json(directory / "details.json")
    summary = read_json(directory / "summary.json")
    reference = read_json(ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval" / "BIRDdev_DB_extractor_ambiguous.json")
    expected = [r for r in reference if r["db_id"] != r["DB_result"] and family(r["db_id"]) == family(r["DB_result"])]
    require(len(details) == len(expected) == 21 and [(r["question_id"], r["gold"], r["prediction"]) for r in details] ==
            [(r["question_id"], r["db_id"], r["DB_result"]) for r in expected], "BIRD error records differ")
    require(Counter(r["score_cause"] for r in details) == summary["score_causes"], "BIRD score-cause counts differ")
    require(Counter(r["evidence_cause"] for r in details) == summary["evidence_causes"], "BIRD evidence-cause counts differ")
    with np.load(ARCHIVE / "sensitivity" / "weight_grid" / "BIRDdev-ambiguous" / "scores.npz", allow_pickle=False) as scores:
        names = scores["names"].tolist()
        for r in details:
            i, gold, prediction = r["row"], names.index(r["gold"]), names.index(r["prediction"])
            for channel, field in (("description", "description_gap"), ("dense_table", "dense_gap"),
                                   ("drop_digits_two_values", "bm25_gap")):
                require(float(scores[channel][i, gold] - scores[channel][i, prediction]) == r[field],
                        f"BIRD archived score gap differs: {r['question_id']}/{channel}")
    print("Verified the 21 BIRD within-family error records and channel margins.")


def verify_ambiguous_full():
    folder = ARCHIVE / "downstream"
    rows = read_jsonl(folder / "ambiguous_full_check/predictions.jsonl")
    gold = {(row["dataset"], row["question_id"]): row
            for row in read_jsonl(folder / "ambiguous_replay/predictions.jsonl") if row["method"] == "Gold"}
    require(len(rows) == len(gold) == 188, "Unexpected full-schema sample size")
    for dataset, expected in {"SPIDERdev1.0": (34, 25, 25, 26), "BIRDdev": (126, 37, 38, 41),
                              "ARCHER": (28, 4, 4, 7)}.items():
        source = {r["index"]: r for r in read_jsonl(folder / "point4/full" / dataset / "predictions.jsonl")}
        items = [row for row in rows if row["dataset"] == dataset]
        for row in items:
            reduced = gold.pop((dataset, row["question_id"]))
            original = source[row["original_index"]]
            full = original["arms"]["full"]
            require(row["gold_db"] == reduced["gold"] and row["r_correct"] == reduced["correct"]
                    and row["original_index"] == reduced["original_index"]
                    and (original["db_id"], original["question"], original["gold_sql"]) ==
                    (family(reduced["gold"]), reduced["question"], reduced["gold_sql"])
                    and (row["sql"], row["original_correct"]) == (full["sql"], full["correct"])
                    and row["correct"] == (row["status"] == "correct"), "Full-schema replay misaligned")
        counts = tuple(sum(r[key] for r in items) for key in ("original_correct", "correct", "r_correct"))
        require((len(items), *counts) == expected, f"{dataset}: unexpected full-schema comparison")
    require(not gold, "Missing full-schema results")
    print("Verified 188 matched questions: 67 full-schema and 74 R successes on gold clones.")


def verify_ambiguous_replay():
    directory = ARCHIVE / "downstream" / "ambiguous_replay"
    records = read_jsonl(directory / "predictions.jsonl")
    summary = read_csv(directory / "summary.csv")
    generations = read_json(directory / "regenerated.json")
    reference = {(row["dataset"], row["question_id"]): row for row in records if row["method"] == "Gold"}
    require(len(records) == 752 and len(reference) == 188 and len(summary) == 16, "Unexpected replay size")
    for row in records:
        gold = reference[row["dataset"], row["question_id"]]
        route = ("exact" if row["gold"] == row["target"] else "wrong_clone"
                 if family(row["gold"]) == family(row["target"]) else "wrong_family")
        require(row["route"] == route and row["gold"] == gold["gold"] and row["gold_sql"] == gold["gold_sql"],
                "Misaligned clone or gold SQL")
        expected = generations[row["generation"]]["sql"] if route == "wrong_family" else gold["sql"]
        require(row["sql"] == expected and row["status"] not in {"pending", "timeout"}
                and row["correct"] == (row["status"] == "correct"), "Invalid archived R outcome")
    for row in summary:
        items = [r for r in records if r["method"] == row["method"] and row["dataset"] in ("all", r["dataset"])]
        require(len(items) == int(row["questions"]) and sum(r["correct"] for r in items) == int(row["execution_correct"]),
                "Execution totals differ")
        for route in ("exact", "wrong_clone", "wrong_family"):
            subset = [r for r in items if r["route"] == route]
            require(len(subset) == int(row[route]) and sum(r["correct"] for r in subset) == int(row[route + "_match"]),
                    "Wrong-database breakdown differs")
    print("Verified 752 SQL outcomes on 188 ambiguous questions with four database-selection conditions.")


if __name__ == "__main__":
    verify_hashes()
    verify_sqale()
    verify_sqale_family_diagnostics()
    verify_paraphrases()
    verify_sql()
    verify_ambiguous_replay()
    verify_ambiguous_full()
    verify_sensitivity()
    verify_optimized_efficiency()
    verify_description_family()
    verify_bird_within_family_errors()
