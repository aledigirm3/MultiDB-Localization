"""Count Hybrid-DB correct predictions by the actual BIRD ambiguous split kind."""

import argparse
from collections import Counter
from pathlib import Path

from priority2_data import ROOT, read, write_csv


def run(output):
    dataset = ROOT / "datasets" / "BIRDdev-ambiguous"
    metadata = read(dataset / "ambiguity_metadata.json")
    kinds = {clone: info["split_kind"] for family in metadata["databases"]
             for clone, info in family.get("clones", {}).items()}
    archive = ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval" / "BIRDdev_DB_extractor_ambiguous.json"
    counts = Counter()
    for row, source in zip(read(archive), read(dataset / "dev.json"), strict=True):
        if (row["db_id"], row["question"]) != (source["db_id"], source["question"]):
            raise ValueError("BIRD prediction and workload are misaligned")
        kind = kinds[row["db_id"]]
        family_correct = row["db_id"].rsplit("_", 1)[0] == row["DB_result"].rsplit("_", 1)[0]
        counts[kind, "questions"] += 1
        counts[kind, "correct"] += row["db_id"] == row["DB_result"]
        counts[kind, "within_family_errors"] += family_correct and row["db_id"] != row["DB_result"]
        counts[kind, "family_errors"] += not family_correct
    rows = []
    for kind in ("primary_value", "secondary_value", "remaining_values"):
        n = counts[kind, "questions"]
        rows.append({"group": kind, "questions": n, "correct": counts[kind, "correct"],
                     "accuracy": counts[kind, "correct"] / n,
                     "within_family_errors": counts[kind, "within_family_errors"],
                     "family_errors": counts[kind, "family_errors"]})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "bird_clone_groups.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
