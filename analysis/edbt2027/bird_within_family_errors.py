"""Diagnose the 21 within-family Hybrid-DB errors on ambiguous BIRD dev."""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sqlglot
from sqlglot import exp

from optimized_efficiency import prepare_embedder, environment
from priority2_data import ROOT, read, write_csv
from retrieval_performance import retriever
from retrieval_sensitivity import BASELINE, PUBLISHED, check_reference, predict, published_inputs
from sqale_full_audit import fingerprint, save
from data_manipulation import normalize_and_stem_text, add_char4_tokens


DATASET = "BIRDdev-ambiguous"
CACHE = ROOT / "results_EDBT2027" / "sensitivity" / "weight_grid" / DATASET
CHANNELS = ("description", "dense_table", BASELINE)


def family(database):
    return database.rsplit("_", 1)[0]


def quoted(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def split_literal(sql, table, column):
    tree = sqlglot.parse_one(sql, read="sqlite")
    aliases = {node.alias_or_name.casefold(): node.name.casefold() for node in tree.find_all(exp.Table)}
    found = []
    for equality in tree.find_all(exp.EQ):
        for field, literal in ((equality.left, equality.right), (equality.right, equality.left)):
            if (isinstance(field, exp.Column) and field.name.casefold() == column.casefold()
                    and (not field.table or aliases.get(field.table.casefold()) == table.casefold())
                    and isinstance(literal, exp.Literal) and literal.is_string):
                found.append(literal.this)
    if len(found) != 1:
        raise ValueError(f"Expected a single positive split-column literal: {table}.{column}: {sql}")
    return found[0]


def column_distribution(dataset_dir, db, table, column):
    path = dataset_dir / "dev_databases" / db / f"{db}.sqlite"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        values = conn.execute(f"SELECT {quoted(column)}, COUNT(*) FROM {quoted(table)} "
                              f"WHERE {quoted(column)} IS NOT NULL GROUP BY {quoted(column)} "
                              f"ORDER BY COUNT(*) DESC, CAST({quoted(column)} AS TEXT) ASC").fetchall()
    nonnull = sum(count for _, count in values)
    distinct = len(values)
    eligible = 0 < distinct < nonnull and distinct / nonnull <= .5
    return values, nonnull, distinct, eligible


def selected_document(schema, docs, table, column):
    table_index = [t.casefold() for t in schema["table_names_original"]].index(table.casefold())
    column_index = next(i for i, (t, c) in enumerate(schema["column_names_original"])
                        if t == table_index and c.casefold() == column.casefold())
    semantic_table = schema["table_names"][table_index]
    semantic_column = schema["column_names"][column_index][1]
    doc = next(d for d in docs if d["table"] == semantic_table)
    return doc, semantic_column


def normalized(value):
    return normalize_and_stem_text(str(value))


def score_sign(delta):
    return "gold" if delta > 0 else "prediction" if delta < 0 else "tie"


def score_cause(dense_gap, bm25_gap):
    if dense_gap == bm25_gap == 0:
        return "all_channels_tied"
    if bm25_gap > 0:
        return "bm25_gold_overruled_by_dense"
    if dense_gap > 0:
        return "dense_gold_overruled_by_bm25"
    return "neither_table_channel_favors_gold"


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    inputs = published_inputs(DATASET)
    cache_manifest = read(CACHE / "inputs.json")
    for label, path in inputs.items():
        if fingerprint(path) != cache_manifest["inputs"][label]["sha256"]:
            raise ValueError(f"Cached input changed: {label}")
    with np.load(CACHE / "scores.npz", allow_pickle=False) as archive:
        scores = {key: archive[key] for key in ("names", "gold", *CHANNELS)}
    names = scores["names"].tolist()
    samples, documents, descriptions = (read(inputs[label]) for label in ("questions", "documents", "descriptions"))
    baseline = predict(scores, PUBLISHED)
    check_reference(inputs, samples, baseline)
    if len(samples) != 126 or scores["gold"].tolist() != [q["db_id"] for q in samples]:
        raise ValueError("Unexpected BIRD ambiguous workload")
    dataset_dir = inputs["questions"].parent
    original_questions_path = ROOT / "datasets" / "BIRDdev" / "dev.json"
    original_questions = {q.get("question_id", i): q for i, q in enumerate(read(original_questions_path))}
    metadata = read(dataset_dir / "ambiguity_metadata.json")
    families = {r["db_id"]: r for r in metadata["databases"] if r["status"] == "created"}
    schemas = {r["db_id"]: r for r in read(dataset_dir / "dev_tables.json")}
    indices = retriever.build_table_indices_by_db(documents)
    docs_by_id = {db: [documents[i] for i in indices[db]] for db in names}
    terms = {db: {token for d in docs for token in d["bm25_text"].split()} for db, docs in docs_by_id.items()}
    text_by_db = {r["name"]: r["description"] for r in descriptions}
    for db in names:
        representative = family(db) + "_1"
        if text_by_db[db] != text_by_db[representative] or not np.array_equal(
            scores["description"][:, names.index(db)], scores["description"][:, names.index(representative)]
        ):
            raise ValueError("BIRD descriptions or scores differ within a family")

    # Rebuild the table-level channels from the documents for direct explanations.
    embedder = prepare_embedder()
    vectors = retriever.build_table_embeddings(embedder, documents)
    queries = embedder.get_sentences_embeddings([retriever.QUERY_INSTRUCTION + q["question"] for q in samples])
    dense_tables = retriever.cosine_score_matrix(queries, vectors, "Table").numpy()
    bm25 = retriever.build_bm25(documents)
    dense_normalized, bm25_normalized = [], []
    rows = []
    distributions = {}
    for i, (sample, predicted) in enumerate(zip(samples, baseline, strict=True)):
        gold, predicted = sample["db_id"], str(predicted)
        query = sample["question"]
        query_tokens = add_char4_tokens(normalize_and_stem_text(query)).split()
        raw_bm25 = np.maximum(bm25.get_scores(query_tokens), 0)
        dense_best = {db: sorted(indices[db], key=lambda j: -dense_tables[i, j])[:retriever.TABLE_EMBEDDING_TABLES_PER_DB] for db in names}
        bm25_best = {db: sorted(indices[db], key=lambda j: -raw_bm25[j])[:retriever.BM25_TABLES_PER_DB] for db in names}
        dense_db = {db: float(np.mean(dense_tables[i, dense_best[db]].astype(np.float64))) for db in names}
        bm25_db = {db: sum(float(raw_bm25[j]) for j in bm25_best[db]) / len(bm25_best[db]) for db in names}
        dense_normalized.append(list(retriever.min_max_normalize(dense_db).values()))
        bm25_normalized.append(list(retriever.normalize_bm25_scores(bm25_db).values()))
        if gold == predicted or family(gold) != family(predicted):
            continue

        base = family(gold)
        source_question = original_questions[sample["question_id"]]
        if source_question["db_id"] != base:
            raise ValueError(f"Source question family differs: {sample['question_id']}")
        definition = families[base]
        selected_table, selected_column = definition["selected_table"], definition["selected_column"]
        literal = split_literal(sample["SQL"], selected_table, selected_column)
        value = normalized(literal)
        target_tokens = set(add_char4_tokens(value).split())
        siblings = [db for db in names if family(db) == base and db != gold]
        unique_target = (target_tokens & set(query_tokens) & terms[gold]).difference(*(terms[db] for db in siblings))
        value_doc, semantic_column = selected_document(schemas[gold], docs_by_id[gold], selected_table, selected_column)
        values = value_doc["top_values"].get(semantic_column, [])
        key = gold, selected_table, selected_column
        if key not in distributions:
            distributions[key] = column_distribution(dataset_dir, *key)
        population, nonnull, distinct, eligible = distributions[key]
        expected = [v for v, _ in population[:50]] if eligible else []
        if values != expected:
            raise ValueError(f"Archived top values differ from SQLite: {key}")
        ranks = [rank for rank, (v, _) in enumerate(population, 1) if normalized(v) == value]
        exact_count = sum(count for v, count in population if v == literal)
        if not ranks or not exact_count:
            raise ValueError(f"Target value missing from gold clone: {gold}/{literal}")
        indexed = any(isinstance(v, str) and normalized(v) == value for v in values)
        dense_indexed = any(normalized(v) == value for v in values[:retriever.MAX_VALUES_PER_COLUMN])
        if indexed:
            evidence_cause = "indexed_with_distinctive_terms" if unique_target else "indexed_without_distinctive_terms"
            index_reason = "present"
        else:
            evidence_cause = "missing_from_index"
            index_reason = "all_values_unique" if distinct == nonnull else "high_distinct_ratio" if not eligible else "outside_top_50"

        gi, pi = names.index(gold), names.index(predicted)
        desc_gap, dense_gap, bm25_gap = (float(scores[channel][i, gi] - scores[channel][i, pi]) for channel in CHANNELS)
        margin = .25 * desc_gap + .5 * dense_gap + .25 * bm25_gap
        if margin > 0 or desc_gap != 0:
            raise ValueError(f"Unexpected fusion comparison at {sample['question_id']}")
        family_ids = [names.index(db) for db in names if family(db) == base]
        fused = sum(w * scores[ch][i] for w, ch in zip(PUBLISHED, CHANNELS, strict=True))
        ties = [names[j] for j in family_ids if fused[j] == fused[pi]]

        def table_details(db, ranking, similarities):
            return [{"table": documents[j]["table"], "score": float(similarities[j])} for j in ranking[db]]

        # BM25 sums single-token contributions. Attribute the gap between the two
        # selected top-table averages, retaining repeated query-token weights.
        token_gaps = []
        for token, count in Counter(query_tokens).items():
            contribution = bm25.get_scores([token]) * count
            gap = float(contribution[bm25_best[gold]].mean() - contribution[bm25_best[predicted]].mean())
            if gap:
                token_gaps.append({"token": token, "gold_minus_prediction": gap})
        token_gaps.sort(key=lambda r: r["gold_minus_prediction"])
        if not math.isclose(sum(r["gold_minus_prediction"] for r in token_gaps), bm25_db[gold] - bm25_db[predicted], abs_tol=1e-8):
            raise ValueError(f"Token contributions do not explain BM25 gap: {sample['question_id']}")
        pred_occurrences = [{"table": d["table"], "column": col, "value": v} for d in docs_by_id[predicted]
                            for col, vals in d["top_values"].items() for v in vals if isinstance(v, str) and normalized(v) == value]
        choices = {}
        for label, weights in (("bm25_only", (0, 0, 1)), ("dense_only", (0, 1, 0)), ("dense_bm25", (0, 2/3, 1/3))):
            altered = sum(w * scores[ch][i] for w, ch in zip(weights, CHANNELS, strict=True))
            choices[label] = {"within_family": names[max(family_ids, key=lambda j: altered[j])], "full_catalog": names[int(altered.argmax())]}
        rows.append({"question_id": sample["question_id"], "row": i, "question": query,
                     "original_question": source_question["question"], "question_unchanged": source_question["question"] == query, "sql": sample["SQL"],
                     "family": base, "gold": gold, "prediction": predicted, "gold_group": definition["clones"][gold]["split_kind"],
                     "split_table": selected_table, "split_column": selected_column, "split_literal": literal,
                     "literal_in_question": f" {value} " in f" {normalize_and_stem_text(query)} ",
                     "target_rows_in_gold": exact_count, "gold_column_non_null": nonnull, "gold_column_distinct": distinct,
                     "target_frequency_rank": min(ranks), "indexed_bm25": indexed, "indexed_dense": dense_indexed,
                     "index_reason": index_reason, "target_distinctive_query_tokens": sorted(unique_target), "evidence_cause": evidence_cause,
                     "description_gap": desc_gap, "dense_gap": dense_gap, "bm25_gap": bm25_gap, "fused_gap": margin,
                     "score_cause": score_cause(dense_gap, bm25_gap), "fused_top_ties": ties,
                     "dense_top_gold": table_details(gold, dense_best, dense_tables[i]),
                     "dense_top_predicted": table_details(predicted, dense_best, dense_tables[i]),
                     "bm25_top_gold": table_details(gold, bm25_best, raw_bm25),
                     "bm25_top_predicted": table_details(predicted, bm25_best, raw_bm25),
                     "bm25_gold_split_table_in_top2": any(documents[j]["table_id"] == value_doc["table_id"] for j in bm25_best[gold]),
                     "bm25_top_term_gaps": token_gaps[:5] + token_gaps[-5:] if len(token_gaps) > 10 else token_gaps,
                     "target_occurrences_in_predicted_values": pred_occurrences, "counterfactual_predictions": choices})

    dense_gap = float(np.max(np.abs(np.asarray(dense_normalized) - scores["dense_table"])))
    bm25_gap = float(np.max(np.abs(np.asarray(bm25_normalized) - scores[BASELINE])))
    if len(rows) != 21 or dense_gap > 1e-5 or bm25_gap > 1e-10:
        raise ValueError("Within-family errors or rebuilt channel scores disagree with archive")
    # All results are explicitly diagnostic on the archived errors; ablation
    # choices evaluate rankings with the evidence already available at retrieval.
    summary = {"questions": len(samples), "original_correct": int(np.count_nonzero(baseline == scores["gold"])),
               "family_correct": sum(family(str(p)) == family(g) for p, g in zip(baseline, scores["gold"], strict=True)),
               "within_family_errors": len(rows), "errors_by_family": dict(Counter(r["family"] for r in rows)),
               "questions_by_family": dict(Counter(family(q["db_id"]) for q in samples)),
               "errors_by_group": dict(Counter(r["gold_group"] for r in rows)),
               "score_causes": dict(Counter(r["score_cause"] for r in rows)),
               "evidence_causes": dict(Counter(r["evidence_cause"] for r in rows)),
               "missing_target_reasons": dict(Counter(r["index_reason"] for r in rows if not r["indexed_bm25"])),
               "target_in_bm25": sum(r["indexed_bm25"] for r in rows), "target_in_dense": sum(r["indexed_dense"] for r in rows),
               "literal_in_question": sum(r["literal_in_question"] for r in rows),
               "channel_pair_preferences": {channel: dict(Counter(score_sign(r[gap]) for r in rows))
                                            for channel, gap in (("description", "description_gap"), ("dense", "dense_gap"), ("bm25", "bm25_gap"))},
               "within_family_recovered": {label: sum(r["counterfactual_predictions"][label]["within_family"] == r["gold"] for r in rows)
                                           for label in ("bm25_only", "dense_only", "dense_bm25")},
               "full_catalog_recovered": {label: sum(r["counterfactual_predictions"][label]["full_catalog"] == r["gold"] for r in rows)
                                          for label in ("bm25_only", "dense_only", "dense_bm25")},
               "rebuilt_dense_score_max_abs_gap": dense_gap, "rebuilt_bm25_score_max_abs_gap": bm25_gap,
               "environment": environment(embedder), "weights": PUBLISHED,
               "input_sha256": {path.relative_to(ROOT).as_posix(): fingerprint(path) for path in
                                (*inputs.values(), original_questions_path, dataset_dir / "dev_tables.json", dataset_dir / "ambiguity_metadata.json", CACHE / "scores.npz")},
               "gold_sqlite_sha256": {db: fingerprint(dataset_dir / "dev_databases" / db / f"{db}.sqlite")
                                      for db in sorted({r["gold"] for r in rows})}}
    save(output / "details.json", rows)
    save(output / "summary.json", summary)
    write_csv(output / "details.csv", [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                                       for key, value in row.items()} for row in rows])
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
