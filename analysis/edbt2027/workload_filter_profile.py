"""Profile SQL shapes before and after the published ambiguous-workload filter."""

import argparse
from collections import Counter
from functools import lru_cache
from statistics import mean, median
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from priority2_data import CATALOGS, ROOT, iter_array, read, write_csv


def sql_text(row):
    return row.get("SQL") or row["query"]


def source_family(db):
    base, _, suffix = db.rpartition("_")
    if suffix not in {"1", "2", "3"}:
        raise ValueError(f"Invalid clone ID {db}")
    return base


def unparen(node):
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def is_text(node, identifiers, sql):
    node = unparen(node)
    if isinstance(node, exp.Cast):
        node = unparen(node.this)
    if isinstance(node, exp.Literal):
        return node.is_string
    if isinstance(node, exp.Column) and not node.table:
        identifier = node.this
        start = identifier.meta.get("start")
        return (start is not None and sql[start] == '"' and identifier.args.get("quoted")
                and node.name.casefold() not in identifiers)
    return False


def sql_shape(sql, table_columns):
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Query):
        raise ValueError("Expected a query")
    tables = set()
    for scope in traverse_scope(tree):
        tables.update(source.name.casefold() for source in scope.sources.values() if isinstance(source, exp.Table))
    identifiers = {column for table in tables for column in table_columns.get(table, ())}
    identifiers.update(alias.alias.casefold() for alias in tree.find_all(exp.Alias))

    def column(node):
        node = unparen(node)
        return isinstance(node, exp.Column) and bool(node.table or node.name.casefold() in identifiers)

    has_eq = any(
        (column(node.left) and is_text(node.right, identifiers, sql))
        or (column(node.right) and is_text(node.left, identifiers, sql))
        for node in tree.find_all(exp.EQ)
    )
    membership = [
        isinstance(node.parent, exp.Not)
        for node in tree.find_all(exp.In)
        if column(node.this) and any(is_text(value, identifiers, sql) for value in node.expressions)
    ]
    return (len(tables), sum(1 for _ in tree.find_all(exp.Join)), sum(1 for _ in tree.find_all(exp.AggFunc)),
            has_eq, False in membership, True in membership)


def profile(dataset):
    folder = ROOT / "datasets" / dataset
    original_rows = read(folder / "dev.json")
    retained = read(folder.with_name(dataset + "-ambiguous") / "dev.json")
    schemas = {}
    expected = {row["db_id"] for row in original_rows}
    for schema in iter_array(folder / "dev_tables.json"):
        db = schema["db_id"]
        if db in expected:
            tables = schema["table_names_original"]
            columns = {t.casefold(): set() for t in tables}
            for index, name in schema["column_names_original"]:
                if index >= 0:
                    columns[tables[index].casefold()].add(name.casefold())
            schemas[db] = columns
    if set(schemas) != expected:
        raise ValueError(f"Missing schemas for {dataset}: {sorted(expected - set(schemas))[:10]}")

    @lru_cache(maxsize=16384)
    def shape(db, sql):
        return sql_shape(sql, schemas[db])

    def key(row, db):
        return db, row["question"], sql_text(row)

    source_keys = Counter(key(row, row["db_id"]) for row in original_rows)
    filtered_keys = Counter(key(row, source_family(row["db_id"])) for row in retained)
    missing = filtered_keys - source_keys
    workloads = [("original", original_rows), ("retained", retained)]
    if dataset == "BEAVER" and missing:
        aligned = [row for row in retained if source_keys[key(row, source_family(row["db_id"]))]]
        excluded = [row for row in retained if not source_keys[key(row, source_family(row["db_id"]))]]
        if (len(excluded) != missing.total() or any(
            source_family(row["db_id"]) != "dw" or not 1619 <= row["question_id"] <= 5903
            for row in excluded
        )):
            raise ValueError("Unexpected BEAVER rows outside the archived standard evaluation")
        workloads.append(("retained_aligned", aligned))
    elif missing:
        raise ValueError(f"Ambiguous workload is not an exact subset of {dataset}")
    detail, summary = [], []
    for label, rows in workloads:
        shapes = []
        for i, row in enumerate(rows):
            db = row["db_id"] if label == "original" else source_family(row["db_id"])
            item = {"dataset": dataset, "workload": label, "row": i,
                    "question_id": row.get("question_id", i), "db_id": row["db_id"]}
            try:
                nt, nj, na, eq, inc, excluded = shape(db, sql_text(row))
            except (sqlglot.errors.SqlglotError, ValueError) as error:
                item.update({"tables": "", "joins": "", "aggregates": "", "text_eq": "", "text_in": "",
                             "text_not_in": "", "parse_error": type(error).__name__})
            else:
                shapes.append((nt, nj, na, eq, inc, excluded))
                item.update({"tables": nt, "joins": nj, "aggregates": na, "text_eq": int(eq), "text_in": int(inc),
                             "text_not_in": int(excluded), "parse_error": ""})
            detail.append(item)
        n = len(shapes)
        result = {
            "dataset": dataset, "workload": label, "questions": len(rows), "parsed": n,
            "parse_failures": len(rows) - n,
            "text_eq": sum(s[3] for s in shapes), "text_in": sum(s[4] for s in shapes),
            "text_eq_or_in": sum(s[3] or s[4] for s in shapes),
            "text_not_in": sum(s[5] for s in shapes),
            "text_eq_or_in_including_negated": sum(s[3] or s[4] or s[5] for s in shapes),
            "multiple_tables": sum(s[0] > 1 for s in shapes),
            "has_join": sum(s[1] > 0 for s in shapes),
            "has_aggregate": sum(s[2] > 0 for s in shapes),
        }
        for name in ("text_eq", "text_in", "text_eq_or_in", "multiple_tables", "has_join", "has_aggregate"):
            result[name + "_fraction"] = result[name] / n
        for pos, name in enumerate(("tables", "joins", "aggregates")):
            result[name + "_mean"] = mean(s[pos] for s in shapes)
            result[name + "_median"] = median(s[pos] for s in shapes)
        summary.append(result)
    return summary, detail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=CATALOGS, default=CATALOGS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary, detail = [], []
    for dataset in args.datasets:
        results, shape_rows = profile(dataset)
        summary.extend(results)
        detail.extend(shape_rows)
        print(dataset, [(r["questions"], r["parsed"], r["text_eq_or_in"]) for r in results], flush=True)
    write_csv(args.output_dir / "workload_profile.csv", summary)
    write_csv(args.output_dir / "workload_questions.csv", detail)
