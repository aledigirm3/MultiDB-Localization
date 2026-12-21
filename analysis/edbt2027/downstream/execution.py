"""Read-only execution against the original benchmark SQLite instances."""

import hashlib
import re
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from time import monotonic

import sqlglot

SQL_FENCE = re.compile(r"\A```(?:sql|sqlite)?\s*\n(.*?)\n?```\s*\Z", re.I | re.S)
DENIED_ACTIONS = {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA}
SLOW_CODEBASE_GOLD = "51fea273d02cd4c441cef13de0cad85b972419362caa9b1a1414dd3a787b65f3"


def extract_sql(answer):
    answer = re.sub(r"^\s*SQL\s*:\s*", "", answer.strip(), flags=re.I)
    fenced = SQL_FENCE.fullmatch(answer)
    if fenced:
        answer = fenced[1].strip()
    return answer if re.match(r"^(SELECT|WITH)\b", answer, re.I) else ""


def execute(database, sql, timeout, *, max_rows=None, allowed_rows=None):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        return read_query(connection, sql, timeout, max_rows=max_rows, allowed_rows=allowed_rows)


def read_query(connection, sql, timeout, *, max_rows=None, allowed_rows=None):
    deadline = monotonic() + timeout
    connection.execute("PRAGMA query_only=ON")
    connection.text_factory = lambda value: value.decode("utf-8", errors="ignore")
    connection.set_progress_handler(lambda: int(monotonic() > deadline), 1_000)
    connection.set_authorizer(
        lambda action, *_: sqlite3.SQLITE_DENY if action in DENIED_ACTIONS else sqlite3.SQLITE_OK
    )
    cursor = connection.execute(sql)
    if cursor.description is None:
        raise sqlite3.DatabaseError("Expected a query returning rows")
    rows = set() if allowed_rows is not None else []
    for row in cursor:
        if monotonic() > deadline:
            raise TimeoutError("SQLite result fetch exceeded the deadline")
        if allowed_rows is not None:
            if row not in allowed_rows:
                return None
            rows.add(row)
        else:
            rows.append(row)
            if max_rows is not None and len(rows) > max_rows:
                return None
    return rows


@lru_cache(maxsize=128)
def gold_result(database, gold_sql, timeout):
    fingerprint = hashlib.sha256(gold_sql.encode()).hexdigest()
    if database.stem == "codebase_community" and fingerprint == SLOW_CODEBASE_GOLD:
        # The unindexed plan repeatedly scans users for MAX(Reputation).
        # Execute the unchanged query on identical data with an index for that aggregate.
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(":memory:")) as replica:
                source.backup(replica)
                replica.execute("CREATE INDEX downstream_gold_users_reputation ON users(Reputation)")
                return read_query(replica, gold_sql, timeout)
    return execute(database, gold_sql, timeout)


def equivalent(gold, prediction, ordered):
    """Compare rows under a consistent column permutation, preserving multiplicity."""
    if len(gold) != len(prediction):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if len(prediction[0]) != width:
        return False
    comparable = tuple if ordered else Counter
    if comparable(gold) == comparable(prediction):
        return True
    signatures = [comparable(row[column] for row in prediction) for column in range(width)]
    candidates = []
    for column in range(width):
        signature = comparable(row[column] for row in gold)
        candidates.append([index for index, value in enumerate(signatures) if value == signature])

    def match(prefix):
        size = len(prefix)
        if size == width:
            return True
        gold_prefix = comparable(row[:size + 1] for row in gold)
        for column in candidates[size]:
            if column in prefix:
                continue
            extended = (*prefix, column)
            if gold_prefix == comparable(tuple(row[index] for index in extended) for row in prediction):
                if match(extended):
                    return True
        return False

    return match(())


def score(dataset, database, gold_sql, gold, prediction, timeout):
    if not prediction:
        return {"correct": False, "status": "missing_sql"}
    try:
        if dataset == "BIRDdev":
            expected = set(gold)
            actual = execute(database, prediction, timeout, allowed_rows=expected)
            correct = actual == expected
        else:
            actual = execute(database, prediction, timeout, max_rows=len(gold))
            if dataset == "ARCHER":
                ordered = bool(sqlglot.parse_one(gold_sql, read="sqlite").args.get("order"))
            else:
                ordered = "order by" in gold_sql.lower()
            correct = actual is not None and equivalent(gold, actual, ordered)
    except (sqlite3.Error, TimeoutError) as error:
        timed_out = isinstance(error, TimeoutError) or getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT
        return {"correct": False, "status": "timeout" if timed_out else "sql_error", "error": str(error)}
    return {"correct": correct, "status": "correct" if correct else "different_result"}
