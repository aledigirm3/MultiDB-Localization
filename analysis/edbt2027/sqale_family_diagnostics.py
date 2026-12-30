#!/usr/bin/env python3
"""Reproduce the SQaLE3 family-error diagnostic from the four archived inputs."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQALE = ROOT / "results_EDBT2027" / "sqale"
DEFAULT_OUTPUT = ROOT / "results" / "edbt2027" / "sqale_family_diagnostics"

# Commit and Git object IDs from the original M2 diagnostic, before integration.
REVISION = "29baae932fa1656e67e6010897a89ed028034bbc"
BLOBS = {
    "full/predictions.csv": "25000802e53ba48f928c3ae6d5a76579576ecc84",
    "full/family_errors.csv": "eb0ab83cd5d36b25fc3f761f27319b585eb9e288",
    "inputs/ambiguous_questions.json": "908c838b74cd60dd8fd2e436cb2f6ec84d391fcd",
    "inputs/ambiguity_metadata.json.gz": "626db7e129a65e7b9e2f229e7f902176e6ff09c0",
}
SINGLES = ["description_only", "dense_table_only", "bm25_value_only"]
PAIRS = ["dense_description", "dense_bm25", "description_bm25"]
RANKS = ["description", "dense_table", "bm25", "fused"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs():
    files = {}
    for rel, blob in BLOBS.items():
        b = (SQALE / rel).read_bytes()
        if not rel.endswith(".gz"):
            # The pinned Git blobs use CRLF for text inputs.
            b = b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        header = f"blob {len(b)}\0".encode()
        check(hashlib.sha1(header + b).hexdigest() == blob, f"Unexpected Git blob for {rel}")
        if rel.endswith(".gz"):
            b = gzip.decompress(b)
        if rel.endswith(".csv"):
            rows = list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"), newline="")))
            d = {int(r["question_id"]): r for r in rows}
            check(len(d) == len(rows), f"Duplicate question in {rel}")
        else:
            d = json.loads(b)
        files[Path(rel).name.split(".")[0]] = d
    return files


def family(db):
    check(re.fullmatch(r"schema_\d+_[123]", db), db)
    return db[:-2]


def catalog(meta):
    names, split, physical = {}, {}, 0
    for d in meta["databases"]:
        if d["status"] != "created":
            continue
        f = d["db_id"]
        check(f not in names and set(d["clones"]) == {f + "_" + i for i in "123"}, f)
        sets = [set(cl["table_counts"]) for cl in d["clones"].values()]
        check(sets[0] == sets[1] == sets[2], f)
        physical += sum(map(len, sets))
        names[f] = sets[0]
        split[f] = d["selected_table"].casefold()
    check(len(names) == 3646 and physical == 1288407, "Unexpected catalog")
    return names, split


def tables(sql):
    """SQLite table names for this fixed workload. Not a general SQL parser.

    This archive uses simple physical relation identifiers. Extract FROM and JOIN
    clauses in each scope and exclude CTE references. Check the grammar in use.
    """
    s = re.sub(r"""'(?:''|[^'])*'|"(?:""|[^"])*"|`[^`]*`|\[[^\]]*\]""", " § ", sql).casefold()
    check(not re.search(r"--|/\*|\b(?:from|join)\s+(?!\s)(?:[^\w(]|\w+\s*[.(])", s), sql)
    ctes = set(re.findall(r"(?:\bwith\s+|,\s*)(\w+)\s+as\s*\(\s*select\b", s))
    atoms = re.findall(r"\w+|[^\s]", s)
    relations, scope = set(), [False]
    end = set("select where group having order limit union intersect except window ;".split())
    for i, t in enumerate(atoms):
        if t == "(":
            scope.append(False)
        elif t == ")":
            scope.pop()
        elif t in end:
            scope[-1] = False
        elif t in ("from", "join") or (t == "," and scope[-1]):
            scope[-1] = True
            if atoms[i + 1] != "(":
                check(re.fullmatch(r"\w+", atoms[i + 1]), sql)
                relations.add(atoms[i + 1])
    check(len(scope) == 1 and relations - ctes, sql)
    return relations - ctes


def tokens(name):
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return [w for w in re.findall(r"[^\W\d_]+", name.casefold()) if len(w) >= 2]


def family_similarity(names, errors):
    """Use table names alone, independently of questions, values and retrieval scores."""
    n = len(names)
    vocab = {f: sorted({t for table in tt for t in tokens(table)}) for f, tt in names.items()}
    inverted = defaultdict(list)
    for f, terms in vocab.items():
        for term in terms:
            inverted[term].append(f)
    idf = {k: 1 + math.log((1 + n) / (1 + len(v))) for k, v in inverted.items()}
    norm = {f: math.sqrt(sum(idf[t] ** 2 for t in terms)) or 1.0 for f, terms in vocab.items()}
    # Empirical reference keeps the tendency to predict popular families.
    frequencies = Counter(r["pred"] for r in errors)
    by_gold = defaultdict(list)
    for r in errors:
        by_gold[r["gold"]].append(r)
    k = (n - 1) // 10
    for gold, rows in by_gold.items():
        sim = defaultdict(float)
        for t in vocab[gold]:
            for f in inverted[t]:
                sim[f] += (idf[t] / norm[gold]) * (idf[t] / norm[f])
        cos = {f: round(sim.get(f, 0), 12) for f in names if f != gold}
        cuts = sorted(cos.values(), reverse=True)
        # A tie crossing the 10% boundary is excluded in full.
        neighbors = {f for f, s in cos.items() if s > cuts[k]}
        # Condition on predicting a family other than gold for this question.
        uniform = len(neighbors) / (n - 1)
        weighted = sum(frequencies[f] for f in neighbors) / (len(errors) - frequencies[gold])
        for r in rows:
            val = cos[r["pred"]]
            r["cosine"] = val
            r["neighbor_rank"] = sum(x >= val for x in cos.values())
            r["top_decile"] = int(r["pred"] in neighbors)
            r["uniform_ref"] = uniform
            r["weighted_ref"] = weighted


def analyze(files):
    names, split = catalog(files["ambiguity_metadata"])
    catalog_names = {f: {s.casefold() for s in ts} for f, ts in names.items()}
    lookup = defaultdict(set)
    for f, ts in catalog_names.items():
        for t in ts:
            lookup[t].add(f)
    p, e = files["predictions"], files["family_errors"]
    questions = files["ambiguous_questions"]
    check(len(p) == len(questions) == 4281 and len(e) == 2401, "Archive length")
    check(set(p) == {q["question_id"] for q in questions}, "Question alignment")
    check(set(e) <= p.keys(), "Unknown question in family errors")
    rows = []
    for q in questions:
        i = q["question_id"]
        pred = p[i]
        check(pred["gold"] == q["db_id"] and pred["archive"] == pred["full_hybrid"], i)
        g, h = family(q["db_id"]), family(pred["full_hybrid"])
        check(h in names and ((i in e) == (g != h)), i)
        needed = tables(q["SQL"])
        check(split[g] in needed and needed <= catalog_names[g], i)
        others = set.intersection(*(lookup[t] for t in needed)) - {g}
        share = needed & catalog_names[h]
        hits = {m: int(family(pred[m]) == g) for m in SINGLES + PAIRS}
        single = int(any(hits[k] for k in SINGLES))
        row = dict(
            question_id=i,
            gold=g,
            pred=h,
            family_hit=int(g == h),
            clone_hit=int(q["db_id"] == pred["full_hybrid"]),
            single_hit=single,
            **hits,
            gold_tables="|".join(sorted(needed)),
            n_tables=len(needed),
            competitors=len(others),
            covers_all=int(h != g and h in others),
            shared_names=len(share) if g != h else "",
            group="correct",
        )
        if i in e:
            er = e[i]
            check(er["gold_db"] == pred["gold"] and er["predicted_archive"] == pred["archive"], i)
            for ch, col in zip(RANKS, SINGLES + ["full_hybrid"]):
                rank = int(er[ch + "_rank"])
                check(er[ch + "_top_family"] == family(pred[col]), i)
                check((rank == 1) == (er[ch + "_top_family"] == g), i)
                row[ch + "_rank"] = rank
            check(single == int(er["any_channel_top1"]), i)
            check(single == int(any(int(er[k + "_best_tied_rank"]) == 1 for k in RANKS[:3])), i)
            row["best_table_rank"] = min(row["dense_table_rank"], row["bm25_rank"])
            row["group"] = (
                "single_wins"
                if single
                else ("table_top10" if row["best_table_rank"] <= 10 else "neither_table_top10")
            )
        rows.append(row)
    errors = [r for r in rows if not r["family_hit"]]
    family_similarity(names, errors)
    return rows


def summary(rows):
    errors = [r for r in rows if not r["family_hit"]]

    def subgroup(group):
        return dict(
            n=len(group),
            median_fused_rank=statistics.median(r["fused_rank"] for r in group),
            fused_top10=sum(r["fused_rank"] <= 10 for r in group),
            median_best_table=statistics.median(r["best_table_rank"] for r in group),
            both_table_below_100=sum(r["best_table_rank"] > 100 for r in group),
            near_schema=sum(r["top_decile"] for r in group),
            near_pct=round(100 * statistics.mean(r["top_decile"] for r in group), 4),
            expected_pct=round(100 * statistics.mean(r["weighted_ref"] for r in group), 4),
            uniform_pct=round(100 * statistics.mean(r["uniform_ref"] for r in group), 4),
            missed_by_all_pairs=sum(not any(r[k] for k in PAIRS) for r in group),
            dense_bm25_recovered=sum(r["dense_bm25"] for r in group),
            all_names=sum(r["covers_all"] for r in group),
            any_name=sum(r["shared_names"] > 0 for r in group),
            no_name_but_near=sum(r["shared_names"] == 0 and r["top_decile"] for r in group),
        )

    def acc(group):
        return dict(
            n=len(group),
            family_hits=sum(r["family_hit"] for r in group),
            accuracy_pct=round(100 * statistics.mean(r["family_hit"] for r in group), 4),
        )

    groups = {"all": errors, "no_single": [r for r in errors if not r["single_hit"]]}
    for label in ["single_wins", "table_top10", "neither_table_top10"]:
        groups[label] = [r for r in errors if r["group"] == label]
    contrast = {}
    for label, group in [
        ("all", rows),
        ("single_table", [r for r in rows if r["n_tables"] == 1]),
        ("multi_table", [r for r in rows if r["n_tables"] > 1]),
    ]:
        contrast[label] = {
            "competitor": acc([r for r in group if r["competitors"]]),
            "no_competitor": acc([r for r in group if not r["competitors"]]),
        }
    return dict(
        revision=REVISION,
        questions=len(rows),
        exact=sum(r["clone_hit"] for r in rows),
        correct_family=sum(r["family_hit"] for r in rows),
        fusion_only=sum(r["family_hit"] and not r["single_hit"] for r in rows),
        no_description_hits=sum(r["dense_bm25"] for r in rows),
        no_description_losses=sum(r["family_hit"] and not r["dense_bm25"] for r in rows),
        repairs_with_any_single_or_pair=sum(any(r[m] for m in SINGLES + PAIRS) for r in errors),
        errors={k: subgroup(v) for k, v in groups.items()},
        table_coverage=contrast,
    )


def reproduce():
    """Return both artifacts in a stable UTF-8 format on every platform."""
    rows = analyze(inputs())
    stream = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {
        "by_question.csv": stream.getvalue().encode("utf-8"),
        "summary.json": (json.dumps(summary(rows), indent=2) + "\n").encode("utf-8"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(SQALE.parent.resolve()):
        parser.error("Use a local output directory outside the versioned archive.")
    artifacts = reproduce()
    output.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        (output / name).write_bytes(data)
    print(f"Wrote per-question results and summary to {output}")


if __name__ == "__main__":
    main()
