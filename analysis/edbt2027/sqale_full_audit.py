"""Full SQaLE3 channel audit with a disk-backed, exact sparse BM25 index."""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from array import array
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import torch
from sentence_transformers import util

from priority2_data import ROOT, iter_array, read, write_csv
from retrieval_performance import retriever
from DB_extractor_ablation import WEIGHT_CONFIGURATIONS

DATASET = "SQALE3-ambiguous"
ARCHIVE = ROOT / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval" / "SQALE3_DB_extractor_ambiguous.json"
WEIGHTS = (retriever.DESCRIPTION_WEIGHT, retriever.TABLE_WEIGHT, retriever.BM25_WEIGHT)
CHANNELS = ("description", "dense_table", "bm25")
CONFIGURATIONS = {name: weights for name, weights in WEIGHT_CONFIGURATIONS.items()
                  if name != "full_hybrid_no_values"}


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def input_manifest():
    paths = retriever.get_dataset_paths(DATASET)
    return {
        "dataset": DATASET,
        "source_files": {
            key: {"path": str(path.relative_to(ROOT)), "sha256": fingerprint(path)}
            for key, path in {**{k: paths[k] for k in ("doc_path", "descriptions_path", "questions_path")},
                              "archive": ARCHIVE}.items()
        },
        "retriever_sha256": fingerprint(Path(retriever.__file__)),
        "preprocessing_sha256": fingerprint(ROOT / "src" / "data_manipulation.py"),
        "model": retriever.EMBEDDING_MODEL_NAME,
        "torch": str(torch.__version__),
        "weights": list(WEIGHTS),
        "bm25_k1": retriever.BM25_K1,
        "bm25_b": retriever.BM25_B,
        "top_dense": retriever.TABLE_EMBEDDING_TABLES_PER_DB,
        "top_bm25": retriever.BM25_TABLES_PER_DB,
        "char4": retriever.BM25_USE_CHAR4,
    }


class CorpusBuilder:
    """Keep compact posting arrays and exact-string deduplicated dense text."""

    def __init__(self, names):
        self.names = {name: index for index, name in enumerate(names)}
        self.vocab = {}
        self.ids = array("i")
        self.freqs = array("i")
        self.ptr = array("q", [0])
        self.lengths = array("i")
        self.db = array("i")
        self.text_ids = {}
        self.doc_text = array("i")

    def add(self, doc):
        self.db.append(self.names[doc["db"]])
        tokens = doc["bm25_text"].split()
        if not retriever.BM25_USE_CHAR4:
            tokens = [token for token in tokens if not token.startswith("char4:")]
        self.lengths.append(len(tokens))
        frequencies = Counter(tokens)
        for token, count in frequencies.items():
            idx = self.vocab.setdefault(token, len(self.vocab))
            self.ids.append(idx)
            self.freqs.append(count)
        self.ptr.append(len(self.ids))
        text = retriever.build_table_text(doc)
        self.doc_text.append(self.text_ids.setdefault(text, len(self.text_ids)))

    def posting_index(self):
        csr = sp.csr_matrix(
            (np.asarray(self.freqs), np.asarray(self.ids), np.asarray(self.ptr)),
            shape=(len(self.db), len(self.vocab)),
        )
        return csr.tocsc()


class ExactBM25:
    def __init__(self, vocab, lengths, db, postings, database_count):
        self.vocab, self.lengths, self.db, self.postings = vocab, lengths, db, postings
        self.database_count = database_count
        self.counts = np.bincount(self.db, minlength=database_count)
        if np.any(self.counts == 0):
            raise ValueError("A database has no indexed table")
        self.order = np.argsort(self.db, kind="stable")
        self.sorted_db = self.db[self.order]
        self.starts = np.concatenate(([0], np.cumsum(self.counts)[:-1]))
        self.positions = np.arange(len(db))
        self.divisor = np.minimum(self.counts, retriever.BM25_TABLES_PER_DB)
        self.norm = retriever.BM25_K1 * (1 - retriever.BM25_B + retriever.BM25_B * lengths / lengths.mean())
        # Match rank_bm25's insertion-order summation and negative-IDF floor.
        n = len(db)
        dfs = np.diff(postings.indptr)
        idf = [math.log(n - int(df) + .5) - math.log(int(df) + .5) for df in dfs]
        epsilon = 0.25 * sum(idf) / len(idf)
        self.idf = np.asarray([value if value >= 0 else epsilon for value in idf], dtype=np.float64)

    def table_scores(self, query):
        normalized = retriever.normalize_and_stem_text(query)
        words = (retriever.add_char4_tokens(normalized).split() if retriever.BM25_USE_CHAR4
                 else normalized.split())
        scores = np.zeros(len(self.db))
        for token in words:
            index = self.vocab.get(token)
            if index is None:
                continue
            start, end = self.postings.indptr[index:index + 2]
            rows = self.postings.indices[start:end]
            count = self.postings.data[start:end]
            scores[rows] += self.idf[index] * (
                count * (retriever.BM25_K1 + 1) / (count + self.norm[rows])
            )
        return np.maximum(scores, 0)

    def score(self, query):
        ordered = self.table_scores(query)[self.order]
        best = np.maximum.reduceat(ordered, self.starts)
        if retriever.BM25_TABLES_PER_DB != 2:
            raise ValueError("Full audit expects the published top-two sparse aggregation")
        first = np.minimum.reduceat(
            np.where(ordered == best[self.sorted_db], self.positions, len(ordered)), self.starts
        )
        ordered[first] = 0
        return (best + np.maximum.reduceat(ordered, self.starts)) / self.divisor


def save_array(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as file:
        np.save(file, data, allow_pickle=False)
    temporary.replace(path)


def load_array(path, writable=False):
    return np.load(path, mmap_mode="r+" if writable else "r", allow_pickle=False)


def prepare(output):
    start = perf_counter()
    paths = retriever.get_dataset_paths(DATASET)
    manifest = input_manifest()
    stage = output / "corpus.json"
    if stage.exists():
        existing = read(stage)
        if existing["inputs"] != manifest:
            raise ValueError("Archived catalog inputs changed")
        print("Reusing verified corpus stage.", flush=True)
        return existing
    names = sorted(row["name"] for row in read(paths["descriptions_path"]))
    if len(names) != 10938 or len(set(names)) != len(names):
        raise ValueError("Unexpected SQaLE3 catalog")
    builder = CorpusBuilder(names)
    scan_start = perf_counter()
    for i, doc in enumerate(iter_array(paths["doc_path"]), start=1):
        builder.add(doc)
        if i % 100_000 == 0:
            print(f"Corpus {i:,} tables; {len(builder.text_ids):,} unique dense texts; "
                  f"{len(builder.ids):,} sparse postings", flush=True)
    scan_seconds = perf_counter() - scan_start
    if len(builder.db) != 1288407:
        raise ValueError("Unexpected SQaLE3 table count")
    convert_start = perf_counter()
    postings = builder.posting_index()
    save_array(output / "bm25_indices.npy", postings.indices)
    save_array(output / "bm25_indptr.npy", postings.indptr)
    save_array(output / "bm25_freqs.npy", postings.data)
    save_array(output / "table_lengths.npy", np.asarray(builder.lengths))
    save_array(output / "table_db.npy", np.asarray(builder.db))
    save_array(output / "table_to_text.npy", np.asarray(builder.doc_text))
    save(output / "vocab.json", builder.vocab)
    save(output / "names.json", names)
    with (output / "unique_texts.jsonl").open("w", encoding="utf-8") as file:
        for text in builder.text_ids:
            file.write(json.dumps(text, ensure_ascii=False) + "\n")
    stats = {
        "inputs": manifest, "tables": len(builder.db), "databases": len(names),
        "unique_dense_texts": len(builder.text_ids), "postings": int(postings.nnz),
        "vocabulary": len(builder.vocab), "source_scan_and_extraction_s": scan_seconds,
        "sparse_conversion_and_serialization_s": perf_counter() - convert_start,
        "corpus_build_s": perf_counter() - start,
    }
    save(stage, stats)
    print(f"Corpus ready: {stats['unique_dense_texts']:,} unique dense texts, "
          f"{stats['postings']:,} sparse postings.", flush=True)
    return stats


def sparse_index(output):
    names = read(output / "names.json")
    vocab = read(output / "vocab.json")
    lengths = load_array(output / "table_lengths.npy")
    db = load_array(output / "table_db.npy")
    postings = sp.csc_matrix(
        (load_array(output / "bm25_freqs.npy"), load_array(output / "bm25_indices.npy"),
         load_array(output / "bm25_indptr.npy")),
        shape=(len(db), len(vocab)),
    )
    return ExactBM25(vocab, lengths, db, postings, len(names))


def dense_index(output, corpus, embedder, chunk=8192):
    """Deduplicate identical encoder inputs, then materialize one vector per table."""
    completed = output / "dense.json"
    if completed.exists():
        result = read(completed)
        if result["unique_dense_texts"] != corpus["unique_dense_texts"]:
            raise ValueError("Dense stage does not match the corpus")
        return result
    total = corpus["unique_dense_texts"]
    width = embedder.embedding_size
    state_path = output / "embedding_progress.json"
    temporary_vectors = output / "unique_vectors.npy"
    if state_path.exists():
        state = read(state_path)
        vectors = load_array(temporary_vectors, writable=True)
        if vectors.shape != (total, width):
            raise ValueError("Unexpected partial embedding shape")
    else:
        state = {"completed": 0, "encoding_s": 0.0}
        vectors = np.lib.format.open_memmap(temporary_vectors, mode="w+", dtype=np.float32, shape=(total, width))
    offset = state["completed"]
    with (output / "unique_texts.jsonl").open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            if index < offset:
                continue
            if index == offset:
                group = []
            group.append(json.loads(line))
            if len(group) < chunk and index + 1 < total:
                continue
            started = perf_counter()
            encoded = embedder.get_sentences_embeddings(group, as_tensor=False)
            if encoded.shape != (len(group), width) or not np.isfinite(encoded).all():
                raise ValueError("Invalid dense embeddings")
            vectors[offset:index + 1] = encoded
            vectors.flush()
            state["encoding_s"] += perf_counter() - started
            offset = index + 1
            state["completed"] = offset
            save(state_path, state)
            print(f"Dense encoding {offset:,}/{total:,}; {state['encoding_s']/60:.1f} min", flush=True)
    if offset != total:
        raise ValueError("Incomplete dense embeddings")
    started = perf_counter()
    mapping = load_array(output / "table_to_text.npy")
    all_vectors = np.lib.format.open_memmap(output / "table_vectors.npy", mode="w+", dtype=np.float32,
                                           shape=(len(mapping), width))
    for start in range(0, len(mapping), chunk):
        all_vectors[start:start + chunk] = vectors[mapping[start:start + chunk]]
    all_vectors.flush()
    del all_vectors, vectors
    expand_seconds = perf_counter() - started
    names = read(output / "names.json")
    descriptions = {r["name"]: r["description"]
                    for r in read(retriever.get_dataset_paths(DATASET)["descriptions_path"])}
    started = perf_counter()
    desc_vectors = embedder.get_sentences_embeddings([descriptions[name] for name in names], as_tensor=False)
    if desc_vectors.shape != (len(names), width) or not np.isfinite(desc_vectors).all():
        raise ValueError("Invalid description embeddings")
    save_array(output / "description_vectors.npy", desc_vectors)
    result = {
        "unique_dense_texts": total, "embedding_dimensions": width, "encoding_s": state["encoding_s"],
        "expansion_s": expand_seconds, "description_encoding_s": perf_counter() - started,
    }
    save(completed, result)
    return result


def dense_table_scores(query_vectors, table_vectors, db, database_count, device):
    queries = util.normalize_embeddings(query_vectors)
    result = torch.full((len(queries), database_count), -torch.inf, dtype=queries.dtype, device=device)
    table_chunk = retriever.MEMORY_EFFICIENT_TABLE_BATCH_SIZE
    question_chunk = retriever.MEMORY_EFFICIENT_QUERY_BATCH_SIZE
    for start in range(0, len(table_vectors), table_chunk):
        stop = min(start + table_chunk, len(table_vectors))
        tables = util.normalize_embeddings(torch.from_numpy(np.array(table_vectors[start:stop])).to(device))
        indices = torch.from_numpy(np.array(db[start:stop], dtype=np.int64)).to(device)
        for begin in range(0, len(queries), question_chunk):
            end = min(begin + question_chunk, len(queries))
            sim = torch.mm(queries[begin:end], tables.T)
            result[begin:end].scatter_reduce_(1, indices.expand(end - begin, -1), sim,
                                             reduce="amax", include_self=True)
    if not torch.isfinite(result).all():
        raise ValueError("Missing or non-finite per-DB dense maxima")
    return result.cpu().numpy()


def normalize(matrix, sparse=False):
    matrix = np.asarray(matrix, dtype=np.float64)
    if sparse:
        upper = matrix.max(axis=1, keepdims=True)
        return np.divide(matrix, upper, out=np.zeros_like(matrix), where=upper > 0)
    shifted = matrix - matrix.min(axis=1, keepdims=True)
    span = shifted.max(axis=1, keepdims=True)
    return np.divide(shifted, span, out=np.zeros_like(shifted), where=span != 0)


def fuse(channels, weights=WEIGHTS):
    return weights[0] * channels[0] + weights[1] * channels[1] + weights[2] * channels[2]


def score(output, embedder, latency_count):
    names = np.asarray(read(output / "names.json"))
    index = sparse_index(output)
    table_vectors = load_array(output / "table_vectors.npy")
    desc_vectors = torch.from_numpy(np.array(load_array(output / "description_vectors.npy"))).to(embedder.device)
    workload = read(retriever.get_dataset_paths(DATASET)["questions_path"])
    reference = read(ARCHIVE)
    for i, (q, r) in enumerate(zip(workload, reference, strict=True)):
        if (q["question"], q["db_id"], retriever.sample_question_id(q, i)) != (
            r["question"], r["db_id"], r["question_id"]
        ):
            raise ValueError(f"Archive differs at question {i}")
    query_texts = [q["question"] for q in workload]
    started = perf_counter()
    if not (output / "dense_table_scores.npy").exists() or not (output / "description_scores.npy").exists():
        queries = embedder.get_sentences_embeddings([retriever.QUERY_INSTRUCTION + q for q in query_texts])
        descriptions = retriever.cosine_score_matrix(queries, desc_vectors, "description").numpy()
        save_array(output / "description_scores.npy", normalize(descriptions))
        print("Scoring dense table channel for all questions...", flush=True)
        tables = dense_table_scores(queries, table_vectors, index.db, len(names), embedder.device)
        save_array(output / "dense_table_scores.npy", normalize(tables))
    dense_time = perf_counter() - started
    sparse_path = output / "bm25_progress.json"
    sparse_scores = output / "bm25_scores.npy"
    if sparse_path.exists():
        state = read(sparse_path)
        sparse = load_array(sparse_scores, writable=True)
    else:
        state = {"completed": 0, "seconds": 0.0}
        sparse = np.lib.format.open_memmap(sparse_scores, mode="w+", dtype=np.float64,
                                          shape=(len(workload), len(names)))
    for i in range(state["completed"], len(workload)):
        started = perf_counter()
        sparse[i] = normalize(index.score(query_texts[i])[None, :], sparse=True)[0]
        state["seconds"] += perf_counter() - started
        if (i + 1) % 100 == 0 or i + 1 == len(workload):
            sparse.flush()
            state["completed"] = i + 1
            save(sparse_path, state)
            print(f"BM25 {i+1}/{len(workload)}; {state['seconds']:.1f} s", flush=True)
    del sparse
    if state["completed"] != len(workload):
        raise ValueError("Incomplete sparse scores")

    def run_one(question):
        query = embedder.get_sentences_embeddings([retriever.QUERY_INSTRUCTION + question])
        desc = normalize(retriever.cosine_score_matrix(query, desc_vectors, "description").numpy())
        dense = normalize(dense_table_scores(query, table_vectors, index.db, len(names), embedder.device))
        sparse = normalize(index.score(question)[None, :], sparse=True)
        return names[fuse((desc, dense, sparse)).argmax(axis=1)[0]]

    positions = random.Random(2027).sample(range(len(workload)), latency_count + 1)
    run_one(query_texts[positions[0]])
    trials = []
    for i in positions[1:]:
        torch.cuda.synchronize(embedder.device)
        started = perf_counter()
        prediction = run_one(query_texts[i])
        torch.cuda.synchronize(embedder.device)
        elapsed = perf_counter() - started
        trials.append({"row": i, "question_id": reference[i]["question_id"], "gold": reference[i]["db_id"],
                       "prediction": str(prediction), "archive_prediction": reference[i]["DB_result"], "seconds": elapsed})
        print(f"Full-catalog latency {len(trials)}/{latency_count}: {elapsed:.3f}s", flush=True)
    write_csv(output / "full_latency.csv", trials)
    times = [r["seconds"] for r in trials]
    active_index_files = (
        "names.json", "vocab.json", "bm25_indices.npy", "bm25_indptr.npy", "bm25_freqs.npy",
        "table_lengths.npy", "table_db.npy", "table_vectors.npy", "description_vectors.npy",
    )
    corpus, dense = read(output / "corpus.json"), read(output / "dense.json")
    stats = {
        "databases": len(names), "tables": len(table_vectors), "questions": len(workload),
        "timing_questions": len(trials), "median_latency_s": statistics.median(times),
        "p95_latency_s": statistics.quantiles(times, n=100, method="inclusive")[94],
        "latency_archive_agreement": sum(r["prediction"] == r["archive_prediction"] for r in trials),
        "full_index_bytes": sum((output / name).stat().st_size for name in active_index_files),
        "dense_payload_bytes": int(table_vectors.size * table_vectors.itemsize + desc_vectors.numel() * desc_vectors.element_size()),
        "index_files_bytes": {name: (output / name).stat().st_size for name in active_index_files},
        "index_build_s": corpus["corpus_build_s"] + dense["encoding_s"] + dense["expansion_s"] + dense["description_encoding_s"],
        "dense_scoring_s_this_session": dense_time, "bm25_scoring_s": state["seconds"],
        "source_scan_and_extraction_s": corpus["source_scan_and_extraction_s"],
    }
    save(output / "efficiency.json", stats)


def family(db):
    return db.rsplit("_", 1)[0]


def report(output):
    names = np.asarray(read(output / "names.json"))
    channels = [load_array(output / f"{key}_scores.npy") for key in CHANNELS]
    reference = read(ARCHIVE)
    gold = np.asarray([row["db_id"] for row in reference])
    archived = np.asarray([row["DB_result"] for row in reference])
    families = np.asarray([family(str(name)) for name in names])
    family_names, family_idx = np.unique(families, return_inverse=True)
    if not np.all(np.bincount(family_idx) == 3):
        raise ValueError("Expected three clones of each family")
    gold_family = np.asarray([family(str(name)) for name in gold])
    archived_family = np.asarray([family(str(name)) for name in archived])
    family_index = {name: i for i, name in enumerate(family_names)}
    gold_indices = np.asarray([family_index[name] for name in gold_family])
    starts = np.arange(0, len(names), 3)
    if not np.array_equal(family_idx, np.repeat(np.arange(len(family_names)), 3)):
        raise ValueError("Family grouping incompatible with sorted names")
    if sum(archived_family != gold_family) != 2401:
        raise ValueError("Unexpected archive error count")
    if any(c.shape != (len(reference), len(names)) or not np.isfinite(c).all() for c in channels):
        raise ValueError("Invalid score matrix")
    ablation_rows, error_rows, mismatch_rows, predictions = [], [], [], []
    config_predictions = {name: [] for name in CONFIGURATIONS}
    for i, row in enumerate(reference):
        values = [c[i] for c in channels]
        for name, weights in CONFIGURATIONS.items():
            combined = fuse(values, weights)
            config_predictions[name].append(str(names[combined.argmax()]))
        full = config_predictions["full_hybrid"][-1]
        record = {"question_id": row["question_id"], "gold": row["db_id"], "archive": row["DB_result"],
                  **{name: config_predictions[name][-1] for name in CONFIGURATIONS}}
        predictions.append(record)
        if full != row["DB_result"]:
            fused = fuse(values)
            ref_index = int(np.searchsorted(names, row["DB_result"]))
            new_index = int(np.searchsorted(names, full))
            mismatch_rows.append({**record, "family_changed": family(full) != archived_family[i],
                                  "fused_score_gap": float(fused[new_index] - fused[ref_index])})
        if archived_family[i] == gold_family[i]:
            continue
        details = {"question_id": row["question_id"], "gold_db": row["db_id"], "predicted_archive": row["DB_result"]}
        any_top1 = False
        for label, scores in zip((*CHANNELS, "fused"), (*values, fuse(values)), strict=True):
            maxima = np.maximum.reduceat(scores, starts)
            target_index = gold_indices[i]
            target_score = maxima[target_index]
            better = (maxima > target_score).sum()
            # Use the same lexical tie-breaker as DB retrieval, and retain tie-aware rank.
            rank = int(better + (maxima[:target_index] == target_score).sum() + 1)
            details[f"{label}_rank"] = rank
            details[f"{label}_best_tied_rank"] = int(better + 1)
            details[f"{label}_gold_score"] = float(target_score)
            details[f"{label}_top_family"] = str(family_names[maxima.argmax()])
            if label != "fused":
                any_top1 |= rank == 1
        details["any_channel_top1"] = int(any_top1)
        error_rows.append(details)

    for label, results in config_predictions.items():
        results = np.asarray(results)
        exact = int((results == gold).sum())
        hits = sum(family(str(candidate)) == target for candidate, target in zip(results, gold_family))
        ablation_rows.append({"configuration": label, "questions": len(gold), "correct": exact,
                              "accuracy": exact / len(gold), "family_correct": hits,
                              "family_accuracy": hits / len(gold), "clone_given_family": exact / hits if hits else None})
    write_csv(output / "channel_ablation.csv", ablation_rows)
    write_csv(output / "family_errors.csv", error_rows)
    write_csv(output / "predictions.csv", predictions)
    if mismatch_rows:
        write_csv(output / "archive_disagreements.csv", mismatch_rows)
    stats = {
        "questions": len(reference), "archive_family_errors": len(error_rows),
        "full_prediction_agreement": len(reference) - len(mismatch_rows),
        "family_changed_count": sum(r["family_changed"] for r in mismatch_rows),
        "max_disagreement_fused_gap": max((r["fused_score_gap"] for r in mismatch_rows), default=0.0),
        "gold_family_rank": {},
        "configurations": {name: list(weights) for name, weights in CONFIGURATIONS.items()},
        "any_channel_top1": sum(r["any_channel_top1"] for r in error_rows),
        "no_channel_top1": sum(not r["any_channel_top1"] for r in error_rows),
        "any_channel_top1_including_ties": sum(any(r[f"{k}_best_tied_rank"] == 1 for k in CHANNELS) for r in error_rows),
    }
    for label in (*CHANNELS, "fused"):
        ranks = [r[f"{label}_rank"] for r in error_rows]
        stats["gold_family_rank"][label] = {
            "mean": statistics.mean(ranks), "median": statistics.median(ranks),
            "top1": ranks.count(1), "top5": sum(r <= 5 for r in ranks), "top10": sum(r <= 10 for r in ranks),
            "top1_including_ties": sum(r[f"{label}_best_tied_rank"] == 1 for r in error_rows),
        }
    save(output / "family_audit.json", stats)
    print(json.dumps(stats, indent=2), flush=True)


def validate_small():
    """Compare every sparse score to the original rank_bm25 implementation."""
    for dataset in ("SPIDERdev1-ambiguous", "BIRDdev-ambiguous", "SPIDERtrain-ambiguous"):
        paths = retriever.get_dataset_paths(dataset)
        docs = read(paths["doc_path"])
        questions = read(paths["questions_path"])
        names = sorted(row["name"] for row in read(paths["descriptions_path"]))
        builder = CorpusBuilder(names)
        for doc in docs:
            builder.add(doc)
        index = ExactBM25(builder.vocab, np.asarray(builder.lengths), np.asarray(builder.db),
                           builder.posting_index(), len(names))
        original = retriever.build_bm25(docs)
        max_error = 0.0
        for q in questions:
            expected = retriever.get_bm25_db_scores(q["question"], docs, original, names)
            actual = index.score(q["question"])
            error = np.max(np.abs(actual - np.asarray([expected[name] for name in names])))
            max_error = max(max_error, float(error))
            np.testing.assert_allclose(actual, [expected[name] for name in names], rtol=1e-12, atol=1e-12)
        print(f"{dataset}: {len(questions)} questions verified, max raw BM25 error {max_error:g}", flush=True)


def compare_small(output):
    """Re-measure the earlier scalability curve with the full-catalog scoring path."""
    earlier = ROOT / "results" / "edbt2027" / "spidertrain_retrieval_2026-11-27"
    workload = read(earlier / "workload.json")
    docs = read(ROOT / workload["inputs"]["documents"]["path"])
    descriptions = read(ROOT / workload["inputs"]["descriptions"]["path"])
    samples = workload["samples"]
    embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, "cuda")
    results, details = [], []
    for size in (20, 50, 100, 140):
        names = sorted(workload["candidate_order"][:size])
        selected = set(names)
        builder = CorpusBuilder(names)
        for doc in docs:
            if doc["db"] in selected:
                builder.add(doc)
        index = ExactBM25(builder.vocab, np.asarray(builder.lengths), np.asarray(builder.db),
                           builder.posting_index(), len(names))
        vectors = embedder.get_sentences_embeddings(list(builder.text_ids), as_tensor=False)[np.asarray(builder.doc_text)]
        desc_by_id = {r["name"]: r["description"] for r in descriptions if r["name"] in selected}
        desc = embedder.get_sentences_embeddings([desc_by_id[name] for name in names])
        legacy = read(earlier / f"catalog_{size}.json")

        def score_one(question):
            query = embedder.get_sentences_embeddings([retriever.QUERY_INSTRUCTION + question])
            description = normalize(retriever.cosine_score_matrix(query, desc, "description").numpy())
            dense = normalize(dense_table_scores(query, vectors, index.db, len(names), embedder.device))
            sparse = normalize(index.score(question)[None, :], sparse=True)
            return names[fuse((description, dense, sparse)).argmax(axis=1)[0]]

        score_one(workload["warmup_questions"][0])
        timings, agreements = [], 0
        for q, expected in zip(samples, legacy["predictions"], strict=True):
            if q["question_id"] != expected["question_id"] or q["db_id"] != expected["db_id"]:
                raise ValueError(f"{size}: original scalability workload mismatch")
            torch.cuda.synchronize(embedder.device)
            started = perf_counter()
            db = score_one(q["question"])
            torch.cuda.synchronize(embedder.device)
            elapsed = perf_counter() - started
            timings.append(elapsed)
            agreements += db == expected["predicted_db_id"]
            details.append({"databases": size, "question_id": q["question_id"], "predicted": db,
                            "archive_prediction": expected["predicted_db_id"], "seconds": elapsed})
        results.append({"databases": size, "tables": len(vectors), "questions": len(samples),
                        "median_latency_s": statistics.median(timings),
                        "p95_latency_s": statistics.quantiles(timings, n=100, method="inclusive")[94],
                        "archive_agreement": agreements})
        print(results[-1], flush=True)
    write_csv(output / "comparable_spidertrain_latency.csv", results)
    write_csv(output / "comparable_spidertrain_predictions.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate-small", "compare-small", "prepare", "run", "report"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "edbt2027" / "sqale_full")
    parser.add_argument("--latency-questions", type=int, default=24)
    args = parser.parse_args()
    retriever.validate_hyperparameters()
    if args.stage == "validate-small":
        validate_small()
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.stage == "compare-small":
            compare_small(args.output_dir)
        elif args.stage == "report":
            report(args.output_dir)
        else:
            corpus = prepare(args.output_dir)
            if args.stage == "run":
                embedder = retriever.Embedder(retriever.EMBEDDING_MODEL_NAME, "cuda")
                if embedder.device.type != "cuda":
                    raise ValueError("Expected CUDA for the full-catalog measurement")
                dense_index(args.output_dir, corpus, embedder)
                score(args.output_dir, embedder, args.latency_questions)
                report(args.output_dir)
