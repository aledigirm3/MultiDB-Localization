import argparse
import json
import math
import os
import sys
import time
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from rank_bm25 import BM25Okapi
from sentence_transformers import util
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from catalog_io import iter_array
from embedder import Embedder
import paths
from ansi_colors import *
from data_manipulation import add_char4_tokens, normalize_and_stem_text


# Retrieval hyperparameters
EMBEDDING_MODEL_NAME = "BAAI/bge-large-en-v1.5"
EMBEDDING_DEVICE_NAME = "cuda"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

MAX_VALUES_PER_COLUMN = 5
TABLE_EMBEDDING_TABLES_PER_DB = 1
MEMORY_EFFICIENT_QUERY_BATCH_SIZE = 256
MEMORY_EFFICIENT_TABLE_BATCH_SIZE = 8192

BM25_K1 = 1.3
BM25_B = 1.0
BM25_TABLES_PER_DB = 2
BM25_USE_CHAR4 = True

DESCRIPTION_WEIGHT = 0.25
TABLE_WEIGHT = 0.50
BM25_WEIGHT = 0.25


def get_dataset_paths(dataset: str):
    src_dir = Path(__file__).resolve().parents[1]
    extractor_dir = Path(__file__).resolve().parent

    if dataset == "BIRDdev":
        dataset_dir = (src_dir / paths.DATASETS.BIRDdev.value).resolve()
        description_filename = "DB_descriptions/BIRDdev_DB_descriptions.json"
        result_filename = "BIRDdev_DB_extractor.json"
    elif dataset == "BIRDdev-ambiguous":
        dataset_dir = (src_dir / paths.DATASETS.BIRDdev_ambiguous.value).resolve()
        description_filename = "DB_descriptions/BIRDdev_DB_descriptions_ambiguous.json"
        result_filename = "BIRDdev_DB_extractor_ambiguous.json"
    elif dataset == "SPIDERdev1":
        dataset_dir = (src_dir / paths.DATASETS.SPIDERdev1.value).resolve()
        description_filename = "DB_descriptions/SPIDERdev1_DB_descriptions.json"
        result_filename = "SPIDERdev1_DB_extractor.json"
    elif dataset == "SPIDERdev1-ambiguous":
        dataset_dir = (src_dir / paths.DATASETS.SPIDERdev1_ambiguous.value).resolve()
        description_filename = "DB_descriptions/SPIDERdev1_DB_descriptions_ambiguous.json"
        result_filename = "SPIDERdev1_DB_extractor_ambiguous.json"
    elif dataset == "BIRDtrain":
        dataset_dir = (src_dir / paths.DATASETS.BIRDtrain.value).resolve()
        description_filename = "DB_descriptions/BIRDtrain_DB_descriptions.json"
        result_filename = "BIRDtrain_DB_extractor.json"
    elif dataset == "BIRDtrain-ambiguous":
        dataset_dir = (src_dir / paths.DATASETS.BIRDtrain_ambiguous.value).resolve()
        description_filename = "DB_descriptions/BIRDtrain_DB_descriptions_ambiguous.json"
        result_filename = "BIRDtrain_DB_extractor_ambiguous.json"
    elif dataset == "BEAVER":
            dataset_dir = (src_dir / paths.DATASETS.BEAVER.value).resolve()
            description_filename = "DB_descriptions/BEAVER_DB_descriptions.json"
            result_filename = "BEAVER_DB_extractor.json"
    elif dataset == "BEAVER-ambiguous":
            dataset_dir = (src_dir / paths.DATASETS.BEAVER_ambiguous.value).resolve()
            description_filename = "DB_descriptions/BEAVER_DB_descriptions_ambiguous.json"
            result_filename = "BEAVER_DB_extractor_ambiguous.json"
    elif dataset == "ARCHER":
            dataset_dir = (src_dir / paths.DATASETS.ARCHER.value).resolve()
            description_filename = "DB_descriptions/ARCHER_DB_descriptions.json"
            result_filename = "ARCHER_DB_extractor.json"
    elif dataset == "ARCHER-ambiguous":
            dataset_dir = (src_dir / paths.DATASETS.ARCHER_ambiguous.value).resolve()
            description_filename = "DB_descriptions/ARCHER_DB_descriptions_ambiguous.json"
            result_filename = "ARCHER_DB_extractor_ambiguous.json"
    elif dataset == "SPIDERtrain":
            dataset_dir = (src_dir / paths.DATASETS.SPIDERtrain.value).resolve()
            description_filename = "DB_descriptions/SPIDERtrain_DB_descriptions.json"
            result_filename = "SPIDERtrain_DB_extractor.json"
    elif dataset == "SPIDERtrain-ambiguous":
            dataset_dir = (src_dir / paths.DATASETS.SPIDERtrain_ambiguous.value).resolve()
            description_filename = "DB_descriptions/SPIDERtrain_DB_descriptions_ambiguous.json"
            result_filename = "SPIDERtrain_DB_extractor_ambiguous.json"
    elif dataset == "SQALE3-ambiguous":
            dataset_dir = (src_dir / paths.DATASETS.SQALE3_ambiguous.value).resolve()
            description_filename = "DB_descriptions/SQALE3_DB_descriptions_ambiguous.json"
            result_filename = "SQALE3_DB_extractor_ambiguous.json"
    else:
        raise ValueError(f"Dataset not found: {dataset}")

    results_folder = (src_dir / paths.RESULTS.DB_RETRIEVAL.value).resolve()
    doc_filename = "doc.json"

    return {
        "questions_path": dataset_dir / "dev.json",
        "doc_path": dataset_dir / doc_filename,
        "descriptions_path": extractor_dir / description_filename,
        "results_folder": results_folder,
        "result_file_path": results_folder / result_filename,
    }


def build_bm25(table_docs: list):
    tokenized_corpus = []
    for table_doc in table_docs:
        tokens = table_doc.get("bm25_text", "").split()
        if not BM25_USE_CHAR4:
            tokens = [
                token
                for token in tokens
                if not token.startswith("char4:")
            ]
        tokenized_corpus.append(tokens)

    return BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)


def get_bm25_db_scores(
    question: str,
    table_docs: list,
    bm25: BM25Okapi,
    database_names: list,
    *,
    keep_digit_tokens: bool = False,
):
    normalized_question = normalize_and_stem_text(question, keep_digit_tokens=keep_digit_tokens)
    query_tokens = (
        add_char4_tokens(normalized_question).split()
        if BM25_USE_CHAR4
        else normalized_question.split()
    )
    scores = bm25.get_scores(query_tokens)
    db_table_scores = defaultdict(list)

    for index, table_doc in enumerate(table_docs):
        db_name = table_doc.get("db")
        score = float(scores[index])
        if not math.isfinite(score):
            if bm25.doc_len[index] == 0:
                score = 0.0
            else:
                raise ValueError(
                    f"BM25 produced a non-finite score for table index {index}."
                )
        score = max(0.0, score)
        db_table_scores[db_name].append(score)

    db_scores = {}
    for db_name in database_names:
        table_scores = sorted(db_table_scores.get(db_name, []), reverse=True)
        best_scores = table_scores[:BM25_TABLES_PER_DB]
        db_scores[db_name] = (
            sum(best_scores) / len(best_scores)
            if best_scores
            else 0.0
        )

    return db_scores


def build_description_embeddings(embedder: Embedder, descriptions: list):
    description_texts = [
        description["description"]
        for description in descriptions
    ]
    return embedder.get_sentences_embeddings(description_texts)


def build_table_text(table_doc: dict) -> str:
    table_text = (
        f"Table {table_doc['table']}. "
        f"Columns: {', '.join(table_doc.get('columns', []))}."
    )

    joinable_tables = table_doc.get("joinable_tables", [])
    if joinable_tables:
        table_text += f" Related tables: {', '.join(joinable_tables)}."

    value_parts = []
    for column, values in table_doc.get("top_values", {}).items():
        if not isinstance(values, list):
            values = [values]

        selected_values = [
            str(value)
            for value in values[:MAX_VALUES_PER_COLUMN]
            if value is not None
        ]
        if selected_values:
            value_parts.append(f"{column}: {', '.join(selected_values)}")

    if value_parts:
        table_text += f" Example values: {'; '.join(value_parts)}."

    return table_text


def build_table_embeddings(
    embedder: Embedder,
    table_docs: list,
    as_tensor: bool = True,
):
    table_texts = [
        build_table_text(table_doc)
        for table_doc in table_docs
    ]
    return embedder.get_sentences_embeddings(table_texts, as_tensor=as_tensor)


def build_table_indices_by_db(table_docs: list) -> dict:
    table_indices_by_db = defaultdict(list)
    for index, table_doc in enumerate(table_docs):
        table_indices_by_db[table_doc["db"]].append(index)
    return table_indices_by_db


def aggregate_table_embedding_scores(
    table_similarity_matrix,
    table_indices_by_db: dict,
    database_names: list,
):
    aggregated_scores = table_similarity_matrix.new_empty(
        (table_similarity_matrix.shape[0], len(database_names))
    )

    for db_index, db_name in enumerate(database_names):
        table_indices = table_indices_by_db[db_name]

        table_count = min(
            TABLE_EMBEDDING_TABLES_PER_DB,
            len(table_indices),
        )
        best_scores = table_similarity_matrix[:, table_indices].topk(
            table_count,
            dim=1,
        ).values
        aggregated_scores[:, db_index] = best_scores.mean(dim=1)

    return aggregated_scores


def aggregate_table_embedding_scores_memory_efficient(
    query_embeddings,
    table_embeddings,
    table_docs: list,
    database_names: list,
    *,
    table_db_ids=None,
    text_ids=None,
):
    """Compute the same per-DB table maximum without the full similarity matrix."""
    if TABLE_EMBEDDING_TABLES_PER_DB != 1:
        raise ValueError(
            "Memory-efficient table scoring requires "
            "TABLE_EMBEDDING_TABLES_PER_DB = 1."
        )

    if table_db_ids is None:
        database_indices = {
            database_name: index
            for index, database_name in enumerate(database_names)
        }
        try:
            table_database_indices = torch.tensor([
                database_indices[table_doc["db"]]
                for table_doc in table_docs
            ], dtype=torch.long)
        except KeyError as error:
            raise ValueError(
                f"Table document references an unknown database: {error.args[0]}"
            ) from error
    else:
        table_database_indices = torch.as_tensor(table_db_ids, dtype=torch.long)

    database_table_counts = torch.bincount(
        table_database_indices,
        minlength=len(database_names),
    )
    if (database_table_counts == 0).any():
        missing_database = database_names[
            int((database_table_counts == 0).nonzero()[0])
        ]
        raise ValueError(
            f"No table documents found for database: {missing_database}"
        )

    if not isinstance(query_embeddings, torch.Tensor):
        query_embeddings = torch.as_tensor(query_embeddings)
    device = query_embeddings.device
    normalized_queries = util.normalize_embeddings(query_embeddings)
    aggregated_scores = torch.full(
        (len(query_embeddings), len(database_names)),
        -torch.inf,
        dtype=normalized_queries.dtype,
        device=device,
    )
    all_finite = torch.tensor(True, device=device)

    for table_start in range(
        0,
        len(table_database_indices),
        MEMORY_EFFICIENT_TABLE_BATCH_SIZE,
    ):
        table_end = min(
            table_start + MEMORY_EFFICIENT_TABLE_BATCH_SIZE,
            len(table_database_indices),
        )
        rows = slice(table_start, table_end)
        if text_ids is not None:
            rows = text_ids[rows]
        table_batch = torch.as_tensor(
            table_embeddings[rows],
            device=device,
        )
        normalized_tables = util.normalize_embeddings(table_batch)
        database_batch = table_database_indices[table_start:table_end].to(device)

        for query_start in range(
            0,
            len(query_embeddings),
            MEMORY_EFFICIENT_QUERY_BATCH_SIZE,
        ):
            query_end = min(
                query_start + MEMORY_EFFICIENT_QUERY_BATCH_SIZE,
                len(query_embeddings),
            )
            similarities = torch.mm(
                normalized_queries[query_start:query_end],
                normalized_tables.transpose(0, 1),
            )
            all_finite &= torch.isfinite(similarities).all()
            aggregated_scores[query_start:query_end].scatter_reduce_(
                1,
                database_batch.expand(query_end - query_start, -1),
                similarities,
                reduce="amax",
                include_self=True,
            )

    if not bool(all_finite):
        raise ValueError("Table similarities contain non-finite values.")

    return aggregated_scores.cpu()


def min_max_normalize(scores: dict) -> dict:
    minimum = min(scores.values())
    maximum = max(scores.values())

    if maximum == minimum:
        return {name: 0.0 for name in scores}

    return {
        name: (score - minimum) / (maximum - minimum)
        for name, score in scores.items()
    }


def normalize_bm25_scores(scores: dict) -> dict:
    maximum = max(scores.values())
    if maximum <= 0:
        return {name: 0.0 for name in scores}

    return {
        name: score / maximum
        for name, score in scores.items()
    }


def cosine_score_matrix(query_embeddings, catalog_embeddings, channel):
    scores = util.cos_sim(query_embeddings, catalog_embeddings).cpu()
    if not torch.isfinite(scores).all():
        raise ValueError(f"{channel} similarities contain non-finite values.")
    return scores


def normalize_database_scores(description_scores, table_scores, bm25_scores):
    return (
        min_max_normalize(description_scores),
        min_max_normalize(table_scores),
        normalize_bm25_scores(bm25_scores),
    )


def select_database(database_names, description_scores, table_scores, bm25_scores):
    def ranking_key(name):
        score = (
            DESCRIPTION_WEIGHT * description_scores[name]
            + TABLE_WEIGHT * table_scores[name]
            + BM25_WEIGHT * bm25_scores[name]
        )
        return -score, name

    return min(database_names, key=ranking_key)


def validate_hyperparameters():
    if MAX_VALUES_PER_COLUMN < 0:
        raise ValueError("MAX_VALUES_PER_COLUMN must be at least 0.")
    if TABLE_EMBEDDING_TABLES_PER_DB < 1:
        raise ValueError("TABLE_EMBEDDING_TABLES_PER_DB must be at least 1.")
    if BM25_TABLES_PER_DB < 1:
        raise ValueError("BM25_TABLES_PER_DB must be at least 1.")
    if BM25_K1 <= 0:
        raise ValueError("BM25_K1 must be greater than 0.")
    if not 0 <= BM25_B <= 1:
        raise ValueError("BM25_B must be between 0 and 1.")

    weights = [DESCRIPTION_WEIGHT, TABLE_WEIGHT, BM25_WEIGHT]
    if any(weight < 0 for weight in weights):
        raise ValueError("Retrieval weights cannot be negative.")
    if not math.isclose(sum(weights), 1.0):
        raise ValueError("Retrieval weights must sum to 1.0.")


def sample_sql(sample: dict) -> str:
    if "SQL" in sample:
        return sample["SQL"]

    return sample["query"]


def sample_question_id(sample: dict, fallback_question_id: int) -> int:
    return sample.get("question_id", fallback_question_id)


@dataclass
class Catalog:
    names: list
    documents: list | None
    bm25: object
    table_indices: dict | None
    descriptions: torch.Tensor
    tables: torch.Tensor | np.ndarray
    text_ids: np.ndarray | None = None


class CorpusBuilder:
    """Keep compact posting arrays and exact-string deduplicated dense text."""

    def __init__(self, names):
        if len(set(names)) != len(names):
            raise ValueError("Duplicate database names in descriptions.")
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
        if doc["db"] not in self.names:
            raise ValueError(f"Unknown database in table documents: {doc['db']}")
        self.db.append(self.names[doc["db"]])
        tokens = doc.get("bm25_text", "").split()
        if not BM25_USE_CHAR4:
            tokens = [token for token in tokens if not token.startswith("char4:")]
        self.lengths.append(len(tokens))
        frequencies = Counter(tokens)
        for token, count in frequencies.items():
            idx = self.vocab.setdefault(token, len(self.vocab))
            self.ids.append(idx)
            self.freqs.append(count)
        self.ptr.append(len(self.ids))
        text = build_table_text(doc)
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
        self.divisor = np.minimum(self.counts, BM25_TABLES_PER_DB)
        self.norm = BM25_K1 * (1 - BM25_B + BM25_B * lengths / lengths.mean())
        # Match rank_bm25's insertion-order summation and negative-IDF floor.
        n = len(db)
        dfs = np.diff(postings.indptr)
        idf = [math.log(n - int(df) + .5) - math.log(int(df) + .5) for df in dfs]
        epsilon = 0.25 * sum(idf) / len(idf)
        self.idf = np.asarray([value if value >= 0 else epsilon for value in idf], dtype=np.float64)

    def table_scores(self, query):
        normalized = normalize_and_stem_text(query)
        words = (add_char4_tokens(normalized).split() if BM25_USE_CHAR4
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
                count * (BM25_K1 + 1) / (count + self.norm[rows])
            )
        return np.maximum(scores, 0)

    def score(self, query):
        ordered = self.table_scores(query)[self.order]
        best = np.maximum.reduceat(ordered, self.starts)
        if BM25_TABLES_PER_DB != 2:
            raise ValueError("Optimized BM25 requires top-two sparse aggregation")
        first = np.minimum.reduceat(
            np.where(ordered == best[self.sorted_db], self.positions, len(ordered)), self.starts
        )
        ordered[first] = 0
        return (best + np.maximum.reduceat(ordered, self.starts)) / self.divisor


def build_optimized(embedder, documents, descriptions, memory_efficient=False):
    names = [row["name"] for row in descriptions]
    builder = CorpusBuilder(names)
    for doc in documents:
        builder.add(doc)
    if not builder.db:
        raise ValueError("The table document file is empty.")
    sparse = ExactBM25(
        builder.vocab, np.asarray(builder.lengths), np.asarray(builder.db),
        builder.posting_index(), len(names),
    )
    texts = list(builder.text_ids)
    mapping = np.asarray(builder.doc_text)
    del builder  # Free the posting buffers before encoding large catalogs.
    description_vectors = build_description_embeddings(embedder, descriptions)
    if memory_efficient:
        # Keep only distinct vectors on the CPU and expand one table batch at a time.
        unique = embedder.get_sentences_embeddings(texts, as_tensor=False)
        return Catalog(names, None, sparse, None, description_vectors, unique, mapping), len(texts)
    unique = embedder.get_sentences_embeddings(texts)
    table_vectors = unique[torch.as_tensor(mapping, dtype=torch.long, device=embedder.device)]
    catalog = Catalog(names, documents, sparse, build_table_indices_by_db(documents),
                      description_vectors, table_vectors)
    return catalog, len(texts)


def optimized_sparse(question, catalog):
    return dict(zip(catalog.names, catalog.bm25.score(question).tolist(), strict=True))


def iter_optimized(embedder, catalog, questions):
    """Yield the predicted ID and three normalized channels one question at a time."""
    vectors = embedder.get_sentences_embeddings([QUERY_INSTRUCTION + q for q in questions])
    descriptions = cosine_score_matrix(vectors, catalog.descriptions, "Description")
    if catalog.text_ids is not None:
        tables = aggregate_table_embedding_scores_memory_efficient(
            vectors, catalog.tables, None, catalog.names,
            table_db_ids=catalog.bm25.db, text_ids=catalog.text_ids,
        )
    else:
        tables = aggregate_table_embedding_scores(
            cosine_score_matrix(vectors, catalog.tables, "Table"),
            catalog.table_indices, catalog.names,
        )
    for question, desc, dense in zip(questions, descriptions, tables, strict=True):
        channels = normalize_database_scores(
            dict(zip(catalog.names, desc.tolist(), strict=True)),
            dict(zip(catalog.names, dense.tolist(), strict=True)),
            optimized_sparse(question, catalog),
        )
        yield select_database(catalog.names, *channels), channels


def score_optimized(embedder, catalog, questions):
    return list(iter_optimized(embedder, catalog, questions))


def original_predictions(embedder, table_docs, descriptions, data, database_names, memory_efficient):
    bm25 = build_bm25(table_docs)
    description_embeddings = build_description_embeddings(embedder, descriptions)
    table_embeddings = build_table_embeddings(
        embedder,
        table_docs,
        as_tensor=not memory_efficient,
    )

    query_embeddings = embedder.get_sentences_embeddings([
        QUERY_INSTRUCTION + sample["question"]
        for sample in data
    ])
    description_similarity_matrix = cosine_score_matrix(
        query_embeddings, description_embeddings, "Description"
    )

    if memory_efficient:
        table_db_score_matrix = aggregate_table_embedding_scores_memory_efficient(
            query_embeddings,
            table_embeddings,
            table_docs,
            database_names,
        )
    else:
        table_similarity_matrix = cosine_score_matrix(
            query_embeddings, table_embeddings, "Table"
        )

        table_indices_by_db = build_table_indices_by_db(table_docs)
        table_db_score_matrix = aggregate_table_embedding_scores(
            table_similarity_matrix,
            table_indices_by_db,
            database_names,
        )

    for question_id, sample in enumerate(data):
        description_scores = dict(zip(
            database_names,
            description_similarity_matrix[question_id].tolist(),
        ))
        table_scores = dict(zip(
            database_names,
            table_db_score_matrix[question_id].tolist(),
        ))
        bm25_scores = get_bm25_db_scores(
            sample["question"],
            table_docs,
            bm25,
            database_names,
        )

        normalized_scores = normalize_database_scores(
            description_scores, table_scores, bm25_scores
        )
        yield select_database(database_names, *normalized_scores)


def extract_DB(
    embedder: Embedder,
    dataset: str,
    memory_efficient: bool | None = None,
    *,
    optimized: bool = True,
    check_archive: bool = False,
):
    """Retrieve databases, optionally streaming table similarities in batches."""
    validate_hyperparameters()
    dataset_paths = get_dataset_paths(dataset)

    if memory_efficient is None:
        memory_efficient = dataset == "SQALE3-ambiguous"
    # Custom sparse top-k configurations use the general reference implementation.
    if BM25_TABLES_PER_DB != 2:
        optimized = False
    if optimized and memory_efficient:
        table_docs = iter_array(dataset_paths["doc_path"])
    else:
        with open(dataset_paths["doc_path"], "r", encoding="utf-8") as f:
            table_docs = json.load(f)

    with open(dataset_paths["descriptions_path"], "r", encoding="utf-8") as f:
        descriptions = json.load(f)

    with open(dataset_paths["questions_path"], "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        return finish_retrieval(dataset_paths, [], check_archive)

    if not table_docs:
        raise ValueError("The table document file is empty.")
    if not descriptions:
        raise ValueError("The database description file is empty.")

    if memory_efficient and TABLE_EMBEDDING_TABLES_PER_DB != 1:
        raise ValueError(
            "memory_efficient=True requires "
            "TABLE_EMBEDDING_TABLES_PER_DB = 1."
        )

    if optimized:
        catalog, _ = build_optimized(embedder, table_docs, descriptions, memory_efficient)
        questions = [sample["question"] for sample in data]
        predictions = (name for name, _ in iter_optimized(embedder, catalog, questions))
    else:
        database_names = [row["name"] for row in descriptions]
        predictions = original_predictions(
            embedder, table_docs, descriptions, data, database_names, memory_efficient
        )

    result_list = []
    for question_id, (sample, db_result) in enumerate(zip(data, predictions, strict=True)):
        item = {
            "question_id": sample_question_id(sample, question_id),
            "db_id": sample["db_id"],
            "question": sample["question"],
            "SQL": sample_sql(sample),
            "DB_result": db_result,
        }

        result_list.append(item)

    finish_retrieval(dataset_paths, result_list, check_archive)


def finish_retrieval(dataset_paths, result_list, check_archive):
    if check_archive:
        root = Path(__file__).resolve().parents[2]
        reference = (root / "results_DB_retrieval_tune_BIRDtrain" / "DB_retrieval"
                     / dataset_paths["result_file_path"].name)
        with reference.open(encoding="utf-8-sig") as file:
            expected = json.load(file)
        if len(expected) != len(result_list):
            raise ValueError(f"{reference.name}: expected {len(expected)} records, got {len(result_list)}")
        for index, (row, archived) in enumerate(zip(result_list, expected, strict=True)):
            if row != archived:
                raise ValueError(f"{reference.name}: record {index} differs from the archive")
        print(f"{reference.name}: {len(expected)} matching records")
        return

    os.makedirs(dataset_paths["results_folder"], exist_ok=True)
    with open(dataset_paths["result_file_path"], "w", encoding="utf-8") as f:
        json.dump(result_list, f, ensure_ascii=False, indent=4)

    print(f"{GREEN}JSON file saved at {dataset_paths['result_file_path']}{RESET}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Hybrid-DB database localization.")
    parser.add_argument("--dataset", default="SQALE3-ambiguous", help="Catalog ID, e.g. SPIDERdev1")
    parser.add_argument("--check-archive", action="store_true",
                        help="Check all records against the paper archive without writing predictions")
    parser.add_argument("--original", action="store_true", help="Use the original rank_bm25 implementation")
    parser.add_argument("--memory-efficient", action="store_true", default=None,
                        help="Stream table similarities in batches (automatic on SQaLE3)")
    args = parser.parse_args()
    get_dataset_paths(args.dataset)
    start = time.perf_counter()
    embedder = Embedder(EMBEDDING_MODEL_NAME, EMBEDDING_DEVICE_NAME)
    extract_DB(embedder, args.dataset, memory_efficient=args.memory_efficient,
               optimized=not args.original, check_archive=args.check_archive)
    print(f"Time: {time.perf_counter() - start:.2f}s")
