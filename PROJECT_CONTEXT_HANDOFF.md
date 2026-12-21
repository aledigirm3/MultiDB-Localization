# NLQ-Tables: technical and experimental reference

This document specifies the implementation and the experimental protocol used
in NLQ-Tables. It complements the concise [README](README.md) with the details
needed to inspect, reproduce, and interpret the reported results. Statements in
this document are based on the current code and archived artifacts; `src/`
remains the authoritative source for executable behavior.

## 1. Scope

NLQ-Tables studies schema reduction before SQL generation in settings where a
question may refer to one of many databases. The pipeline predicts:

```text
question + database catalog
  -> DB_result   : one database
  -> TAB_result  : a subset of its tables
  -> ATT_result  : a subset of columns from those tables
```

The original paper pipeline ends at schema selection. The EDBT revision adds
an independently evaluated SQL-generation experiment in
[`analysis/edbt2027/downstream`](analysis/edbt2027/downstream/README.md).
Gold SQL is used only for benchmark construction and evaluation; it is not an
input to the retrievers.
Likewise, benchmark `evidence` fields are not used at inference time.

The central research question is whether combining database-level semantics,
table-level semantics, and cell-value evidence improves database selection,
especially when candidate databases have the same schema but different data.

## 2. Data model and repository organization

### 2.1 Benchmark layout

Every benchmark consumed by the main retriever follows this contract:

```text
datasets/<benchmark>/
  dev.json
  dev_tables.json
  doc.json
  dev_databases/<db_id>/<db_id>.sqlite
```

`dev.json` contains at least a gold `db_id`, a natural-language `question`, and
gold SQL under `SQL` or `query`. Existing `question_id` values are preserved;
otherwise the zero-based sample position is used.

`dev_tables.json` follows the eight-field Spider/BIRD representation:

- `table_names` and `column_names` are semantic identifiers;
- `table_names_original` and `column_names_original` are physical identifiers;
- column entries are aligned pairs of table index and column name, preceded by
  the wildcard `[-1, "*"]`;
- `column_types`, `primary_keys`, and `foreign_keys` describe the schema.

`doc.json` contains one record per table. Its fields are `table_id`, `db`,
`table`, `columns`, `schema_sql`, `joinable_tables`, `top_values`, and
`bm25_text`.

### 2.2 Main components

| Component | Responsibility |
|---|---|
| [src/data_manipulation.py](src/data_manipulation.py) | Schema mappings, SQL analysis, table documents, and ambiguous benchmarks |
| [src/generate_dev_tables.py](src/generate_dev_tables.py) | Deterministic schema extraction from SQLite |
| [src/DB_retrieval/DB_extractor.py](src/DB_retrieval/DB_extractor.py) | Hybrid database retriever |
| [src/DB_retrieval/tune_DB_retrieval.py](src/DB_retrieval/tune_DB_retrieval.py) | Hyperparameter search on BIRD train |
| [src/DB_retrieval/DB_extractor_ablation.py](src/DB_retrieval/DB_extractor_ablation.py) | Fixed-score ablation study |
| [src/DB_retrieval/generate_DB_descriptions.py](src/DB_retrieval/generate_DB_descriptions.py) | Offline database-description generation |
| [src/schema_linking/tables_extraction/](src/schema_linking/tables_extraction/) | Table-description generation, extraction, and evaluation |
| [src/schema_linking/attributes_extraction/](src/schema_linking/attributes_extraction/) | Attribute extraction and evaluation |
| [src/beaver_build.py](src/beaver_build.py) | BEAVER conversion |
| [src/sqale3_build.py](src/sqale3_build.py) | SQaLe3 conversion and execution validation |
| [src_DB_retrieval_baseline/](src_DB_retrieval_baseline/) | Direct LLM database-selection baseline |

## 3. Benchmark preparation

### 3.1 Schema extraction

`generate_dev_tables.py` reads SQLite metadata in read-only mode. It preserves
physical identifiers verbatim and creates readable identifiers by replacing
underscores with spaces. Database identifiers are sorted; table and column
order follows SQLite metadata. Composite primary keys remain grouped, and
foreign keys are resolved case-insensitively for ASCII identifiers. Internal
and shadow tables are excluded.

An unresolved foreign-key constraint fails by default. The SQaLe3 builder uses
the explicit `skip_unresolved_foreign_keys=True` mode: the complete invalid
constraint is omitted, valid constraints are retained, and deterministic counts
are printed. No relationship is inferred from data values.

### 3.2 Table documents

`create_benchmark_doc()` combines `dev_tables.json` with the corresponding
SQLite databases. For each table it records:

- the semantic table and column names;
- the compact SQLite `CREATE TABLE` statement;
- direct, symmetric table neighbors induced by declared foreign keys;
- up to 50 frequent values from eligible columns.

A column contributes values only if it is non-empty, is not entirely unique,
and its distinct/non-null ratio is at most 0.50. Values are ordered by decreasing
frequency with a deterministic textual tie-break.

`add_bm25_text_to_benchmark_doc()` builds the lexical document from the table
name, columns, joinable tables, and string-valued examples. Example values are
inserted twice to increase their lexical contribution. Text is lowercased,
Unicode accents are removed, punctuation and underscores become separators,
tokens containing digits are removed, and English Snowball stemming is applied.
Character 4-grams are then added for tokens of length at least four.

The SQLite DDL is retained for the direct LLM baseline but is not part of the
main hybrid retriever's BM25 or dense-table text.

### 3.3 Database and table descriptions

Database descriptions are generated offline from the complete list of tables
and columns. The prompt requests a concise semantic summary that explicitly
mentions the database and every table while retaining only informative
attributes. The output is stored as a list of objects with `name` and
`description`.

For ambiguous datasets, the three clones have identical schemas. The SQaLe3
description generator validates complete `_1`/`_2`/`_3` groups and schema
identity, queries the LLM only for clone `_1`, and deterministically replicates
the description to `_2` and `_3` after replacing the database identifier. It
uses an atomic checkpoint after every valid description and retries a failed LLM
response up to three times.

Table descriptions are generated per database. Their parser requires exactly
the expected outer database key, exactly the expected set of table keys, and a
non-empty description for every table. Invalid responses are retried up to
three times. The prompt requires every column name to appear in its table
description, although semantic fidelity remains an LLM-generated property.

### 3.4 BEAVER conversion and evaluation subset

`beaver_build.py` downloads the published query Parquet files and three MySQL
dumps (`dw`, `neutron`, and `nova`), converts the dumps to SQLite, and creates
`dev.json` and `dev_tables.json`. Identifiers are uppercased to match the gold
SQL. Primary keys are created in SQLite; foreign-key pairs are retained in
`dev_tables.json` but are not emitted in the SQLite DDL. Consequently, direct
join metadata is only as complete as the source annotations; `dw` contains no
foreign-key pairs in the generated schema.

The reported experiments use 3,693 questions: all `neutron` and `nova`
questions plus a reduced `dw` portion. The 4,285 `dw` questions with IDs 1619
through 5903 were excluded to reduce the source benchmark's database imbalance.
Every BEAVER accuracy in this document therefore refers to this fixed subset,
not to the original 7,978-question collection.

### 3.5 SQaLe3 conversion

`sqale3_build.py` downloads pinned revisions of `cwolff/queries_new3` and
`cwolff/schemas_new3`. With `VERIFIED_ONLY=True`, it keeps rows satisfying both
`execution_match == 1` and `pair_verified is True`.

The source `Full schema` DDL is authoritative. `Schema content` is mapped only
to columns created by that DDL using conservative case-, quote-, separator-,
and multi-word fallbacks. Unknown fields are ignored rather than materialized as
new columns. Structured values and rows that cannot be inserted are skipped and
counted.

Every retained SQL query is executed on the materialized SQLite database and
compared with its supplied result. Top-level `ORDER BY` queries preserve row
order; other results are compared as multisets. The source's 50-row truncation
is handled as a subset comparison, and floating-point values use a fixed
tolerance. Mismatches, SQLite errors, and five-second timeouts are removed.
Unused databases are then deleted and `dev_tables.json` is regenerated from the
final SQLite files. This produces 60,816 validated questions over 6,318
databases.

### 3.6 Local benchmark sizes

Candidate databases are all schemas ranked by the retriever; used databases are
those appearing as gold labels in `dev.json`.

| Base dataset | Questions | Candidate DBs | Tables | Role |
|---|---:|---:|---:|---|
| BIRD dev | 1,534 | 11 | 75 | Evaluation |
| Spider dev 1.0 | 1,034 | 20 | 81 | Evaluation |
| BIRD train | 9,428 | 69 | 522 | Hyperparameter selection |
| Spider train | 7,000 | 140 | 737 | Large-catalog evaluation |
| ARCHER | 518 | 10 | 66 | Evaluation |
| BEAVER subset | 3,693 | 3 | 381 | Large-schema evaluation |
| SQaLe3 | 60,816 | 6,318 | 747,523 | Source for ambiguous construction |

| Ambiguous dataset | Questions | Candidate clones | Used clones | Tables | `_1` / `_2` / `_3` questions |
|---|---:|---:|---:|---:|---:|
| BIRD dev | 126 | 27 | 25 | 183 | 33 / 34 / 59 |
| Spider dev 1.0 | 34 | 12 | 7 | 48 | 10 / 12 / 12 |
| Spider train | 151 | 108 | 51 | 822 | 55 / 50 / 46 |
| ARCHER | 28 | 18 | 10 | 108 | 10 / 12 / 6 |
| BEAVER | 499 | 9 | 6 | 1,143 | 151 / 180 / 168 |
| SQaLe3 | 4,281 | 10,938 | 3,918 | 1,288,407 | 1,460 / 1,423 / 1,398 |

Candidate clones with no retained question remain in the retrieval catalog.
This preserves the intended distractor set rather than turning database
retrieval into classification over gold-used labels only.

## 4. Controlled ambiguous benchmarks

The ambiguous construction isolates content-aware database selection. Every
eligible source database is replaced by three databases with the same schema
and different rows.

### 4.1 Split-column selection

A physical column is eligible when:

- it has more than one distinct non-null value;
- `distinct values / table rows < 0.30`;
- at least three normalized values contain four or more non-space characters;
- at least one usable value is mentioned in a question for that database;
- the gold SQL references the column through `=` or `IN` with a value that
  actually occurs in the column after normalization.

Values use the same lowercasing, accent removal, punctuation removal, digit-token
filtering, and English Snowball stemming used by the lexical retriever. Candidate
columns are ranked by: number of gold queries that reference them, total SQL
value mentions, lower raw cardinality, and deterministic table/column order.

The primary split value is the value most frequently mentioned in gold SQL. The
secondary value is the next SQL-mentioned value or, if absent, the most frequent
different database value. All other rows form the remaining group.

### 4.2 Clone construction and rotation

One clone keeps primary-value rows, one keeps secondary-value rows, and one
keeps all remaining rows. Source databases are sorted by `db_id`; for successive
eligible databases, the three logical groups are cyclically assigned to suffixes
`_1`, `_2`, and `_3` with offsets 0, 1, and 2. Rotation changes only the suffix
assigned to a group, not the rows in that group. It prevents the most frequent
value from being systematically labeled `_1`.

Rows are identified by the first unshadowed SQLite row identifier (`rowid`,
`_rowid_`, or `oid`). If none exists, ordered primary-key columns are used. This
also supports schemas containing a real column named `rowid` and `WITHOUT
ROWID` tables without changing the filtering semantics.

When parent rows are removed, child rows that reference unavailable parents are
removed recursively according to `dev_tables.json`. The original schema is not
altered. Clone statistics and `PRAGMA foreign_key_check` outcomes are recorded
in `ambiguity_metadata.json`.

### 4.3 Question assignment

A question is considered only if its gold SQL explicitly references the chosen
split column with `=` or `IN` and a usable value present in the source column.
The query is executed on the source database and on all three clones. The sample
is retained only if exactly one clone returns the same result as the source.
The gold `db_id` is replaced with that clone's identifier. A clone may return a
different non-empty result; uniqueness of the source-equivalent result is what
matters.

Queries that fail to parse or execute, match zero clones, or match multiple
clones are excluded. This execution check makes each retained label
deterministic with respect to the generated SQLite databases.

## 5. Hybrid database retrieval

Let `q` be a question and `D` a candidate database. The implementation combines
three independently normalized scores.

### 5.1 Global description score

Offline database descriptions and questions are encoded with
`BAAI/bge-large-en-v1.5`. Questions use the BGE retrieval instruction
`Represent this sentence for searching relevant passages: `. The raw score is
cosine similarity between the question and the description of `D`.

### 5.2 Dense table score

Each table is rendered as:

```text
Table <name>. Columns: <columns>. Related tables: <FK neighbors>.
Example values: <column>: <up to five values>; ...
```

The same BGE model embeds this text. With the selected configuration, the
database score is the maximum question-table cosine similarity among the tables
of `D`.

### 5.3 BM25 score

BM25 indexes one normalized `bm25_text` per table using `k1=1.3`, `b=1.0`, and
character 4-grams. Negative scores are clamped to zero. Empty documents that
produce a non-finite library score receive zero; any other non-finite score is
an error. The database score is the mean of its two highest table scores.

### 5.4 Normalization and fusion

Description and dense-table scores are min-max normalized across the candidate
databases for each question. If all candidates have the same score, that signal
is set to zero. BM25 scores are divided by their maximum; an all-zero row remains
zero. The final score is

```text
S(D|q) = 0.25 * S_description
       + 0.50 * S_dense-table
       + 0.25 * S_BM25
```

The highest-scoring database is returned. Exact ties are resolved by
lexicographic database identifier, making the ranking deterministic for fixed
embeddings and input files.

### 5.5 Hyperparameter selection

The configuration was selected on BIRD train. The search space contains:

| Parameter | Values |
|---|---|
| Query instruction | BGE instruction; empty string |
| Values per dense table column | 3, 4, 5, 6, 7, 10 |
| Dense tables aggregated per DB | 1, 2, 3, 5, 7, 10 |
| BM25 `k1` | 1.3, 1.5, 1.8, 1.9, 2, 2.2, 2.3, 2.5, 2.6, 2.7, 3, 3.5, 3.8, 4 |
| BM25 `b` | 0.50, 0.65, 0.75, 0.85, 0.95, 1.00 |
| BM25 tables aggregated per DB | 1, 2, 3, 5, 7 |
| Character 4-grams | enabled; disabled |
| Three fusion weights | simplex in increments of 0.05 |

This is 13,970,880 configurations. Embeddings and score matrices are cached
within the tuning process so configurations reuse identical intermediate
signals. The selected configuration achieves 78.585% training accuracy and is
stored in
[DB_retrieval_best_hyperparameters_train.json](src/DB_retrieval/DB_retrieval_best_hyperparameters_train.json).

### 5.6 Memory-equivalent execution

The ordinary implementation forms the full question-by-table cosine matrix.
This is infeasible for the 1,288,407-table SQaLe3 ambiguous catalog. With
`memory_efficient=True`, normalized query and table embeddings are processed in
batches of 256 questions and 8,192 tables. A scatter maximum retains the best
table score for each database.

Because the selected dense aggregation uses exactly one table per database,
this streaming maximum is mathematically identical to the ordinary path. The
optimization changes peak memory and execution time, not predictions.

## 6. Retrieval baselines

### 6.1 Iterative JAR adaptation

Iterative JAR was evaluated as an external experimental baseline for database
retrieval. It decomposes questions with the same Bedrock model, encodes tables
with the pinned
`facebook/contriever-msmarco` revision, and maps the first selected seed table
revision, configuration, and timings. The module is deliberately isolated from
the main implementation.

### 6.2 Direct LLM selection

The direct LLM baseline serializes the complete candidate catalog into each
prompt. For every database it supplies table DDL and frequent non-numeric text
values, then asks `openai.gpt-oss-120b-1:0` at temperature zero to return exactly
one database identifier. A response is accepted only if it is an exact valid ID
after light quote removal or contains exactly one uniquely identifiable valid
ID; otherwise it becomes `ERROR` and is counted as incorrect.

The reported BEAVER base run limits each column to nine values to fit the
context. Other reported direct-LLM experiments use up to 50. BEAVER ambiguous
and SQaLe3 ambiguous were not run because the serialized candidate catalogs
exceeded the available model context independently of the output-token limit.

## 7. LLM schema linking

### 7.1 Table extraction

The table extractor receives the question and every table in the predicted
database. Each line contains the canonical table name, its generated
description, and an optional parenthetical list of directly joinable tables.
The prompt explicitly states that join neighbors are structural context and
must not be selected unless required by the question.

The response must be a comma-separated list of canonical table names or `NONE`.
Invalid names are removed. Tables explicitly mentioned in the question are
added by a deterministic case-insensitive heuristic, duplicate outputs are
collapsed, and `NONE` is removed when at least one valid table remains.

### 7.2 Attribute extraction

The attribute extractor receives only `TAB_result`. For each selected table it
lists the canonical columns and requests fully qualified `table.column` values.
If table extraction returned `NONE`, the attribute result is also `NONE` without
an LLM call.

Two prompts expose a controlled reduction/coverage trade-off:

- `R` favors a smaller useful subset while retaining query and join columns;
- `SR` deliberately includes uncertain columns to maximize strict recall.

Both prompts require exact identifiers and no explanation. Duplicate strings are
collapsed before serialization.

## 8. Evaluation protocol

### 8.1 Database retrieval

Database accuracy is

```text
number of samples with DB_result == db_id / all result records
```

An `ERROR` output is incorrect. For ambiguous benchmarks, exact accuracy
requires both the correct source family and the correct `_1`/`_2`/`_3` clone.
The ablation additionally reports family accuracy and exact clone accuracy
conditioned on selecting the correct family.

### 8.2 Table and attribute extraction

Gold tables and qualified columns are extracted from gold SQL and mapped to
physical identifiers. Predictions and gold requirements are compared as sets;
duplicate occurrences of the same physical table or qualified column do not
change the metrics.

- **Precision** and **recall** are macro-averaged only over samples for which
  database retrieval is correct. A correct-DB `NONE` prediction contributes
  zero to both.
- **Exact match (EM)** requires both precision and recall to equal one, but is
  divided by all result records. Wrong-database samples are therefore implicit
  end-to-end errors.
- **Strict recall (end-to-end)** is the fraction of all records whose prediction
  contains every required element.
- **Strict recall given correct DB** uses the same numerator and excludes
  wrong-database records from the denominator.
- **Reduction** is computed only for strict-success samples. It is one minus the
  fraction of non-required schema elements retained; one denotes no extra
  element.

The evaluators also expose a diagnostic called `WRONG DB accuracy`: among
wrong-database samples, it measures how often schema linking abstains with
`NONE`. It is not database-retrieval accuracy.

For attributes, malformed or unmappable predicted strings are discarded at the
item level. For tables, a mapping exception excludes that sample from
precision/recall while it remains in end-to-end denominators. No such table
mapping exception was observed in the archived runs summarized below.

## 9. Experimental results

All values are percentages. Hybrid results come from
`results_DB_retrieval_tune_BIRDtrain/`; LLM and Iterative JAR results come from
their dedicated archives.

### 9.1 Database retrieval

| Base benchmark | N | Hybrid | Iterative JAR | Direct LLM |
|---|---:|---:|---:|---:|
| BIRD dev | 1,534 | 98.70 | 97.33 | 99.74 |
| Spider dev 1.0 | 1,034 | 97.39 | 96.52 | 99.03 |
| Spider train | 7,000 | 76.20 | 71.36 | 75.47 |
| ARCHER | 518 | 93.63 | 90.54 | 98.07 |
| BEAVER subset | 3,693 | 99.81 | 99.70 | 95.97 |

| Ambiguous benchmark | N | Hybrid | Iterative JAR | Direct LLM |
|---|---:|---:|---:|---:|
| BIRD dev | 126 | 81.75 | 40.48 | 52.38 |
| Spider dev 1.0 | 34 | 100.00 | 26.47 | 100.00 |
| Spider train | 151 | 76.16 | 31.13 | 75.50 |
| ARCHER | 28 | 89.29 | 50.00 | 96.43 |
| BEAVER | 499 | 76.15 | -- | -- |
| SQaLe3 | 4,281 | 40.43 | 6.52 | -- |

The hybrid retriever is consistently strong on base catalogs and remains much
more robust than Iterative JAR when schemas are intentionally duplicated. The
direct LLM is competitive where the full catalog fits in context, but its prompt
size grows with the complete database collection and prevents evaluation on the
two largest ambiguous catalogs.

The archived Iterative JAR BEAVER-ambiguous file reports 36.06% on an earlier
502-sample build. It differs from the current benchmark in length and in 331
aligned-prefix labels, so it is intentionally excluded from the comparable
table.

### 9.2 Hybrid ablation

Two-signal weights preserve the corresponding relative weights of the full
system: description+dense uses `1/3, 2/3`; dense+BM25 uses `2/3, 1/3`; and
description+BM25 uses `1/2, 1/2`. `No values` keeps the full weights but removes
cell values from both dense-table documents and BM25 documents. All other
hyperparameters, normalization, and tie-breaking rules remain unchanged. The
recomputed full-hybrid predictions match the archived reference for every
dataset with zero mismatches.

| Dataset | Desc. | Dense | BM25 | Desc.+Dense | Dense+BM25 | Desc.+BM25 | Full | No values |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BIRD dev | 96.15 | 96.41 | 86.90 | 97.72 | 98.37 | 97.65 | **98.70** | 98.37 |
| Spider dev 1.0 | 92.07 | 97.20 | 85.49 | 96.91 | 97.10 | 93.42 | 97.39 | **97.68** |
| Spider train | 60.21 | 72.44 | 70.34 | 71.63 | **76.81** | 73.16 | 76.20 | 75.71 |
| ARCHER | 88.80 | 91.70 | 75.48 | 93.24 | **93.82** | 90.54 | 93.63 | 93.63 |
| BIRD dev ambiguous | 26.19 | 60.32 | 79.37 | 61.11 | **81.75** | 80.16 | **81.75** | 26.19 |
| Spider dev ambiguous | 29.41 | 76.47 | 94.12 | 76.47 | **100.00** | 94.12 | **100.00** | 29.41 |
| Spider train ambiguous | 23.18 | 66.23 | 74.17 | 56.29 | **78.15** | 66.89 | 76.16 | 25.17 |
| ARCHER ambiguous | 35.71 | 60.71 | 71.43 | 60.71 | 85.71 | 85.71 | **89.29** | 39.29 |
| BEAVER ambiguous | 21.84 | 70.34 | 52.30 | 67.13 | **77.76** | 45.49 | 76.15 | 32.26 |

No single or paired signal dominates every base benchmark. Dense+BM25 is best
on Spider train and ARCHER, while the full combination is best on BIRD dev and
nearly tied elsewhere. Retaining the description signal is therefore useful for
cross-benchmark stability even when it does not maximize every individual row.

The ambiguous datasets isolate a different effect. Removing values reduces
accuracy by 55.56 points on BIRD dev, 70.59 on Spider dev, 50.99 on Spider
train, 50.00 on ARCHER, and 43.89 on BEAVER. Family accuracy remains high
(76.82--100% across these no-value runs), while clone accuracy conditioned on
the correct family falls to 26.61--39.29%. Thus structural signals usually find
the correct schema family, but value evidence is what identifies the correct
content partition.

### 9.3 Table extraction

The following results were recomputed with the current evaluator from the table
files shared by the `R` and `SR` archives.

| Dataset | N | Strict E2E | Strict given DB | Reduction | Precision | Recall | EM E2E |
|---|---:|---:|---:|---:|---:|---:|---:|
| BIRD dev | 1,534 | 92.31 | 93.53 | 82.67 | 80.68 | 97.04 | 56.91 |
| Spider dev 1.0 | 1,034 | 97.29 | 99.90 | 85.54 | 85.60 | 99.98 | 66.54 |
| ARCHER | 518 | 92.28 | 98.56 | 89.71 | 86.77 | 99.35 | 66.60 |
| BEAVER subset | 3,693 | 65.99 | 66.12 | 84.32 | 47.21 | 87.63 | 13.59 |

BEAVER is the clear outlier. Its databases expose 381 tables, many with similar
enterprise-style identifiers, while relationship metadata are uneven and `dw`
has no declared foreign keys. The model therefore receives a much larger and
less connected candidate schema and often retains many extra tables. This is
consistent with the low precision and EM and with the smaller, but still
substantial, recall loss; the artifacts alone do not support attributing the
entire gap to any single cause.

### 9.4 Attribute extraction

| Prompt / dataset | N | Strict E2E | Strict given DB | Reduction | Precision | Recall | EM E2E |
|---|---:|---:|---:|---:|---:|---:|---:|
| R / BIRD dev | 1,534 | 78.29 | 79.33 | 89.54 | 59.72 | 91.91 | 18.06 |
| R / Spider dev | 1,034 | 95.07 | 97.62 | 88.25 | 65.34 | 95.71 | 28.34 |
| R / ARCHER | 518 | 78.57 | 83.92 | 89.78 | 67.04 | 95.02 | 19.69 |
| SR / BIRD dev | 1,534 | 87.61 | 88.77 | 78.64 | 41.91 | 95.79 | 4.43 |
| SR / Spider dev | 1,034 | 96.23 | 98.81 | 75.46 | 46.53 | 96.00 | 3.29 |
| SR / ARCHER | 518 | 89.38 | 95.46 | 77.23 | 47.86 | 98.45 | 4.44 |

The intended trade-off is visible on all three datasets. `SR` improves strict
recall, but its inclusive policy selects substantially more columns, lowering
precision, reduction, and exact match. `R` yields the smaller schema presented
to downstream SQL generation.

## 10. Catalog and error analysis

### 10.1 Identifier distributions

Identifier frequencies are computed from `doc.json` after lowercasing only;
there is no stemming, punctuation normalization, or semantic grouping. Frequency
is document frequency over databases: a name contributes at most once per DB.

| Dataset / identifier | Occurrences | Distinct names | Singletons | Singleton share | Most frequent names |
|---|---:|---:|---:|---:|---|
| Spider dev / tables | 81 | 80 | 79 | 98.75% | `singer` (2 DBs) |
| Spider dev / columns | 441 | 307 | 279 | 90.88% | `name` (11), `age` (7), `id` (5), `country` (5) |
| Spider train / tables | 737 | 545 | 467 | 85.69% | `customers` (17), `products` (12), `addresses` (11), `student` (10) |
| Spider train / columns | 3,850 | 1,758 | 1,446 | 82.25% | `name` (71), `country` (29), `age` (28), `first name` (24), `last name` (24) |

A singleton is an identifier that occurs in exactly one database. The lower
singleton shares and much higher head frequencies in Spider train show that its
larger catalog contains substantially more repeated schema vocabulary.

### 10.2 Errors in Spider dev and Spider train

For each incorrect hybrid prediction, the analysis asks whether the wrongly
selected database contains the same lowercased table and column names required
by the gold query. A control pairs the same query with a randomly selected wrong
database. These are lexical schema-collision measurements, not claims that the
objects have identical semantics.

| Condition among retrieval errors | Spider dev | Random control | Spider train | Random control |
|---|---:|---:|---:|---:|
| At least one gold table name present | 6/27 (22.22%) | 0/27 (0%) | 867/1,666 (52.04%) | 48/1,666 (2.88%) |
| All gold table names present | 3/27 (11.11%) | 0/27 (0%) | 685/1,666 (41.12%) | 32/1,666 (1.92%) |
| At least one gold column name present | 19/23 (82.61%) | 5/23 (21.74%) | 958/1,559 (61.45%) | 208/1,559 (13.34%) |
| All gold column names present | 3/23 (13.04%) | 0/23 (0%) | 390/1,559 (25.02%) | 45/1,559 (2.89%) |
| All gold table and column names present | 0/27 (0%) | 0/27 (0%) | 199/1,666 (11.94%) | 7/1,666 (0.42%) |

Column denominators exclude errors for which the SQL analysis yields no named
column (4 in Spider dev and 107 in Spider train). The 11.94% figure is therefore
199 of all 1,666 Spider-train retrieval errors, not the error rate itself.

The control rates are far lower than the rates for actual predictions. Errors
are consequently not arbitrary choices: the retriever is attracted to databases
that genuinely overlap with the schema vocabulary exposed by the question. This
effect becomes stronger in Spider train, where 140 databases create many more
near-duplicate local schemas than the 20-database development catalog.

The database frequency of required table names also rises sharply from correct
to incorrect Spider-train samples (2.32 versus 5.32 databases on average). The
corresponding column frequencies are 9.25 and 10.47. Error concentration is
consistent with this result: `college_3`, `college_2`, `small_bank_1`, `store_1`,
and `customers_and_invoices` account for 371 of 1,666 Spider-train errors.

Cell-value overlap is a secondary explanation for base-benchmark errors. Among
189 Spider-train errors whose SQL contains textual literals, 35 (18.52%) have a
literal in the predicted database's BM25 top-value pool, compared with 4
(2.12%) under the random control. Those 35 cases are only 2.10% of all retrieval
errors. Values are nevertheless essential in the ambiguous benchmarks, where
schema structure is deliberately identical and the ablation removes the only
direct evidence that distinguishes clones.

These observations support, but do not by themselves prove, a catalog-size
effect: Spider train differs from Spider dev in both size and data distribution,
so the comparison is diagnostic rather than a controlled causal experiment.

## 11. Reproducibility and artifact policy

### 11.1 Archived results

| Directory | Contents |
|---|---|
| `results_DB_retrieval_tune_BIRDtrain/` | Fixed hybrid predictions used in the main comparison |
| `results_DB_retrieval_ablation/` | Eight ablation variants and `summary.json` |
| `results_DB_retrieval_baseline_gpt-oss-120/` | Direct LLM predictions and run logs |
| `results_DB_retrieval_JARiterative/` | Iterative JAR predictions, decompositions, cache, and metadata |
| `results_gpt-oss-120b-R/` | Table and reduction-oriented attribute results |
| `results_gpt-oss-120b-SR/` | Table and strict-recall-oriented attribute results |
| `results_EDBT2027/` | Versioned EDBT revision results, predictions and audit records |
| `results/` | Ignored local workspaces, including EDBT checkpoints, raw arrays and models |

Use the archived directories for reported results. Consult the
[EDBT revision reproduction index](results_EDBT2027/README.md) for the versioned
results and requirements for replaying the preserved local experiments. The
`R` and `SR` table files are identical; only attribute predictions differ.

### 11.2 Determinism boundaries

Dataset conversion, ambiguous clone construction, score normalization, fusion,
and tie-breaking are deterministic for fixed input files and library behavior.
The dense streaming path is exactly equivalent to the ordinary top-1 path.

LLM-generated descriptions, table selections, attribute selections, and direct
LLM baseline outputs are not guaranteed to be bitwise reproducible across model
service revisions, even with low or zero temperature. The archived predictions
are therefore the experimental record. Generation scripts validate output shape
and identifiers, but cannot certify semantic correctness.

### 11.3 Known comparability constraints

- BEAVER numbers describe the 3,693-question subset defined above.
- The archived Iterative JAR BEAVER-ambiguous result is from an earlier
  502-sample benchmark and is excluded from direct comparisons.
- The direct LLM baseline was not evaluated on BEAVER ambiguous or SQaLe3
  ambiguous because their complete serialized catalogs exceed the model context.
- SQaLe3 base has no `doc.json` or main-retriever description artifact; only its
  ambiguous derivative is evaluated by the hybrid retriever.
- Semantic-to-physical attribute mapping assumes unique semantic column names
  within each table. Known collisions remain in BIRD train, which is not used
  for attribute-extraction evaluation.
- Foreign-key coverage is source-dependent. Missing relationships reduce both
  join-neighbor context and the reach of recursive clone cleanup.

### 11.4 End-to-end reproduction protocol

There is no universal experiment driver: dataset selections and output paths are
explicit constants or calls in the individual scripts. The required working
directory is therefore part of the protocol. Before each run, inspect the
script's `__main__` block, preserve immutable experimental artifacts, and verify
that the intended dataset and output filename are selected.

#### Build or import a base benchmark

BIRD, Spider, and ARCHER are imported directly in the common benchmark layout.
BEAVER and SQaLe3 have dedicated builders:

```powershell
# Repository root. Rebuilds datasets/BEAVER and removes the download workspace on success.
python src/beaver_build.py

# SQaLe3 refuses to start if either output directory already exists.
Set-Location src
python sqale3_build.py
Set-Location ..
```

`beaver_build.py` downloads the two authenticated Hugging Face sources,
constructs the three SQLite databases, and writes `dev.json` and
`dev_tables.json`. It builds the complete published dataset; the reported
3,693-question subset is a later experiment-specific filter. Before running
`sqale3_build.py`, both `datasets/SQALE3/` and
`datasets/_sqale3_work/` must be absent. The script downloads pinned sources,
retains verified pairs, materializes the DDL, compares query execution with the
provided result, removes unused databases, generates `dev_tables.json`, and
publishes the build atomically.

If SQLite files and `dev.json` already exist but `dev_tables.json` does not, set
`DATASET_PATH` and `OUTPUT_PATH` in `src/generate_dev_tables.py` and run:

```powershell
Set-Location src
python generate_dev_tables.py
Set-Location ..
```

`OUTPUT_PATH = None` selects `<DATASET_PATH>/dev_tables.json`. The generator
does not overwrite an existing file. Semantic table and column names are
derived deterministically from physical identifiers by replacing underscores
with spaces; physical identifiers are preserved in the corresponding
`*_original` fields.

#### Generate `doc.json`

`doc.json` is not produced by the generic schema generator. It must be created
from `dev_tables.json` and the SQLite contents, after which the normalized BM25
field must be added:

```powershell
Set-Location src
python -c "from data_manipulation import create_benchmark_doc, add_bm25_text_to_benchmark_doc; p='../datasets/BIRDdev/'; create_benchmark_doc(p); add_bm25_text_to_benchmark_doc(p)"
Set-Location ..
```

Replace `BIRDdev` with the target directory. `create_benchmark_doc()` emits one
object per table with `table_id`, database and table names, columns, physical
SQLite DDL, declared joinable tables, and `top_values`. For each eligible column
it retains at most 50 raw values, ordered by descending frequency and then by
their textual representation; empty, all-unique, and columns whose
distinct/non-null ratio exceeds 0.50 contribute no values.
`add_bm25_text_to_benchmark_doc()` concatenates the table name, column names,
joinable tables, and string top values, with values repeated once to increase
their lexical weight. It lowercases, removes accents and punctuation, discards
tokens containing digits, applies the English Snowball stemmer, and appends
character four-grams for normalized tokens of length at least four. This final
string is saved as `bm25_text`. The first call rewrites `doc.json`, so an
artifact belonging to a recorded experiment must be preserved before rerun.

#### Generate an ambiguous benchmark

The ambiguous benchmark and its retrieval document are generated in two
explicit steps:

```powershell
Set-Location src
python -c "from data_manipulation import create_ambiguous_benchmark; create_ambiguous_benchmark('../datasets/BIRDdev/')"
python -c "from data_manipulation import create_benchmark_doc, add_bm25_text_to_benchmark_doc; p='../datasets/BIRDdev-ambiguous/'; create_benchmark_doc(p); add_bm25_text_to_benchmark_doc(p)"
Set-Location ..
```

The default destination is `<source>-ambiguous`. Generation selects one valid
split column per source database, creates three schema-identical SQLite clones,
applies the cyclic assignment of primary, secondary, and remaining value groups,
propagates row removal through declared foreign keys, and retains a question
only when exactly one clone reproduces the original SQL result. It writes
`dev.json`, `dev_tables.json`, the clone databases, and
`ambiguity_metadata.json`; `doc.json` is produced only by the second command.
The default refuses to overwrite an existing destination. Use `overwrite=True`
only when intentional regeneration and deletion of that destination are
acceptable.

#### Generate database descriptions

Run the generator from `src/DB_retrieval`, because its prompt path is relative
to that directory:

```powershell
Set-Location src/DB_retrieval
python -c "from generate_DB_descriptions import generate_DB_descriptions; generate_DB_descriptions('../../datasets/BIRDdev/dev_tables.json', 'DB_descriptions/BIRDdev_DB_descriptions.json')"
Set-Location ../..
```

For an ambiguous benchmark, one description can be generated per source family
and copied to the schema-identical clones:

```powershell
Set-Location src/DB_retrieval
python -c "from generate_DB_descriptions import generate_DB_descriptions; generate_DB_descriptions('../../datasets/BIRDdev-ambiguous/dev_tables.json', 'DB_descriptions/BIRDdev_DB_descriptions_ambiguous.json', replicate_ambiguous_clones=True)"
Set-Location ../..
```

The replication flag is valid only when each family contains equivalent `_1`,
`_2`, and `_3` schemas. The generator validates database identifiers, resumes
from an atomic checkpoint, and retries an invalid or failed LLM response up to
three times. Each LLM call receives the exact database identifier and the full
canonical table-to-column mapping returned by `get_DB_table_att()` from the
`table_names` and `column_names` fields. The prompt requests a
concise factual database description that mentions the database and every table,
while retaining only semantically informative columns; the stored JSON contains
one `{name, description}` object per database.

#### Run and evaluate database retrieval

Run from `src/DB_retrieval`. Either edit the datasets selected by the current
`__main__` block or invoke the function explicitly:

```powershell
Set-Location src/DB_retrieval
python -c "from DB_extractor import extract_DB; from embedder import Embedder; e=Embedder('BAAI/bge-large-en-v1.5', 'cuda'); extract_DB(e, 'BIRDdev')"
python evaluation.py
Set-Location ../..
```

Predictions are written under `results/DB_retrieval/`. The evaluator reads all
supported result files present there, reports missing ones, and counts every
record in the accuracy denominator, including `ERROR`. For SQaLe3 ambiguous,
the optional `memory_efficient=True` path batches the dense-table comparison and
is exactly equivalent to the configured full-matrix top-1 result.

#### Generate table descriptions, extract tables, and evaluate

Set `SCHEMA_FILE` and `OUTPUT_FILE` in
`src/schema_linking/tables_extraction/generate_table_descriptions.py`, then run:

```powershell
python src/schema_linking/tables_extraction/generate_table_descriptions.py
```

The LLM input is the exact database identifier and complete canonical
table-to-column mapping returned by `get_DB_table_att()` from the semantic
`table_names` and `column_names` fields. The prompt requires
one concise description for every table and requires every column name to occur
inline. The output is keyed by exact database and table identifiers and stores
only those description strings. The script validates the complete
database/table key set, checkpoints after each database, and retries invalid
generations up to three times. Joinable-table suffixes are not generated by the
LLM: at extraction time they are read from `doc.json` and appended
deterministically to each description when the table has declared foreign-key
neighbors.

For extraction, select the dataset in `tables_extractor.py` and disable any
historical continuation condition before a fresh run. The current source
contains a BEAVER-specific `question_id <= 6010` resume guard; leaving it active
would intentionally omit earlier samples.

```powershell
Set-Location src/schema_linking/tables_extraction
python tables_extractor.py
python evaluation.py
Set-Location ../../..
```

The extractor combines the question, retrieved database, table descriptions,
schema, selected values, and join-neighbor information. It reads database
predictions from `results/DB_retrieval/`, checkpoints table predictions under
`results/TAB_retrieval/`, and validates returned table identifiers. The
evaluator processes every configured BIRD dev, Spider dev, BEAVER, and ARCHER
result file that exists.

#### Extract attributes and evaluate

The attribute extractor consumes the table predictions and supports the
reduction-oriented (`r`) and strict-recall-oriented (`sr`) prompts:

```powershell
Set-Location src/schema_linking/attributes_extraction
python attributes_extractor.py r
python evaluation.py
Set-Location ../../..
```

Use `sr` instead of `r` for the other prompt. The current `__main__` block
processes BIRD dev, Spider dev, and ARCHER. Both prompt variants write the same
filenames under `results/ATT_retrieval/`; archive one run before starting the
other. After extraction, verify that the output has the same number of samples
as its table-prediction input, because the current trailing-`NONE` shortcut is
not immediately flushed by the checkpoint logic.

#### Tuning, ablation, and baselines

Run exhaustive tuning and the fixed ablation from the retrieval directory:

```powershell
Set-Location src/DB_retrieval
python tune_DB_retrieval.py
python DB_extractor_ablation.py
Set-Location ../..
```

Tuning writes `DB_retrieval_best_hyperparameters.json`. The ablation requires
the archived full-hybrid references under
`results_DB_retrieval_tune_BIRDtrain/`, checks that its full configuration
reproduces them exactly, and writes predictions and `summary.json` under
`results_DB_retrieval_ablation/`.

The direct LLM baseline is selected in
`src_DB_retrieval_baseline/DB_extractor_llm.py` and must be run from that
directory. The extractor currently writes to
`results_DB_LLM/DB_retrieval/`, whereas
`src_DB_retrieval_baseline/paths.py` still points its evaluator to
`results/DB_retrieval/`; set that path to the intended LLM result directory
before running the commands below, otherwise a different experiment may be
evaluated:

```powershell
Set-Location src_DB_retrieval_baseline
python DB_extractor_llm.py
python evaluation.py
Set-Location ..
```

Iterative JAR remains only an experimental comparator represented by its
archived results and is not part of this execution protocol.

The standard evaluators operate on the mutable `results/` tree. Publication
results must instead preserve the prediction JSON, exact benchmark files,
metadata or configuration, sample counts, and hashes together. This is required
to distinguish regenerated benchmarks from archived runs with the same display
name; in particular, `R` and `SR` outputs and historical benchmark revisions
must remain in separate directories.
