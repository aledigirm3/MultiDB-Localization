# Downstream SQL generation

The [ambiguous database replay](../../../results_EDBT2027/downstream/ambiguous_replay/README.md)
compares the archived R queries on the gold and retrieved clones for 188 questions.

### Full schema vs. R on the gold clone

Run from the repository root with the three ambiguous SQLite datasets installed.
The script matches archived SQL to questions, checks the clone schemas, executes
the full-schema and gold queries locally, then checks every record against the
[archived comparison](../../../results_EDBT2027/downstream/ambiguous_full_check/README.md).
It reuses the gold-clone R outcomes from the replay. No new model calls are needed.

```powershell
python -B analysis/edbt2027/downstream/ambiguous_full_check.py
```

The default output is `results/edbt2027/downstream/ambiguous_full_replay/predictions.jsonl`.

### SQL generation on the standard benchmarks

This EDBT revision experiment uses the standard Spider dev 1.0, BIRD dev,
and ARCHER files in `datasets/`. Each question uses its gold database in all
four conditions. The schema shown to the common GPT-OSS-120B generator is
the only input that changes across conditions.

| Condition | Schema |
|---|---|
| Full | Complete schema |
| R | Reduction-oriented column selection |
| SR | Strict-recall-oriented column selection |
| DIN | Selection from the adapted DIN-SQL schema linker |

R and SR reuse the archived selections for 3,006 questions. For the other 80
the archived selection was made on a different database. The runner applies
the repository's existing table selector once and the two column selectors to
that common selection on the gold database. The DIN condition uses the original
Spider-style few-shot linker with GPT-OSS-120B on all three benchmarks.
BIRD's `evidence` field, sample rows, and added column descriptions from the
original DIN-SQL BIRD variant are omitted. DIN join references select both
columns, `table.*` includes all columns, and returned literals are logged
without inserting them into the generator prompt. Every arm retains declared
keys whose columns are present and renders the schema in the same format.

`din_sql_spider_prompt.txt` is the published `schema_linking_prompt` string
from [DIN-SQL.py](https://raw.githubusercontent.com/MohammadrezaPourreza/Few-shot-NL2SQL-with-prompting/main/DIN-SQL.py),
with the upstream [MIT license](DIN_SQL_LICENSE.txt). The downloaded source
SHA-256 was `fa2092ab4c7c3f561e7d14a755c3d2d8b6e8745b031fe5bce9968cddd0962504`.

## Run

Use the repository's Python dependencies, including the pinned Botocore
version, and the configured AWS credentials for Bedrock in Frankfurt.

```powershell
python -B analysis/edbt2027/downstream/run.py --output-dir results/edbt2027/downstream/point4 --validate-inputs
python -B analysis/edbt2027/downstream/run.py --output-dir results/edbt2027/downstream/point4 --pilot-per-dataset 10 --workers 12 --budget-usd 20
python -B analysis/edbt2027/downstream/run.py --output-dir results/edbt2027/downstream/point4 --workers 64 --budget-usd 20
```

The pilot takes up to ten questions per dataset from distinct databases where
possible, including one case per dataset that requires R and SR regeneration.
The full run reuses completed pilot work. The manifest fingerprints the input
JSON files, prompts, and code. Checkpoints record each successful Bedrock
request's usage, stop reason, request ID, and output. Reuse the same output
directory and settings to resume. The budget counts recorded usage at the
Frankfurt on-demand list rate and reserves estimated usage for in-flight calls.
It is a local estimate of the inference bill.

## Scoring and outputs

Evaluate the final SQL on the original SQLite database, in read-only mode.
BIRD follows the row-set comparison in its
[official evaluator](https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/main/bird/llm/src/evaluation.py).
Spider and ARCHER use row multisets and allow a consistent permutation of output
columns. Gold ordering is respected when required by the benchmark convention.
For ARCHER we use consistent column/per-row equivalence rather than the
frequency heuristic in [Algorithm 1](https://aclanthology.org/2024.eacl-long.6.pdf#page=14).
Spider is evaluated on the original databases rather than the augmented test
suite. The gold SQL is only used for scoring. Invalid predictions, timeouts,
and empty selections remain in the denominator. The generated query has a
30-second SQLite deadline. Gold queries have a separate 180-second deadline
to allow the expected answer to be materialized before scoring. The BIRD
`codebase_community` gold query at zero-based index 701 uses an in-memory
replica with an index on `users(Reputation)`. Its SQL and data are unchanged.
We cross-checked its result using a materialized aggregate on the original
database. Predictions for that sample run on the original database.

Both `pilot/` and `full/` receive a summary and one `predictions.jsonl` per
benchmark. Each prediction includes the rendered schema, the generated SQL,
counts of selected tables and columns, and the execution outcome. The
checkpoint database holds the raw responses for inspection or resumption.

## Archived results and token audit

The [completed campaign](../../../results_EDBT2027/downstream/point4/) includes
the per-question SQL and results, audit, manifests and all 15,663 recorded
Bedrock calls in `calls.jsonl`. The original SQLite checkpoint remains in the
local run directory for resumption. With the pinned GPT-OSS tokenizer cached,
reconstruct the linking token estimates and aggregate actual SQL usage using:

```powershell
$env:HF_HUB_OFFLINE = '1'
python -B analysis/edbt2027/downstream/linking_token_audit.py
```

Compare the generated files under `results/edbt2027/downstream/linking_tokens/`
with the [versioned token audit](../../../results_EDBT2027/downstream/linking_tokens/report.md).
