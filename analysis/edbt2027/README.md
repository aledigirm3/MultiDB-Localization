# EDBT 2027 revision experiments

See the [versioned results and reproduction index](../../results_EDBT2027/README.md)
for the final archives, input fingerprints, software environment and offline
verification commands. The commands below use the repository root and write
new runs to the local `results/edbt2027/` workspace.

The experiment addresses R1 D5 and R5 O2. It measures Hybrid-DB latency,
throughput, memory, and index preparation on standard Spider train. A separate
sample measures the cost of generating database and table descriptions.

## Retrieval

From the repository root, with the retrieval dependencies and `psutil` installed,
run the following command with a new output directory.

```powershell
python -B analysis/edbt2027/retrieval_performance.py --output-dir results/edbt2027/spidertrain_retrieval --repeats 3
```

- Each catalog runs in a fresh process on CUDA by default. Use `--device cpu`
  to measure CPU retrieval in a separate run.
- Seed 42 selects 16 Spider train databases with at least nine questions. The
  workload uses eight questions per database and a separate warm-up question.
  Nested catalogs of 20, 50, 100 and 140 databases keep the same 128 timed
  questions and gold databases. BM25 is rebuilt for each candidate set.
- Setup time separates model load, catalog input read and filtering, BM25
  construction, candidate mapping, and description and table embeddings. The
  CSV index build time covers construction after model load and input reading.
- Warm latency measures raw question to database ID with one question at a time.
  Throughput is the median rate over repeated passes at batch sizes 1, 16 and 64.
  Measurements synchronize CUDA. A separate batch measures the scoring stages.
- Memory is peak process RSS sampled every 10 ms and peak PyTorch CUDA tensor
  allocation, recorded separately for setup and retrieval. The reported index
  specification adds the byte size of the raw dense vectors and a protocol-4
  serialization of BM25, candidate IDs, and table-to-database mapping. It
  represents the size of those index components if persisted.
- The runner checks that single-query, batched, and diagnostic scoring produce
  the same predictions on the sample. At 140 databases it also checks every
  sample prediction against the paper archive.

`workload.json` records the sampled questions, candidate order and input hashes.
`summary.csv` and `summary.json` contain the measurements. Each catalog JSON also
records raw latency and throughput samples and normalized scores, with the
explicit order of candidates and channels.

### Comparison with Iterative-JAR

The comparison uses the local K=1 adapter in
`src/DB_retrieval/iterative_jar/` and the archived Spider train configuration.
The adapter selects a seed table from the top 20 candidates and returns that
table's database. It shares the same encoder and decomposition logic with the
original adapter commands and exposes uncached encoding for timing.

```powershell
python -B analysis/edbt2027/iterative_jar_performance.py local --workload results/edbt2027/spidertrain_retrieval/workload.json --output-dir results/edbt2027/iterative_jar_local
python -B analysis/edbt2027/iterative_jar_performance.py live --workload results/edbt2027/spidertrain_retrieval/workload.json --output-dir results/edbt2027/iterative_jar_live
```

The local run reuses the 128 questions and catalog order from the Hybrid-DB
manifest. It measures setup, serialized index components, sampled process RSS,
PyTorch CUDA memory, latency and throughput on the four nested catalogs. The
concept text comes from the archive. Query and concept embeddings are computed
in the timed interval. At the full catalog, predictions are checked against the
archived Iterative-JAR results. Each catalog runs in a fresh process, with the
same repeats and batch sizes used for the Hybrid-DB local measurements.

The live run uses the 140-database catalog and times sequential requests from
raw question to database ID. Every timed question invokes the original
decomposition prompt on Bedrock, followed by encoding and local ranking. The
catalog is prepared and warmed before timing. A separate live warm-up
initializes the request path. The default run makes 128 timed Bedrock calls.
Use a Python environment that supports both the pinned Contriever revision
and Bedrock Converse. The run used PyTorch 2.6.0+cu118, Transformers 4.50.3
and botocore 1.40.19. It uses the project's configured Bedrock region and
account.

`queries.jsonl` records checkpoints, including end-to-end wall time,
decomposition wall time, Bedrock telemetry and database predictions. Rerunning
with the same inputs and output directory resumes from the completed prefix.
The live latency percentiles describe successful requests. Sequential
throughput divides successful results by the elapsed time of all timed
requests. The full-catalog live results are the direct counterpart to
Hybrid-DB's one-question-at-a-time latency and throughput.

The same-session comparison used a fresh, single pass of Hybrid-DB at
140 databases. To reproduce it, pass the saved workload to the Hybrid-DB
measurement worker in a new directory.

```powershell
New-Item -ItemType Directory -Path results/edbt2027/hybrid_comparison
Copy-Item -LiteralPath results/edbt2027/spidertrain_retrieval/workload.json -Destination results/edbt2027/hybrid_comparison/workload.json
python -B analysis/edbt2027/retrieval_performance.py --output-dir results/edbt2027/hybrid_comparison --worker-size 140 --repeats 1
```

For the same-session comparison, compute single-query throughput for both
methods from the summed per-query wall times. The per-catalog local table
uses the original three-repeat Hybrid-DB run and the corresponding local
Iterative-JAR run. Iterative-JAR calculates embeddings on the GPU and uses
the adapter's CPU ranking implementation.

## Description generation

The pilot draws one database from each column-count tertile of Spider train.
Use `--per-stratum 2` for a six-database sample. The runner uses the repository's
description prompts and validation and bills the configured Bedrock account
for live inference. Use the project's pinned `botocore` version, which supports
Converse, and run it separately from the local timing measurements.

```powershell
python -B analysis/edbt2027/description_cost.py --output-dir results/edbt2027/spidertrain_description_cost --per-stratum 1
```

`attempts.jsonl` records provider-reported input and output tokens, service time,
wall time, outcome, and retries where available. `summary.json` aggregates these
by database and description stage. Failures without usage are visible in the
attempt count and the count of attempts with reported usage. The sample manifest
records schema sizes and prompt fingerprints. To estimate a monetary cost,
apply the [Bedrock rates](https://aws.amazon.com/bedrock/pricing/) for the observed
model, region, and service tier to the reported input and output token counts.
Report the pilot totals for the sampled databases.

The 2026-11-27 pilot used the Frankfurt standard on-demand list prices for
GPT-OSS-120B. The [regional price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-central-1/index.json)
published on 2026-11-25 lists 0.20 USD per million input tokens and 0.79 USD per
million output tokens under SKUs `6QVHJYXET4VQEEDU` and `N2BM9XTR4MKWMXK3`.
The estimate is input tokens times the input rate plus output tokens times the
output rate, divided by one million. The estimate uses the published rates for
the sample.

## Fusion-weight sensitivity and BM25

R1 D3 asks whether the published fusion weights are stable on same-schema
workloads and whether dropping digit-bearing tokens and repeating cell values
help BM25. The study uses the same four standard and five ambiguous workloads
as the paper's fixed ablation.

```powershell
python -B analysis/edbt2027/retrieval_sensitivity.py --output-dir results/edbt2027/retrieval_sensitivity
```

- The control regenerates each published BM25 document and verifies the full
  retriever against the archived predictions before evaluating any variant.
- The weight grid contains 231 nonnegative triples that sum to one, with step
  0.05. The reported neighborhood includes the published weights and all
  transfers of 0.05 from one channel to another. The best score on each
  evaluation workload is descriptive.
- The four BM25 conditions cross dropping or retaining digit-bearing tokens
  with including string cell values once or twice. Each condition uses
  symmetric digit treatment for the query and corpus, the published fusion
  weights, and the same dense scores and catalog. The candidate workloads and
  the original cell value types remain fixed.
- Each dataset directory contains normalized score matrices, an input manifest,
  the complete weight grid, and accuracy and paired prediction changes for the
  BM25 variants. The top-level summary collects the metrics across workloads.

### Same-schema validation

```powershell
python -B analysis/edbt2027/birdtrain_validation.py --output-dir results/edbt2027/birdtrain_validation --max-source-mib 256
python -B analysis/edbt2027/retrieval_sensitivity.py --output-dir results/edbt2027/retrieval_sensitivity --validation-dir results/edbt2027/birdtrain_validation/dataset
```

The validation workload selects BIRD train source databases by a 256 MiB cap
on each SQLite file. This bounds the cost of building the same-schema clones.
The selection manifest identifies all source databases and records their
hashes. The existing BIRD train descriptions are shared across the clones of
each family. The runner checks that validation families and BIRD dev families
are disjoint.

Weight selection maximizes exact clone accuracy on validation, breaks ties
by distance from the published weights, and then uses lexicographic order.
The chosen weights are frozen across the evaluation workloads. An existing
score cache can be reused when its manifest matches the inputs and code.

### Shared database descriptions within clone families

The follow-up reuses each family's archived `_1` description in ARCHER,
Spider train and BEAVER ambiguous. It recombines the archived normalized table
and BM25 scores with the new description scores, then verifies the predictions
using freshly computed original Hybrid-DB channels. See the
[report and reproduction commands](../../results_EDBT2027/sensitivity/description_family/report.md).

## Paired paraphrase evaluation

The evaluation uses every accepted question in the existing Spider dev and
ARCHER ambiguous splits. Each question has one handwritten paraphrase and
keeps its gold database ID. The runner checks alignment and provenance using
the source split's SHA-256, question ID, gold database ID and original text.
Use one output directory per dataset.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -B analysis/edbt2027/paraphrase_evaluation.py --dataset SPIDERdev1.0-ambiguous --output-dir results/edbt2027/paraphrase_evaluation_2026-12-02/SPIDERdev1.0-ambiguous
python -B analysis/edbt2027/paraphrase_evaluation.py --dataset ARCHER-ambiguous --output-dir results/edbt2027/paraphrase_evaluation_2026-12-02/ARCHER-ambiguous
```

The catalog, database descriptions, embedding model and fusion weights are
fixed for each original–paraphrase comparison. The `full_hybrid_no_values`
configuration uses the published ablation, which removes top cell values from
both the dense table texts and the BM25 corpus and keeps database descriptions.
Both configurations must reproduce every archived prediction on the originals.
The evaluation stops at database retrieval. SQL text is used only to count
distinct (gold database, SQL string) pairs.

`summary.json` contains exact database accuracy, source-family accuracy,
paired correctness changes and input hashes. `predictions.json` and
`paired_predictions.csv` record both wordings and all four predictions per
question. The descriptive breakdown groups questions by how the reference to
the clone-discriminating value was edited. Some retain the original value or
an existing indirect reference. The other questions use a rewritten reference
that can still share lexical cues with the source. These labels do not change
the samples or the retrieval inputs.

### Iterative-JAR on the same pairs

Run the following steps from the repository root after the Hybrid-DB
paraphrase evaluation. The staging step verifies the question pairs, gold
database IDs, and database and table inventory against Hybrid-DB. It places
each original immediately before its paraphrase in the staged dataset. Run the
commands once for each split, setting `$dataset` and the output path.

```powershell
$dataset = 'SPIDERdev1.0-ambiguous' # or ARCHER-ambiguous
$hybrid = 'results_EDBT2027/paraphrases/runs/paraphrase_evaluation_2026-12-02'
$jar = "results/edbt2027/paraphrase_jar/$dataset"
$adapter = 'src/DB_retrieval/iterative_jar/iterative_jar_k1.py'
python -B analysis/edbt2027/iterative_jar_paraphrases.py prepare --dataset $dataset --hybrid-dir $hybrid --output-dir $jar
python -B $adapter decompose --dataset-dir $jar --output "$jar/decompositions.json" --model openai.gpt-oss-120b-1:0 --max-tokens 16000
python -B $adapter run --dataset-dir $jar --decompositions "$jar/decompositions.json" --output "$jar/jar_predictions.json" --device cuda --revision abe8c1493371369031bcb1e02acb754cf4e162fa
python -B analysis/edbt2027/iterative_jar_paraphrases.py report --dataset $dataset --hybrid-dir $hybrid --output-dir $jar
```

Use the configured Bedrock environment for `decompose` and the pinned
Contriever-compatible environment for `run`. Decomposition issues one request
per wording using the selection adapter's original prompt and temperature 0.
Repeat the same command to resume an interrupted decomposition. The exported
predictions include the earlier Iterative-JAR results on original questions as
a reference. The paired metrics use fresh decompositions for both wordings.
This run measures retrieval accuracy and uses the existing K=1 adapter,
which returns the database containing its first selected table.

### Extended paraphrases and residual lexical evidence

The extension covers every existing BIRD dev, Spider train, and BEAVER
ambiguous question. The generator and semantic review receive question text
without SQL, candidate catalogs, value inventories, or retrieval predictions.
The numerical check preserves all numeric expressions up to typographic dash
variants. The second Bedrock call checks equivalence independently of the
retrieval results. This is a model-based review of meaning.
Four BEAVER questions required the conservative rewrites in
`paraphrases/extension_fallbacks.json`, which also passed the semantic review.

`paraphrase_extension.py generate` writes source-aligned files under
`wordings/` in its work directory. Pass each file to both
`paraphrase_evaluation.py` and `iterative_jar_paraphrases.py` with
`--paraphrases`. After preparing the wordings with the latter, use
`paraphrase_extension.py decompose` on that same work directory. This step
expects the staged files under `jar/<dataset>/` and combines the archived
original decompositions with new decompositions for the paraphrases. Run the
same Iterative-JAR adapter and the matching `report` command as above. The
Bedrock ledger in the work directory caches requests by their inputs and
settings. Derive the cost from the recorded usage.
The [point 2 archive](../../results_EDBT2027/paraphrases/point2/) contains the evaluated wordings,
per-question predictions, and metrics. Use its wordings for an exact copy of
the evaluation inputs.

For BEAVER, align the supplied decomposition archive to the published
workload before staging. The ordered alignment keeps 499 of 502 entries.
The staging tool permits an alternate archive only after a replay verifies
all top-1 predictions against the paper's archive.

```powershell
$study = 'results/edbt2027/paraphrases_point2'
$datasets = @('BIRDdev-ambiguous', 'SPIDERtrain-ambiguous', 'BEAVER-ambiguous')
$revision = 'abe8c1493371369031bcb1e02acb754cf4e162fa'
$beaver = 'BEAVER-ambiguous'
python -B analysis/edbt2027/paraphrase_extension.py generate --dataset @datasets --work-dir $study
python -B analysis/edbt2027/paraphrase_extension.py align-archive --dataset $beaver --work-dir $study
python -B src/DB_retrieval/iterative_jar/iterative_jar_k1.py run --dataset-dir "datasets/$beaver" --decompositions "$study/archive_replays/$beaver.decompositions.json" --output "$study/archive_replays/$beaver.json" --cache-dir "$study/jar_cache" --device cuda --revision $revision
foreach ($dataset in $datasets) {
    $wordings = "$study/wordings/$dataset.json"
    $extra = @()
    if ($dataset -eq $beaver) {
        $extra = @('--original-decompositions', "$study/archive_replays/$beaver.decompositions.json",
                   '--original-replay', "$study/archive_replays/$beaver.json")
    }
    python -B analysis/edbt2027/paraphrase_evaluation.py --dataset $dataset --paraphrases $wordings --output-dir "$study/hybrid/$dataset" --resolve-identical-clones
    python -B analysis/edbt2027/iterative_jar_paraphrases.py prepare --dataset $dataset --paraphrases $wordings --hybrid-dir "$study/hybrid" --output-dir "$study/jar/$dataset" @extra
    python -B analysis/edbt2027/paraphrase_extension.py decompose --dataset $dataset --work-dir $study
    python -B src/DB_retrieval/iterative_jar/iterative_jar_k1.py run --dataset-dir "$study/jar/$dataset" --decompositions "$study/jar/$dataset/decompositions.json" --output "$study/jar/$dataset/jar_predictions.json" --cache-dir "$study/jar_cache" --device cuda --revision $revision
    python -B analysis/edbt2027/iterative_jar_paraphrases.py report --dataset $dataset --paraphrases $wordings --hybrid-dir "$study/hybrid" --output-dir "$study/jar/$dataset" @extra
    python -B analysis/edbt2027/paraphrase_residuals.py --dataset $dataset --pairs "$study/jar/$dataset/paired_predictions.json" --output-dir "$study/$dataset"
}
foreach ($dataset in @('SPIDERdev1.0-ambiguous', 'ARCHER-ambiguous')) {
    $previous = "results_EDBT2027/paraphrases/runs/paraphrase_jar_2026-12-02/$dataset"
    python -B analysis/edbt2027/paraphrase_residuals.py --dataset $dataset --pairs "$previous/paired_predictions.json" --archive-replay "$previous/archive_replay.json" --output-dir "$study/$dataset"
}
```

The optional tie rule used above chooses the lexicographically first clone
within groups that have identical inputs to Hybrid-DB. The original, paraphrase,
and archive comparisons all use that rule. The raw IDs remain available in the
paired predictions.

The audit compares each clone's indexed top values with those of its two
siblings. A value's character 4-grams are considered distinctive when they
occur in the gold BM25 documents and in neither sibling's documents.
`exact` denotes a complete normalized value match. `char4_only` denotes a
match through the character 4-grams alone. The remainder is `no_residual`.
This is a measure of indexed value evidence. For an original–paraphrase
comparison, the paraphrase assigns the group and both wordings use that
denominator. The `lost_residual` group further requires a match in the original.
All groups use the archived Iterative-JAR originals.

## DBCopilot database retrieval

The runner adapts the released DBCopilot code to five standard and five
ambiguous catalogs. Spider dev and ARCHER also have paraphrase workloads that
use the same checkpoint as their original questions. BIRD train provides only
the sampling distributions for table and column counts. The benchmark question
text and its gold database are used for prediction and scoring respectively.

The expected asset root is `results/edbt2027/dbcopilot/assets`. It contains the
following versions, downloaded before running the experiment.

| Asset folder | Source and revision |
|---|---|
| `upstream` | `tshu-w/DBCopilot` at `17a75d46008e1935854b4f03bece8cf6079797ab` |
| `questioner` | `wangtianshu/schema-questioner` at `c37518028509ccb962e0ce2d9ef5e131f88270e3` |
| `t5-base` | `google-t5/t5-base` at `a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1` |
| `python` | `accelerate==1.6.0`, `sentencepiece==0.2.0`, `wordninja==2.0.0` |

The local run uses PyTorch 2.6.0+cu118 and Transformers 4.50.3. The checkpoint
and evaluation manifests preserve input hashes and resolved settings.

For fresh asset preparation, clone the upstream repository at the recorded
revision and download both Hugging Face model snapshots to the above directories
using `huggingface_hub.snapshot_download(repo_id=..., revision=..., local_dir=...)`.
Install the three listed Python packages into the compatible experiment
environment or the `python` asset directory. The training scripts run with
offline model loading after assets have been prepared.

```powershell
python -B analysis/edbt2027/dbcopilot_evaluation.py --dataset all --stage prepare --output-dir results/edbt2027/dbcopilot/paper_protocol
python -B analysis/edbt2027/dbcopilot_evaluation.py --dataset all --output-dir results/edbt2027/dbcopilot/paper_protocol
```

Pass an explicit list of dataset IDs to process only those catalogs, in the
given order. For the two Spider dev runs:

```powershell
python -B analysis/edbt2027/dbcopilot_evaluation.py --dataset SPIDERdev1.0 SPIDERdev1.0-ambiguous --output-dir results/edbt2027/dbcopilot/paper_protocol
```

The default run synthesizes 100,000 questions per catalog and fine-tunes one
T5-base router for 20 epochs with batch size 32, AdamW, and a linear schedule
starting at 5e-5. The synthetic validation split is 10%. BF16 training is used
on the local GPU. Repeating the same command validates the input manifests,
resumes synthesis and inference from their completed prefixes, and resumes
training from the latest intact checkpoint. An operating-system lock admits
a single writer per output directory. New CUDA training runs use activation
checkpointing to reduce GPU memory use while retaining the training batch size.
If a generation batch exhausts GPU memory, synthesis or inference retries it in
smaller chunks. Independent catalogs are attempted when a previous catalog fails.

The adaptation reuses the upstream converter for schemas, graph construction,
DFS serialization, the text and schema collators, and constrained decoding.
The released converter fills missing foreign keys via matching column names
and primary keys. The paper describes an additional overlap-based join
heuristic. The results here use the graph from the released converter. Random
walks use a stable graph traversal order, and BIRD train statistics replace
the upstream script's pooled training and test metadata when selecting counts.
The public questioner was trained with Spider and BIRD training data. The
reports flag Spider train and its ambiguous derivative as overlapping one
of those source datasets.

Two engineering checks use 320 synthetic samples and one epoch, with all
original and paraphrased questions for Spider dev ambiguous and ARCHER
ambiguous. Their outputs are in `results/edbt2027/dbcopilot/verification`.
Use these checks for pipeline verification and throughput estimates. The
paper-budget experiment writes its own outputs under `paper_protocol`.

The runner saves all ten candidate schema sequences per question. Database
rank preserves the first occurrence of each DB in the generated sequences.
The evaluation records the constraint-decoder revision. The adapter removes
the table separator when the current schema has exhausted its reachable
tables. The original constraint otherwise permits a separator in this state
and can leave the next decoding step with an empty set of allowed tokens.
`summary.json` reports top-1 and top-5 database recall, family accuracy for
ambiguous datasets, and paired prediction changes where applicable.
The evaluation reconstructs the DB ranks from the archived sequences and checks
the alignment and metrics before writing a catalog summary. `audit.json`
records the checksums of the scored predictions. `matrix.csv` includes the
training budget and audit status and is updated after each completed catalog.
Archived Hybrid-DB originals are included when the order, question IDs, text
and gold database match.

Run the independent campaign audit against the completed catalog summaries.
Add `--export` after all ten catalogs have finished to write
`verified_comparison.csv` with the twelve aligned test conditions.

```powershell
python -B analysis/edbt2027/audit_dbcopilot_campaign.py --output-dir results/edbt2027/dbcopilot/paper_protocol --export
```

## Revision priority 2

The [priority 2 report](../../results_EDBT2027/priority2_report.md) documents the measured and
estimated efficiency results, the DBCopilot clone audit, and SQL workload
profiles. The SQaLE3 profiling command streams the archived catalog and builds
the index on a small family sample. The historical full run supplies the
aggregate batch duration. DBCopilot audit and workload profiling use only the
existing artifacts and the SQL texts.

```powershell
$out = 'results/edbt2027/priority2'
python -B analysis/edbt2027/sqale_efficiency_profile.py --output-dir $out
python -B analysis/edbt2027/dbcopilot_priority2.py --output-dir $out
python -B analysis/edbt2027/workload_filter_profile.py --output-dir $out
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
python -B analysis/edbt2027/catalog_description_cost.py inventory --output-dir $out
```

Run the next two commands sequentially in the Bedrock-capable environment.
The latency campaign uses the baseline's complete catalog prompt and records
one wall-clock observation per request. The description measurements sample
the catalog's prompt-size strata and estimate one successful call per family.
Both live commands keep resumable request journals.

```powershell
python -B analysis/edbt2027/catalog_llm_latency.py --output-dir "$out/catalog_llm" --count 50
python -B analysis/edbt2027/catalog_description_cost.py measure --output-dir $out
```

In the Hybrid-DB GPU environment, use the completed LLM journal to reproduce
the 150 paired local timings:

```powershell
python -B analysis/edbt2027/catalog_hybrid_latency.py --journal "$out/catalog_llm/requests.jsonl" --output-dir $out
```

### SQaLE3 family diagnostics

Run this offline analysis from the repository root with Python 3.11 or later.
It uses only the standard library and the four versioned inputs under
`results_EDBT2027/sqale/`. It verifies their Git object IDs against the
revision recorded in the [summary](../../results_EDBT2027/sqale/family_diagnostics/summary.json).

```powershell
python -B analysis/edbt2027/sqale_family_diagnostics.py --output-dir results/edbt2027/sqale_family_diagnostics
```

The script joins `full/predictions.csv` and `full/family_errors.csv` by
`question_id`, checks the gold SQL against the catalog in `inputs/`, and
recomputes family similarities and both reference rates. The
[report](../../results_EDBT2027/sqale/family_diagnostics/report.md) defines
the error groups and links the per-question CSV and aggregate JSON.
Run `python -B analysis/edbt2027/verify_archive.py` to compare both regenerated
artifacts with the archive, including the similarity scores.

### Full SQaLE3 and table-description preparation

The full-catalog audit uses the same dense texts, encoder, query preprocessing,
BM25 parameters, top-table aggregation and fusion weights as Hybrid-DB. Its
inverted BM25 index computes the same score using sparse postings. The dense
encoder inputs are deduplicated by exact text and the vectors are materialized
once per table in a disk-backed matrix. Run the sparse equivalence check before
building the index. The corpus, embeddings and sparse score matrix are
checkpointed so a resumed run can reuse completed stages.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$out = 'results/edbt2027/sqale_full_reproduction'
python -B analysis/edbt2027/sqale_full_audit.py validate-small
python -B -u analysis/edbt2027/sqale_full_audit.py run --output-dir $out --latency-questions 24
python -B analysis/edbt2027/sqale_full_audit.py report --output-dir $out
python -B analysis/edbt2027/sqale_full_audit.py compare-small --output-dir $out
```

For table descriptions, the estimator uses the project's table-description
prompt and response validator. It partitions large schemas by tables, generates
each family's descriptions only once, and samples requests in three prompt-size
strata. The ledger contains actual token usage, durations and returned
descriptions. Catalog totals are projections from the sampled requests.

```powershell
$env:PYTHONUTF8 = '1'
$out = 'results/edbt2027/table_description_cost'
python -B analysis/edbt2027/catalog_table_description_cost.py inventory --output-dir $out
python -B analysis/edbt2027/catalog_table_description_cost.py measure --output-dir $out --budget-usd 2
python -B analysis/edbt2027/catalog_table_description_cost.py verify --output-dir $out
```

Archived results and copy-ready reports are in the
[full SQaLE3 audit](../../results_EDBT2027/sqale/full/report.md) and the
[table-description study](../../results_EDBT2027/efficiency/table_descriptions/report.md).

For the 21 within-family errors on ambiguous BIRD dev, the
[diagnostic audit](../../results_EDBT2027/workload/bird_within_family_errors/report.md)
recomputes table-level scores and inspects the actual split-column values in
the SQLite clones. Its reproduction command and per-question evidence are
included in the report.

### Hybrid-DB optimization comparison

The [main retriever](../../src/DB_retrieval/DB_extractor.py) and the paired
benchmark share the sparse index, exact-text embedding reuse and scoring code.
The SQaLE3 audit uses the same sparse implementation with disk-backed vectors.
For prediction checks, run the [retrieval commands](../../README.md#5-run-and-evaluate-database-retrieval)
with `--check-archive`. To reproduce the timings, use a fresh output directory
when moving between code revisions. The audit checks the retriever source hash
before resuming a partial index build.

With the same local CUDA environment, run the paired comparison of the original
and optimized implementations on the ten smaller catalogs.

```powershell
python -B analysis/edbt2027/hybrid_optimization_comparison.py --output-dir results/edbt2027/hybrid_optimization_comparison
```

The [optimization report](../../results_EDBT2027/sqale/optimization/report.md)
includes the agreement with the archived predictions for all eleven catalogs.

For the final optimized 20–140 database curve and the paired catalog-wide LLM
comparison, use the same archived workloads and LLM requests:

```powershell
python -B analysis/edbt2027/optimized_efficiency.py --output-dir results/edbt2027/optimized_efficiency_followup_replay --repeats 3
```

See the [follow-up report](../../results_EDBT2027/efficiency/optimized_followup/report.md).

### Downstream SQL generation

See [the downstream protocol](downstream/README.md) and its
[token and cost analysis](../../results_EDBT2027/downstream/linking_tokens/report.md).
