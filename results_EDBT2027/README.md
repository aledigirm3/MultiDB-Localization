# EDBT 2027 revision results

This is the versioned experimental record for the EDBT revision. The executable
protocols are in [analysis/edbt2027](../analysis/edbt2027/README.md). Historical
paper results remain in their original `results_*` directories.

| Study | Archived evidence |
| --- | --- |
| Retrieval latency and preparation costs | [Optimized scalability and catalog-wide LLM comparison](efficiency/optimized_followup/report.md), [initial Hybrid-DB and Iterative-JAR runs](efficiency/initial/), [database-description estimates](efficiency/priority2/), [table-description costs](efficiency/table_descriptions/report.md) |
| Fusion weights and BM25 | [Cached channel scores and all 231 weight combinations](sensitivity/weight_grid/), [BIRD validation inputs](sensitivity/birdtrain_validation/), [shared family descriptions](sensitivity/description_family/report.md) |
| Paraphrases | [Final results on all 838 pairs](paraphrases/point2/report.md), [per-run predictions, prompts and decompositions](paraphrases/runs/) |
| DBCopilot | [Ten catalogs and twelve evaluation conditions](dbcopilot/paper_protocol/verified_comparison.csv), [predictions, training manifests and synthetic corpora](dbcopilot/paper_protocol/), [clone routing and timing audit](dbcopilot/clone_audit/) |
| SQaLE3 | [Full family-error, ablation and efficiency audit](sqale/full/report.md), [family errors, fusion and table-name similarity](sqale/family_diagnostics/report.md), [exact input fingerprints](sqale/inputs/source_files.json), [optimized retrieval comparison](sqale/optimization/report.md) |
| SQL execution on 188 ambiguous questions | [R with gold and predicted databases](downstream/ambiguous_replay/README.md), [full schema vs. R on gold clones](downstream/ambiguous_full_check/README.md) |
| SQL generation | [Execution accuracy and per-question predictions](downstream/point4/full/), [token and cost analysis](downstream/linking_tokens/report.md), [protocol](../analysis/edbt2027/downstream/README.md) |
| Workload selection and clone errors | [Filter statistics](workload/workload_profile.csv), [BIRD primary / secondary / residual groups](workload/bird_clone_groups.csv), [BIRD within-family error diagnosis](workload/bird_within_family_errors/report.md) |

The [priority 2 report](priority2_report.md) retains the combined report. Its
early SQaLE3 sample estimates are historical; the full-catalog measurement in
the SQaLE3 report is the final efficiency result. The revised paraphrase report
uses the archived original decompositions, including ARCHER 14/28.

## Verify the archived results

From the repository root, using Python 3.12 and NumPy:

```powershell
python -B analysis/edbt2027/verify_archive.py
python -B analysis/edbt2027/audit_dbcopilot_campaign.py --output-dir results_EDBT2027/dbcopilot/paper_protocol --archive-only
python -B analysis/edbt2027/dbcopilot_priority2.py --campaign results_EDBT2027/dbcopilot/paper_protocol --output-dir results/edbt2027/verify/dbcopilot
```

The first command verifies the exact archive bytes and recomputes the SQaLE3
and optimization counts, the paraphrase subgroup counts, SQL execution scores
and logged token totals, and the weight grids from their cached score matrices.
The DBCopilot audit validates the synthetic-data hashes, recorded model hashes,
candidate sequences, predictions and test alignment; the full mode with the
original local campaign additionally hashes the actual router weights.

The offline token reconstruction needs the original benchmark inputs and the
pinned GPT-OSS tokenizer. See the [SQL reproduction instructions](../analysis/edbt2027/downstream/README.md).

## Reproduce the experiments

Use the [repository setup and benchmark preparation](../README.md) and
[dataset sources](../datasets/README.md). SQLite files are local inputs and
must be restored from the original benchmark distributions. The SQaLE3 source
and ambiguous datasets remain local; archived fingerprints identify the exact
files and the compressed question and clone metadata snapshots identify the
evaluated workloads. The SQaLE3 builder and ambiguous construction are described
in the repository setup. The original model and description caches are retained.

The measured GPU environment was Windows, Python 3.12.7, a Ryzen 7 5800X,
32 GB RAM and an RTX 3080 with 10 GB VRAM. Use the versions recorded in the
individual manifests; the common local versions were PyTorch 2.6.0+cu118,
Transformers 4.50.3, sentence-transformers 4.0.2, NumPy 1.26.4,
SciPy 1.13.1, rank-bm25 0.2.2, nltk 3.9.1, sqlglot 27.21.0 and psutil 5.9.0.
Bedrock campaigns used Botocore 1.40.19 and GPT-OSS-120B in `eu-central-1`.
The BGE revision was `d4aa6901d3a41ba39fb536a557fa166f842b0e09`, Contriever
`abe8c1493371369031bcb1e02acb754cf4e162fa`, and the GPT-OSS tokenizer
`b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. Use the recorded revisions when
preparing the local Hugging Face caches and run offline for retrieval replay.

- **Sensitivity:** the archived BIRD validation dataset has the retrieval
  inputs needed for scoring. Build its SQLite clones from BIRD train when
  reproducing the construction. The archived score matrices permit the
  weight-grid replay without encoding.
- **Paraphrases:** reuse the exact archived wordings and decomposition logs
  for matched comparisons; the generation commands reproduce the protocol.
- **DBCopilot:** restore the upstream checkout and pinned public model snapshots
  listed in the [DBCopilot protocol](../analysis/edbt2027/README.md#dbcopilot-database-retrieval).
  The ten compressed `synthetic.jsonl.gz` files contain the exact generated
  training inputs. Decompress each into a fresh matching catalog run directory
  as `synthetic.jsonl`, copy its `synthetic_summary.json`, `synthesis_manifest.json`,
  and `train_manifest.json`, and use `--stage train`, followed by `--stage evaluate`.
  The router models and training checkpoints are preserved in the original
  local campaign. The public questioner overlaps Spider train; see the report.
- **SQL:** every logged response is versioned as JSONL; the original resumable
  SQLite checkpoint remains local. The downstream instructions distinguish
  measured usage from the historical R/SR estimates.
- **SQaLE3:** the three normalized matrices and dense/index arrays remain local
  in `results/edbt2027/sqale_full/`. The versioned `verification.json` records
  matrix hashes. The `report` command can recompute the ablations from those
  matrices and `run` can rebuild from the input catalog.

The [local artifact inventory](local_artifacts.csv) records the paths and byte
sizes of the original experiment workspace at the time of organization. Preserve
that workspace or back it up separately to retain the exact trained weights,
large arrays, SQLite clones and resumable checkpoints. LLM services and GPU
training can introduce variation in new runs; the archived predictions and
usage ledgers preserve the observed results. Timing observations are hardware-
and service-dependent.
