# SQaLE3: family errors, channel fusion and table names

This analysis follows up on [the full-catalog audit](../full/report.md) for
Section 5.4 and M2. Each question counts once, including repeated gold families.
Hybrid-DB selected the right **family** on 1,880 of 4,281 questions (43.91%)
and the exact **clone** on 1,731 (40.43%). The following comparisons use family
accuracy. The three clones in each family share the same physical table names.

## Where the system misses the family

The groups below partition the 2,401 errors of the full system. Each channel
ranks a family by its highest-scoring clone. Ranks use the archived database-ID
tie break. The three single channels are database descriptions, dense table
retrieval and BM25. The two table channels are dense retrieval and BM25.

| Evidence for the gold family | Errors | Median fused rank | Recovered by dense + BM25 | Missed by all three pairs |
| --- | ---: | ---: | ---: | ---: |
| At least one single channel ranks it first | 506 | 3 | 227 | 177 |
| No single ranks it first, but a table channel ranks it in the top 10 | 829 | 7 | 90 | 698 |
| No single ranks it first and both table channels rank it outside the top 10 | 1,066 | 81 | 1 | 1,058 |
| **All family errors** | **2,401** | **14** | **318** | **1,933** |

In the last group, 1,058/1,066 errors (99.25%) persist across all single
channels and pairs. Descriptions + BM25 recover seven cases and dense + BM25
recovers one. Across all errors, 1,756/2,401 (73.14%) persist across all six
ablations. These counts apply to the [tested channel combinations](../full/channel_ablation.csv)
with the published relative weights. Each row represents a question, so a
question recovered by several alternatives counts once in the union.

Conversely, the full system succeeds on 148 questions where all three single
channels fail (`fusion_only`). In 19 of those questions all pairs also fail.

## Removing database descriptions

| Full Hybrid-DB | Dense + BM25 correct | Dense + BM25 wrong | Total |
| --- | ---: | ---: | ---: |
| Correct family | 1,750 | 130 | 1,880 |
| Wrong family | 318 | 2,083 | 2,401 |
| Total | 2,068 | 2,213 | 4,281 |

Using dense tables and BM25 with weights 2/3 and 1/3 gains 318 correct families
and loses 130, a net gain of 188/4,281 (+4.39 percentage points, from 43.91%
to 48.31%). These are paired outcomes on the same questions. The difference
is computed before rounding the two percentages.

## Lexical similarity between the gold and predicted families

In **1,213/2,401 errors (50.52%)**, the predicted family is among the closest
tenth of alternatives by table-name similarity. The mean reference rate is
**15.23%** when accounting for how often each family is predicted on errors,
or **9.87%** under uniform selection. Of the 1,213 close predictions, 1,011
share no complete table name with the gold SQL. The comparison measures lexical
similarity across the catalog. It cannot establish the cause of an error.

- Start with all physical table names, including empty tables. Split CamelCase
  and punctuation, case-fold and retain distinct alphabetic tokens of length
  at least two per family. Each token has weight `1 + ln(3647 / (1 + df))`,
  where `df` counts families containing that token.
- Compute cosine similarity against the other 3,645 families and round to
  12 decimals. Keep similarities strictly above the 365th highest score.
  Ties crossing the cutoff are excluded together, leaving at most 364 neighbors.
  `neighbor_rank` counts alternatives at least as similar as the prediction.
  This ranking is independent of the question and distinct from retrieval rank.
- For each error with gold family g, count each family's occurrences as an
  incorrect prediction over all 2,401 errors. The weighted reference sums
  these counts over the neighbors of g and divides by 2,401 minus the count
  of g. The uniform reference divides the number of neighbors by 3,645.
  Average each reference over questions, including repeated gold families.

## Other families with the same required table names

A competitor is another family containing every physical table name used by the
gold SQL, ignoring case. The extractor handles the SQL conventions in the pinned
workload, excludes CTE references and checks that every query uses its family's
split table. The comparison tests name coverage only. Columns and contents may
differ even when names match.

| Gold SQL | With a competitor | Without a competitor |
| --- | ---: | ---: |
| One table | 368/1,071 (34.36%) | 542/1,088 (49.82%) |
| Multiple tables | 102/348 (29.31%) | 868/1,774 (48.93%) |
| **All questions** | **470/1,419 (33.12%)** | **1,410/2,862 (49.27%)** |

Only 123 of the 2,401 predicted wrong families contain **all** the required
table names. The presence of a competitor and the choice of that competitor
are separate events.

## Evidence and reproduction

[Per-question CSV](by_question.csv) · [Summary JSON](summary.json) ·
[Offline script](../../../analysis/edbt2027/sqale_family_diagnostics.py)

The CSV joins the predictions and family errors by `question_id`. The `gold`
and `pred` columns contain family IDs. The binary ablation columns indicate
correct families. The `clone_hit` field checks the exact database. Error ranks,
similarities and reference probabilities are blank on correct family selections.
The `no_single` subgroup in the JSON combines the last two error groups.

The M2 diagnostic uses the predictions, ranks, catalog metadata and gold
questions from revision `29baae9`. From the repository root, run:

```powershell
python -B analysis/edbt2027/sqale_family_diagnostics.py
```

The script verifies the four input Git object IDs, recomputes the diagnostics
offline and writes to `results/edbt2027/sqale_family_diagnostics/`.
The versioned CSV and JSON use UTF-8 with LF line endings.
