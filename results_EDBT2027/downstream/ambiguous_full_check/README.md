# Full schema vs. R on the gold clone

We reused the SQL generated from the complete schema for the same 188 questions as
the [R replay](../ambiguous_replay/README.md). Each prediction and its gold SQL
ran on the same gold SQLite clone. The original-database column shows the archived
full-schema executions on the original databases for these questions only.

| Dataset | Full, original database | Full, gold clone | R, gold clone |
|---|---:|---:|---:|
| Spider dev | 25/34 | 25/34 | 26/34 |
| BIRD dev | 37/126 | 38/126 | 41/126 |
| ARCHER | 4/28 | 4/28 | 7/28 |
| Total | 66/188 (35.11%) | 67/188 (35.64%) | 74/188 (39.36%) |

The full-schema clone run yielded 67 matches, 120 different results and one SQL
error. The [per-question records](predictions.jsonl) include the original source
index, clone, SQL, execution status and paired correctness flags. The comparison
holds database selection fixed and measures the effect of the schema supplied
to the generator. See the [offline replay instructions](../../../analysis/edbt2027/downstream/README.md#full-schema-vs-r-on-the-gold-clone).
