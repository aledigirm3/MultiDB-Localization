# SQL execution after database selection

We matched the 188 ambiguous questions to the original R arm by source database, question text and gold SQL. Each key resolved to a single archived prediction. The table names, columns, types, primary keys and foreign keys of each clone were checked against its original schema.

We ran the gold SQL on the gold clone and compared its result to R on each chosen SQLite clone. Gold in the table denotes R executed on the gold clone. All methods use the execution rules of the [downstream experiment](../../../analysis/edbt2027/downstream/README.md). Hybrid-DB and Iterative-JAR use the original paper rankings. DBCopilot uses the original-wording top-1 predictions.

| Benchmark | Gold database + R | Hybrid-DB + R | Iterative-JAR + R | DBCopilot + R |
|---|---:|---:|---:|---:|
| Spider dev | 26/34 | 26/34 | 7/34 | 4/34 |
| BIRD dev | 41/126 | 36/126 | 15/126 | 26/126 |
| ARCHER | 7/28 | 6/28 | 3/28 | 2/28 |
| All | 74/188 (39.36%) | 68/188 (36.17%) | 25/188 (13.30%) | 32/188 (17.02%) |

| Retriever | Correct SQL output with wrong clone in correct family | Correct SQL output with wrong family |
|---|---:|---:|
| Hybrid-DB | 0/24 | 0/2 |
| Iterative-JAR | 0/110 | 0/4 |
| DBCopilot | 0/113 | 0/3 |
| All retrieval decisions | 0/247 | 0/9 |

The three methods made 564 retrieval decisions. Among the 256 incorrect selections (161 distinct questions), 249 produced a different result, four produced a SQLite error and three produced no SQL because linking returned an empty schema. Across the nine wrong-family selections, four returned a different result, two produced a SQL error and three had an empty schema. All failures remain in the denominator. The two error categories are disjoint.

For wrong families, we shared generation across methods selecting the same schema for the same question. The nine decisions correspond to seven distinct question–schema pairs. For two Spider questions, the original archived R selections already targeted the incorrectly selected schema. We regenerated SQL on those selections. For five BIRD questions we reran R on the selected schema. Three returned an empty schema and two proceeded to SQL generation. The [ledger](usage.json) records the 11 additional Bedrock calls.

The [predictions](predictions.jsonl) cover all 752 question–condition pairs. The [summary](summary.csv) separates both error categories, and [regenerated selections and SQL](regenerated.json) preserve the wrong-family inputs for offline replay.

~~~powershell
python -B analysis/edbt2027/downstream/ambiguous_replay.py --output-dir results/edbt2027/downstream/replay_ambiguous_offline
~~~

Run from the repository root with the ambiguous SQLite clones installed. For a fresh Bedrock experiment use a new local output directory and pass `--generate --budget-usd 0.25`. The replay compares against each question's gold clone and uses read-only SQLite access.
