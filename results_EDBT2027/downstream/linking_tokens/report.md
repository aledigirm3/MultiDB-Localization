# Token input dello schema linking e della generazione SQL

L'esperimento usa 3.086 domande sui tre benchmark standard. R e SR usano una chiamata few-shot per selezionare le tabelle e una per selezionare gli attributi delle tabelle scelte. DIN-SQL adattato usa una sola chiamata few-shot per produrre gli schema link da schema completo, foreign key e domanda.

Il prompt di sistema della selezione delle tabelle contiene 1.177 token. I prompt di sistema per gli attributi R e SR contengono rispettivamente 723 e 884 token. Le istruzioni e gli esempi di DIN-SQL adattato contengono 4.367 token, prima di aggiungere lo schema della domanda.

| Condizione | Selezione tabelle | Selezione attributi | Linking unitario | Token linking totali | Token generatore SQL | Token input complessivi |
|---|---:|---:|---:|---:|---:|---:|
| Schema completo | 0 | 0 | 0 | 0 | 2.061.239 | 2.061.239 |
| R | 5.250.331 † | 3.032.624 † | — | 8.282.955 † | 720.436 | 9.003.391 † |
| SR | 5.250.331 † | 3.529.148 † | — | 8.779.479 † | 830.872 | 9.610.351 † |
| DIN-SQL adattato | — | — | 14.652.598 | 14.652.598 | 643.696 | 15.296.294 |

| Condizione | Chiamate di linking | Media token di linking per domanda | Media token complessivi per domanda |
|---|---:|---:|---:|
| Schema completo | 0 | 0 | 667,9 |
| R | 6.170 | 2.684,0 † | 2.917,5 † |
| SR | 6.170 | 2.844,9 † | 3.114,2 † |
| DIN-SQL adattato | 3.086 | 4.748,1 | 4.956,7 |

† Per R e SR abbiamo ricostruito i prompt con il tokenizer GPT-OSS usando le 3.006 selezioni archiviate e le 80 ricalcolate. Per queste ultime, i log riportano l'uso effettivo di token. Tutte le 240 chiamate di riselezione mostrano esattamente 71 token aggiunti dal servizio rispetto alla tokenizzazione del contenuto. Questo overhead è stato applicato alle chiamate ricostruite. I valori per R e SR rappresentano una ricostruzione stimata delle chiamate storiche di linking. I token DIN-SQL e quelli di generazione SQL derivano dai log Bedrock. In due domande la selezione delle tabelle restituisce NONE e si salta la chiamata degli attributi R/SR.

Il costo della selezione delle tabelle è condiviso dall'implementazione dell'esperimento R/SR e incluso separatamente in ciascuna condizione per confrontare le rispettive pipeline complete. I totali iniziano dal database gold, come nell'esperimento downstream.

## Token input, output e costo dello schema linking

| Condizione | Chiamate per domanda | Chiamate totali | Token input | Input medio per chiamata | Token output | Output medio per chiamata | Costo (USD) |
|---|---|---:|---:|---:|---:|---:|---:|
| Schema completo | 0 | 0 | 0 | — | 0 | — | 0,00 |
| R † | 2 (tabelle + attributi) | 6.170 | 8.282.955 | 1.342,5 | ≈ 2.412.000 | ≈ 390,9 | ≈ 3,56 |
| SR † | 2 (tabelle + attributi) | 6.170 | 8.779.479 | 1.422,9 | ≈ 2.983.000 | ≈ 483,4 | ≈ 4,11 |
| DIN-SQL adattato | 1 (tabelle + attributi insieme) | 3.086 | 14.652.598 | 4.748,1 | 1.350.523 | 437,6 | 4,00 |

## Token input, output e costo della generazione SQL

| Condizione | Chiamate totali | Token input | Input medio per chiamata | Token output | Output medio per chiamata | Costo SQL (USD) | Costo linking + SQL (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Schema completo | 3.086 | 2.061.239 | 667,9 | 1.021.994 | 331,2 | 1,22 | 1,22 |
| R | 3.084 | 720.436 | 233,6 | 979.293 | 317,5 | 0,92 | ≈ 4,48 |
| SR | 3.084 | 830.872 | 269,4 | 1.006.766 | 326,4 | 0,96 | ≈ 5,07 |
| DIN-SQL adattato | 3.083 | 643.696 | 208,8 | 944.610 | 306,4 | 0,87 | 4,87 |

I costi sono calcolati con la tariffa usata nell'esperimento per GPT-OSS-120B su Bedrock (0,20 USD per milione di token input e 0,79 USD per milione di token output). I conteggi per DIN-SQL e per il generatore SQL provengono direttamente dai log di utilizzo del servizio. I costi combinati coprono schema linking e generazione SQL a partire dal database gold.

† I token output storici di R/SR sono stimati a partire dalle selezioni archiviate e dalle 240 chiamate misurate sulle 80 domande con database predetto errato. Per ogni dataset e fase, si tokenizza la lista normalizzata delle selezioni e si calcola lo scarto medio rispetto ai token output contabilizzati da Bedrock sulle chiamate misurate. Lo scarto include ragionamento e differenze di formato e post-processing. Si somma questo scarto medio alla dimensione delle selezioni archiviate per stimare il consumo delle chiamate storiche. Le 80 domande costituiscono un campione non casuale, perciò l'estrapolazione del costo R/SR va considerata indicativa.

[Dettaglio per fase](stages.csv)
[Token ricostruiti per domanda](per_question.csv)
[Dimensione dei prompt statici](static_prompt_tokens.json)
[Calibrazione dei token output](output_calibration.csv)
