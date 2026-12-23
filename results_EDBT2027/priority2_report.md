# Revisioni EDBT · Priorità 2

## 3. Efficienza (R1)

### Hybrid-DB su SQaLE3

**Aggiornamento del 17 dicembre 2026.** Il profiling sul catalogo completo è stato completato, con una latenza mediana di 1,788 s, p95 di 2,206 s, indice serializzato di 5,72 GiB e costruzione in 45 min 17 s. Sono state riprodotte tutte le 4.281 predizioni archiviate. Per il nuovo metodo di costruzione dell'indice, l'ablation dei canali e l'analisi dei ranghi, consultare il [report completo SQaLE3](sqale/full/report.md). Le misure e le proiezioni seguenti documentano il precedente campione.

Il catalogo ambiguo comprende **10.938 database, 3.646 famiglie e 1.288.407 tabelle**. Abbiamo fatto una singola lettura dei documenti già archiviati per verificare questi conteggi. Il profiling usa 27 cloni in 9 famiglie, tre per fascia di numero di tabelle, e 24 domande cronometriche. Il tempo online va dalla domanda al DB ID su catalogo pronto e include l’encoding della domanda.

| Misura | Campione SQaLE3, 27 DB e 2.886 tabelle | Catalogo intero, 10.938 DB e 1.288.407 tabelle |
|---|---:|---:|
| Vettori dense, descrizioni e tabelle | 11,38 MiB | 4,96 GiB, calcolati da numero e dimensione dei vettori float32 |
| Indice, vettori e BM25 con mappature | 14,21 MiB | ≈6,19 GiB, stimando la parte BM25 dal campione |
| Costruzione indice | 13,45 s | ≈100 min, proiezione lineare per componente dal campione |
| Latenza mediana e p95 a catalogo pronto | 43,4 ms / 59,9 ms | Misura isolata assente dal log storico |
| Tempo registrato dal run completo | — | 26 h 41 min per 4.281 domande, 22,44 s/domanda ammortizzati |

Il run storico include il caricamento, la preparazione e l’intero workload. Il tempo ammortizzato include queste fasi e non corrisponde a una misura di latenza a indice pronto. Le proiezioni usano il rapporto di numero di tabelle per l’encoding delle tabelle, BM25 e mappature, e il rapporto di numero di database per le descrizioni. La proiezione di dimensione somma i 4,96 GiB dei vettori alla parte BM25 estrapolata. I documenti sorgente da 3,80 GiB e il modello di embedding sono conteggi separati. La lettura sequenziale dei documenti del catalogo intero ha richiesto 245,8 s.

[Misure SQaLE3](sqale/sample/sqale_efficiency.json) · [Latenze sul campione](sqale/sample/sqale_sample_latencies.csv)

### Latenza del baseline LLM sull’intero catalogo

**Aggiornamento:** le misure sotto usano Hybrid-DB originale. Il [nuovo confronto ottimizzato](efficiency/optimized_followup/report.md) usa gli stessi input e le stesse richieste LLM ed è il risultato finale da riportare insieme alla nuova curva 20–140.

Per ciascuno dei tre cataloghi abbiamo misurato Hybrid-DB su RTX 3080 e GPT-OSS-120B su Bedrock Francoforte sulle stesse 50 domande. Il baseline riceve il catalogo intero a ogni richiesta. Le misure usano una domanda per volta e includono il tempo dalla domanda al DB ID. L’indice Hybrid-DB è già pronto. Le 150 predizioni Hybrid-DB coincidono con l’archivio.

| Catalogo | DB / tabelle | Domande | Token input mediani LLM | Hybrid-DB mediana / p95 | LLM mediana / p95 | DB corretto Hybrid-DB / LLM |
|---|---:|---:|---:|---:|---:|---:|
| Spider dev | 20 / 81 | 50 | 9.833 | 21,9 / 28,3 ms | 1,03 / 1,57 s | 49/50 (98,0%) / 50/50 (100%) |
| BIRD dev | 11 / 75 | 50 | 37.939 | 21,2 / 22,9 ms | 2,55 / 5,06 s | 50/50 (100%) / 50/50 (100%) |
| Spider train ambiguo | 108 / 822 | 50 | 112.965 | 29,1 / 36,8 ms | 8,00 / 19,63 s | 39/50 (78,0%) / 36/50 (72,0%) |

La mediana del baseline cresce di circa 7,8 volte tra il catalogo più piccolo per numero di token e quello più grande. Su Spider train ambiguo una risposta su 50 non ha prodotto un ID valido. Il costo stimato delle 150 chiamate è 1,64 USD, applicando il listino standard regionale.

[Misure LLM](efficiency/priority2/catalog_llm_summary.csv) · [Risposte per domanda](efficiency/priority2/catalog_llm_requests.jsonl) · [Misure Hybrid-DB](efficiency/priority2/catalog_hybrid_summary.csv) · [Predizioni Hybrid-DB](efficiency/priority2/catalog_hybrid_requests.csv)

### Costo offline delle descrizioni per catalogo

Il costo delle descrizioni di tabella, stimato successivamente per tutti gli 11 cataloghi, è riportato nel [report dedicato](efficiency/table_descriptions/report.md).

Per il retrieval consideriamo le descrizioni dei database. La tabella riporta il costo stimato di **una generazione per famiglia**, con riuso sui tre cloni quando il catalogo è ambiguo. Abbiamo ricostruito gli input dai cataloghi e usato le descrizioni archiviate per la parte visibile dell’output. Le 39 chiamate nuove, scelte in tre fasce di dimensione del prompt, calibrano la durata delle chiamate seriali, i token aggiunti dal servizio e quelli di ragionamento. Su SQaLE3 abbiamo fatto nove chiamate. I totali stimano una singola chiamata per famiglia e usano 0,20 USD per milione di token in input e 0,79 USD in output. [Listino regionale Bedrock](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-central-1/index.json)

| Catalogo | Chiamate (una per famiglia) | Token input stimati | Token output stimati | Tempo seriale stimato | Costo stimato (USD) |
|---|---:|---:|---:|---:|---:|
| Spider dev | 20 | 15.550 | 8.615 | 45,1 s | 0,010 |
| Spider dev ambiguo | 4 | 3.239 | 1.996 | 9,0 s | 0,002 |
| BIRD dev | 11 | 12.101 | 8.315 | 31,3 s | 0,009 |
| BIRD dev ambiguo | 9 | 10.546 | 8.075 | 41,1 s | 0,008 |
| Spider train | 140 | 113.645 | 54.438 | 4,2 min | 0,066 |
| Spider train ambiguo | 36 | 32.998 | 20.429 | 1,4 min | 0,023 |
| ARCHER | 10 | 9.143 | 5.333 | 24,9 s | 0,006 |
| ARCHER ambiguo | 6 | 5.643 | 3.759 | 16,4 s | 0,004 |
| BEAVER | 3 | 28.496 | 20.290 | 1,4 min | 0,022 |
| BEAVER ambiguo | 3 | 28.502 | 14.690 | 54,4 s | 0,017 |
| SQaLE3 ambiguo | 3.646 | 17.376.131 | 17.584.465 | 24,1 ore | 17,367 |

Negli archivi di **Spider dev ambiguo, BIRD dev ambiguo e SQaLE3 ambiguo** è verificato il riuso della descrizione tra cloni. Gli archivi storici di **Spider train, ARCHER e BEAVER ambigui** contengono descrizioni specifiche per clone, rispettivamente 108, 18 e 9. Il CSV riporta anche il costo stimato per queste configurazioni storiche. Tempi e costi dell’intero catalogo sono stime ricostruite, basate sulle chiamate di calibrazione e sugli artefatti salvati.

[Stime per catalogo](efficiency/priority2/description_cost_estimates.csv) · [Chiamate di calibrazione](efficiency/priority2/description_calls.jsonl) · [Piano di campionamento](efficiency/priority2/description_plan.json)

## 4. DBCopilot (R4)

Le metriche sono state ricalcolate sulle predizioni archiviate, con controllo dell’allineamento alle domande e della validità degli ID. **Clone|Family** misura l’accuratezza del clone sulle sole domande in cui DBCopilot ha individuato la famiglia corretta.

| Catalogo ambiguo | DB esatto | Family Accuracy | Clone\|Family | ID DB non validi al primo posto |
|---|---:|---:|---:|---:|
| Spider dev | 8/34 (23,5%) | 33/34 (97,1%) | 8/33 (24,2%) | 0/34 (0,0%) |
| ARCHER | 4/28 (14,3%) | 28/28 (100,0%) | 4/28 (14,3%) | 0/28 (0,0%) |
| BIRD dev | 60/126 (47,6%) | 124/126 (98,4%) | 60/124 (48,4%) | 0/126 (0,0%) |
| Spider train | 52/151 (34,4%) | 137/151 (90,7%) | 52/137 (38,0%) | 0/151 (0,0%) |
| BEAVER | 143/499 (28,7%) | 499/499 (100,0%) | 143/499 (28,7%) | 0/499 (0,0%) |

Gli ID del database sono validi anche in tutte le **8.380 sequenze candidate** dei cinque workload ambigui. I casi con sequenze di tabella incomplete sono conteggiati separatamente nel CSV.

Su Spider dev e ARCHER, il confronto con la scelta casuale ha come riferimento **33,3% a famiglia corretta**, dato che ogni famiglia ha tre cloni. I cloni hanno lo stesso schema visibile a DBCopilot e il router riceve schemi privi dei valori delle righe. Le scelte tra cloni sono sbilanciate. Per esempio, sulle 10 domande della famiglia `world_1` di ARCHER, il gold è quasi sempre `world_1_2` (8/10), mentre il modello sceglie soprattutto `world_1_1` (7/10). Sulle 8 domande `formula_1`, il modello non sceglie mai `formula_1_1`, gold in 4 casi. Il dato sotto il riferimento casuale descrive quindi la selezione del clone, con 33 e 28 domande a famiglia corretta.

### Costo della preparazione DBCopilot

Tutti i cataloghi usano 100.000 esempi sintetici e 20 epoche. I tempi sono minuti.

| Catalogo | Sintesi | Addestramento |
|---|---:|---:|
| Spider dev | ≈41,0 † | ≈148,0 † |
| Spider dev ambiguo | 13,6 | 230,2 |
| ARCHER | 20,9 | 230,1 |
| ARCHER ambiguo | 21,9 | 230,2 |
| BIRD dev | 24,2 | 230,3 |
| BIRD dev ambiguo | 25,3 | 230,3 |
| Spider train | 21,7 | ≈242,6 † |
| Spider train ambiguo | 22,4 | 228,5 |
| BEAVER | 27,5 | 228,8 |
| BEAVER ambiguo | 33,0 | 228,5 |

† Sessioni riprese dal checkpoint. Il tempo è l’intervallo tra gli artefatti d’inizio e fine e può includere pause. Nel CSV è disponibile anche il tempo dell’ultima sessione.

**SQaLE3.** Il protocollo richiede la copertura di tutte le tabelle nei dati sintetici. Il campionatore usa al massimo 6 tabelle per esempio, quindi 100.000 esempi possono coprire al massimo 600.000 tabelle distinte anche senza ripetizioni, a fronte di 1.288.407 tabelle del catalogo. Mantenere lo stesso criterio di copertura richiederebbe almeno 214.735 esempi nel caso ideale, oltre alla preparazione del grafo e al fine-tuning.

[Metriche e tempi](dbcopilot/clone_audit/dbcopilot_catalogs.csv) · [Predizioni](dbcopilot/clone_audit/dbcopilot_predictions.csv) · [Distribuzione delle scelte tra cloni](dbcopilot/clone_audit/dbcopilot_clone_routes.csv)

## 5. Effetto del filtro sui workload (R3)

Abbiamo analizzato le query SQL dei workload standard e ambigui del paper. La prima metrica conta le domande con almeno un predicato `=` o `IN` positivo che confronta una colonna con un letterale testuale. Per le stringhe SQLite in doppi apici, il controllo usa lo schema e gli alias per distinguere i letterali dagli identificativi. Contiamo le tabelle fisiche distinte anche nelle sottoquery e nelle CTE. Join e aggregazioni indicano la presenza di almeno un costrutto SQL del tipo indicato. Ogni cella indica **originale → dopo il filtro**.

| Benchmark | `=` o `IN` su testo | Almeno 2 tabelle | Con join | Con aggregazioni |
|---|---|---|---|---|
| Spider dev | 306/1.034 (29,6%) → 34/34 (100%) | 459/1.034 (44,4%) → 14/34 (41,2%) | 412/1.034 (39,8%) → 10/34 (29,4%) | 547/1.034 (52,9%) → 16/34 (47,1%) |
| BIRD dev | 1.080/1.534 (70,4%) → 126/126 (100%) | 1.171/1.534 (76,3%) → 103/126 (81,7%) | 1.140/1.534 (74,3%) → 98/126 (77,8%) | 663/1.534 (43,2%) → 62/126 (49,2%) |
| Spider train | 2.088/7.000 (29,8%) → 151/151 (100%) | 3.069/7.000 (43,8%) → 84/151 (55,6%) | 2.771/7.000 (39,6%) → 78/151 (51,7%) | 3.270/7.000 (46,7%) → 78/151 (51,7%) |
| ARCHER | 374/518 (72,2%) → 28/28 (100%) | 302/518 (58,3%) → 16/28 (57,1%) | 318/518 (61,4%) → 14/28 (50,0%) | 374/518 (72,2%) → 16/28 (57,1%) |
| BEAVER, confronto allineato | 3.428/3.693 (92,8%) → 419/423 (99,1%) | 3.689/3.693 (99,9%) → 423/423 (100%) | 3.690/3.693 (99,9%) → 423/423 (100%) | 3.671/3.693 (99,4%) → 419/423 (99,1%) |
| SQaLE3 | 25.650/60.803 (42,2%) → 4.280/4.281 (>99,9%) | 23.381/60.803 (38,5%) → 2.122/4.281 (49,6%) | 22.420/60.803 (36,9%) → 2.048/4.281 (47,8%) | 19.455/60.803 (32,0%) → 1.443/4.281 (33,7%) |

Il parser SQL ha classificato 60.803 delle 60.816 query originali SQaLE3. Il profilo completo di BEAVER ambiguo include 499 domande, di cui 76 appartengono alla fascia `dw` esclusa dallo standard del paper. Sul workload ambiguo intero, 495/499 domande hanno il predicato target, 499/499 usano più tabelle e join, e 492/499 contengono aggregazioni.

Il generatore dei workload usa anche i nodi `IN` sotto `NOT`. Contandoli, il predicato testuale copre tutte le query ambigue. La concentrazione dei predicati testuali è sistematica. La complessità delle query varia in entrambe le direzioni, con più join dopo il filtro in Spider train e SQaLE3 e meno join in Spider dev e ARCHER. Nel CSV sono disponibili anche media e mediana di tabelle, join e aggregazioni per query.

[Metriche del filtro](workload/workload_profile.csv)

### Accuratezza per gruppo di cloni su BIRD

La classificazione usa `split_kind` nei metadati dei cloni, poiché i suffissi
numerici sono ruotati tra le famiglie.

| Gruppo | DB esatto | Errori nella famiglia corretta | Errori di famiglia |
|---|---:|---:|---:|
| Primary | 27/34 (79,4%) | 7 | 0 |
| Secondary | 14/20 (70,0%) | 6 | 0 |
| Residual | 62/72 (86,1%) | 8 | 2 |
| Totale | 103/126 (81,7%) | 21 | 2 |

[Conteggi per gruppo](workload/bird_clone_groups.csv)

L'[analisi dei 21 errori within-family](workload/bird_within_family_errors/report.md) verifica la presenza del valore discriminante in SQLite, la sua indicizzazione e i margini dei singoli canali.
