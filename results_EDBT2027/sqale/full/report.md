# SQaLE3: errori di famiglia ed efficienza sul catalogo completo

L'[analisi degli errori di famiglia](../family_diagnostics/report.md) approfondisce
i 2.401 errori con i ranghi dei canali, i recuperi e le perdite delle diverse
combinazioni e la somiglianza lessicale dei nomi delle tabelle.

## Integrazione del punto 1

Inserire dopo il paragrafo che identifica la localizzazione della famiglia come collo di bottiglia.

### Rango della famiglia gold sui 2.401 errori

Abbiamo ricostruito i punteggi dei tre canali per tutte le 4.281 domande di SQaLE3, riproducendo esattamente **4.281/4.281 predizioni** del paper. Il rango di una famiglia è calcolato sul massimo punteggio dei suoi tre cloni, ordinando tutte le 3.646 famiglie per punteggio. I pareggi sono risolti con l'ordine lessicografico degli identificativi, come nel retriever.

| Canale | Rango mediano | Top-1 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|
| Descrizioni dei database | 295 | 43/2.401 (1,8%) | 138/2.401 (5,7%) | 217/2.401 (9,0%) |
| Dense sulle tabelle | 25 | 219/2.401 (9,1%) | 637/2.401 (26,5%) | 887/2.401 (36,9%) |
| BM25 | 25 | 287/2.401 (12,0%) | 678/2.401 (28,2%) | 883/2.401 (36,8%) |
| Fusione Hybrid-DB | 14 | 0/2.401 (0%) | 762/2.401 (31,7%) | 1.071/2.401 (44,6%) |

Su **506/2.401 errori (21,1%)**, almeno un canale individua la famiglia gold al primo posto, che viene persa dopo la fusione. Nei restanti **1.895/2.401 (78,9%)**, nessun singolo canale colloca la famiglia corretta al primo posto. Anche considerando gli eventuali ex aequo al primo posto, il primo conteggio resta 506. Per l'insieme degli errori, la fusione migliora il rango mediano della famiglia rispetto ai canali individuali. Questi risultati distinguono i casi in cui un canale ha già individuato la famiglia dai casi in cui la migliore famiglia di ciascun canale è errata.

### Ablation dei canali

La tabella usa tutte le 4.281 domande. I punteggi sono gli stessi della replica del paper. Le combinazioni usano i pesi delle ablation precedenti, riscalando quelli dei soli canali attivi.

| Canali attivi | DB esatto | Family Accuracy | Clone dato Family |
|---|---:|---:|---:|
| Descrizioni | 121/4.281 (2,83%) | 357/4.281 (8,34%) | 121/357 (33,89%) |
| Dense tabelle | 1.269/4.281 (29,64%) | 1.512/4.281 (35,32%) | 1.269/1.512 (83,93%) |
| BM25 | 1.526/4.281 (35,65%) | 1.624/4.281 (37,94%) | 1.526/1.624 (93,97%) |
| Dense tabelle + descrizioni | 1.061/4.281 (24,78%) | 1.334/4.281 (31,16%) | 1.061/1.334 (79,54%) |
| **Dense tabelle + BM25** | **1.924/4.281 (44,94%)** | **2.068/4.281 (48,31%)** | **1.924/2.068 (93,04%)** |
| Descrizioni + BM25 | 1.300/4.281 (30,37%) | 1.419/4.281 (33,15%) | 1.300/1.419 (91,61%) |
| Hybrid-DB completo | 1.731/4.281 (40,43%) | 1.880/4.281 (43,91%) | 1.731/1.880 (92,07%) |

Su SQaLE3 il canale delle descrizioni contribuisce debolmente all'identificazione della famiglia. L'ablazione con soli dense sulle tabelle e BM25 recupera 193 risposte esatte e 188 famiglie corrette in più rispetto alla configurazione completa, con un incremento rispettivamente di 4,51 e 4,39 punti percentuali. Questo risultato è specifico del workload SQaLE3 valutato con i pesi pubblicati e le loro combinazioni di ablation.

### Esempi di errori

| ID domanda | Riferimento nella domanda | Famiglia gold | Famiglia predetta | Rango descrizioni / dense / BM25 / fusione |
|---|---|---|---|---|
| 1854 | Dipendenti del reparto Inspection Services, nomi e ruoli | schema_007802 | schema_002878 | 1.211 / 1 / 171 / 13 |
| 2408 | Durata media delle sessioni con il browser Safari | schema_004159 | schema_007913 | 1.761 / 16 / 1 / 5 |
| 167 | Nomi ed email degli istruttori | schema_014915 | schema_021107 | 325 / 134 / 606 / 155 |

Nei primi due casi un canale raggiunge il rango 1, con rispettivamente il canale dense e BM25. Nel terzo caso, il database gold contiene utenti e ruoli, mentre la famiglia predetta contiene dati sui dipendenti, inclusi nomi ed email. Tutti i canali assegnano un rango superiore a 100 alla famiglia gold.

## Integrazione del punto 3

Inserire all'inizio della sezione Efficienza, prima del confronto con il baseline LLM.

### Misura sul catalogo SQaLE3 completo

Abbiamo costruito l'indice dell'intero catalogo di **10.938 database, 3.646 famiglie e 1.288.407 tabelle**, su AMD Ryzen 7 5800X (8 core, 16 thread), 32 GB di RAM e NVIDIA RTX 3080 (10 GB di VRAM). La nuova implementazione usa un indice invertito BM25 con lo stesso scoring del retriever originale e codifica una sola volta le stringhe dense esattamente identiche. Il catalogo conserva un vettore per ciascuna tabella e una descrizione per ciascun DB candidato. Lo scoring BM25 è stato verificato sulle 311 domande di tre benchmark ambigui e il replay di SQaLE3 riproduce tutte le 4.281 predizioni archiviate.

| Misura sul catalogo completo | Risultato misurato |
|---|---:|
| Latenza mediana, 24 domande, batch 1 | **1,788 s** |
| Latenza p95 | **2,206 s** |
| Indice serializzato completo | **5,72 GiB** |
| Vettori float32 di tabelle e descrizioni | 4,96 GiB |
| Tempo di costruzione dell'indice | **45 min 17 s** |

La misura online riguarda 24 domande SQaLE3 selezionate casualmente (seed 2027), con una domanda di warm-up. Va dalla domanda al DB ID su indice pronto e include l'encoding e il trasferimento a blocchi dei vettori alla GPU. Tutte le 24 predizioni concordano con il paper. Il tempo di costruzione include la lettura e l'estrazione dai documenti, la costruzione dell'indice invertito, gli embedding delle descrizioni e delle tabelle, le mappature e la scrittura dell'indice. Le descrizioni LLM sono quelle già archiviate.

Per valutare la scalabilità con la stessa implementazione, abbiamo ripetuto le misure di latenza sui quattro cataloghi precedenti di Spider train usando le stesse 128 domande. Le 512 predizioni concordano con le precedenti misure.

| Catalogo | Database | Tabelle | Domande | Latenza mediana | Latenza p95 |
|---|---:|---:|---:|---:|---:|
| Spider train | 20 | 145 | 128 | 29,8 ms | 36,5 ms |
| Spider train | 50 | 310 | 128 | 29,2 ms | 30,3 ms |
| Spider train | 100 | 513 | 128 | 29,9 ms | 38,3 ms |
| Spider train | 140 | 737 | 128 | 29,2 ms | 33,0 ms |
| SQaLE3 ambiguo | 10.938 | 1.288.407 | 24 | 1.788 ms | 2.206 ms |

## Artefatti

- [Ranghi per domanda dei 2.401 errori](family_errors.csv)
- [Ablation dei canali](channel_ablation.csv)
- [Predizioni dei sette assetti su 4.281 domande](predictions.csv)
- [Esempi di errore](error_examples.csv)
- [Misure del catalogo completo](efficiency.json) e [latenze per domanda](full_latency.csv)
- [Misure comparabili su Spider train](comparable_spidertrain_latency.csv)
- [Verifica indipendente e impronte delle matrici](verification.json)

Le matrici normalizzate dei tre canali sono archiviate localmente in `results/edbt2027/sqale_full/` (forma 4.281 × 10.938 per canale) e possono essere ricombinate per le ablation senza ripetere l'encoding. Il [report delle descrizioni di tabella](../../efficiency/table_descriptions/report.md) completa la parte offline del punto 3.
