# Ottimizzazione esatta di Hybrid-DB

## Approccio

Abbiamo applicato le due ottimizzazioni usate su SQaLE3 anche ai dieci cataloghi di valutazione rimanenti.

- **Indice invertito BM25.** Per ciascun termine memorizziamo le tabelle che lo contengono e la frequenza del termine. In fase di query vengono aggiornati solo i documenti interessati dai token della domanda. La formula BM25, la normalizzazione dei token, i caratteri 4-gram, l'IDF e l'aggregazione delle due migliori tabelle per database sono gli stessi della versione originale.
- **Riuso degli embedding identici.** Due tabelle che producono esattamente lo stesso testo per il modello BGE condividono il calcolo dell'embedding. Il vettore viene poi assegnato a entrambe le tabelle, preservando tutti i candidati, anche i cloni.

I punteggi dense dei database e delle tabelle, la normalizzazione e i pesi di fusione pubblicati (0,25 descrizioni, 0,50 dense tabelle, 0,25 BM25) restano quelli di Hybrid-DB.

## Disegno sperimentale

Abbiamo usato la stessa RTX 3080, gli stessi input e lo stesso modello per entrambe le versioni. Per i dieci cataloghi più piccoli i vettori dense sono residenti sulla GPU in entrambe le versioni. La costruzione dell'indice viene misurata tre volte con il modello già caricato. Le latenze da domanda a DB ID sono misurate a batch 1 su 50 domande per catalogo (34 per Spider dev ambiguo e 28 per ARCHER ambiguo), ripetute tre volte, con ordine alternato. Le predizioni sono state confrontate sull'intero workload di ciascun benchmark.

## Risultati

| Catalogo | Tabelle | Testi distinti da codificare | Costruzione indice originale (s) | Ottimizzata (s) |
|---|---:|---:|---:|---:|
| Spider dev | 81 | 81 | 1,08 | 1,07 |
| Spider dev ambiguo | 48 | 30 | 0,91 | 0,81 |
| BIRD dev | 75 | 75 | 1,19 | 1,18 |
| BIRD dev ambiguo | 183 | 117 | 2,31 | 1,69 |
| Spider train | 737 | 737 | 3,99 | 3,98 |
| Spider train ambiguo | 822 | 426 | 4,64 | 3,37 |
| ARCHER | 66 | 66 | 0,99 | 0,98 |
| ARCHER ambiguo | 108 | 64 | 1,26 | 1,10 |
| BEAVER | 381 | 381 | 3,42 | 3,37 |
| BEAVER ambiguo | 1.143 | 409 | 9,49 | 4,02 |

| Catalogo | Latenza mediana originale (ms) | Ottimizzata (ms) | BM25 originale (ms) | BM25 ottimizzato (ms) |
|---|---:|---:|---:|---:|
| Spider dev | 22,19 | 21,95 | 0,62 | 0,34 |
| Spider dev ambiguo | 21,52 | 21,30 | 0,58 | 0,38 |
| BIRD dev | 21,43 | 21,19 | 0,65 | 0,40 |
| BIRD dev ambiguo | 22,73 | 21,95 | 1,24 | 0,47 |
| Spider train | 28,99 | 26,57 | 2,77 | 0,39 |
| Spider train ambiguo | 28,70 | 25,42 | 3,75 | 0,49 |
| ARCHER | 21,71 | 21,32 | 0,97 | 0,50 |
| ARCHER ambiguo | 22,58 | 21,66 | 1,63 | 0,63 |
| BEAVER | 47,80 | 33,02 | 18,95 | 4,28 |
| BEAVER ambiguo | 64,87 | 31,43 | 37,18 | 3,35 |

I valori sono le mediane delle misure appaiate. I benefici maggiori si osservano sui cataloghi con più tabelle o documenti BM25 più ricchi, soprattutto BEAVER ambiguo. In questo catalogo, il tempo di preparazione scende da 9,49 a 4,02 s e la latenza mediana da 64,87 a 31,43 ms.

## Verifica di correttezza

| Catalogo | Predizioni identiche all'archivio | DB esatto |
|---|---:|---:|
| Spider dev | 1.034/1.034 | 1.007/1.034 (97,39%) |
| Spider dev ambiguo | 34/34 | 34/34 (100%) |
| BIRD dev | 1.534/1.534 | 1.514/1.534 (98,70%) |
| BIRD dev ambiguo | 126/126 | 103/126 (81,75%) |
| Spider train | 7.000/7.000 | 5.334/7.000 (76,20%) |
| Spider train ambiguo | 151/151 | 115/151 (76,16%) |
| ARCHER | 518/518 | 485/518 (93,63%) |
| ARCHER ambiguo | 28/28 | 25/28 (89,29%) |
| BEAVER | 3.693/3.693 | 3.686/3.693 (99,81%) |
| BEAVER ambiguo | 499/499 | 380/499 (76,15%) |
| **Totale** | **14.617/14.617 (100%)** | |

Entrambe le versioni riproducono tutte le predizioni archiviate. La differenza massima assoluta dei punteggi BM25 normalizzati è di circa 1,41 × 10⁻¹⁴. La deduplicazione dei testi densi comporta differenze numeriche massime di circa 1,84 × 10⁻⁶ nei punteggi normalizzati, mantenendo identica la scelta del database.

Su SQaLE3 il confronto con il run storico da 26 ore e 41 minuti mostra che l'implementazione ottimizzata permette di costruire l'indice e calcolare i punteggi dell'intero workload in circa 50 minuti, riproducendo tutte le 4.281 predizioni. Complessivamente sono state verificate **18.898 predizioni su 18.898** nei cinque cataloghi standard e nei sei ambigui.

[Misure complete](summary.csv)
[Predizioni per domanda](predictions.csv)
[Report e verifica sul catalogo SQaLE3](../full/report.md)
