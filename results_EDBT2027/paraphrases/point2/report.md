# Punto 2 · Robustezza del retrieval alle parafrasi (R3)

L’esperimento confronta **838 domande originali con le rispettive parafrasi** nei cinque workload ambigui. Abbiamo aggiunto tutte le 126 domande di BIRD dev, 151 di Spider train e 499 di BEAVER. Ogni coppia usa lo stesso catalogo, lo stesso clone gold e la stessa query SQL di riferimento. Le nuove parafrasi sono state verificate da una seconda chiamata al modello con un controllo separato delle espressioni numeriche. Quattro riscritture BEAVER sono state corrette a mano e sottoposte allo stesso controllo automatico.

## Controllo dei match lessicali distintivi

Per ogni domanda confrontiamo i valori testuali indicizzati del clone gold con quelli degli altri due cloni della famiglia. Contiamo un match se nella domanda compare un valore distintivo completo dopo la normalizzazione di BM25, oppure una sequenza di quattro caratteri derivata da uno di quei valori, presente nei documenti BM25 del gold e assente nei documenti degli altri due cloni. Il controllo misura un possibile segnale lessicale nel catalogo indicizzato. Una coincidenza di quattro caratteri può essere fortuita e la copertura dipende dai valori effettivamente indicizzati.

Ad esempio, nelle parafrasi di ARCHER che indicano l’Asia come il continente che comprende *China, India, and Japan*, il controllo rileva il 4-gramma `hina` nei documenti del clone gold. Queste parafrasi rientrano quindi tra quelle con match residuo.

| Benchmark | Match esatto | Solo 4-grammi | Parafrasi senza match |
|---|---:|---:|---:|
| Spider dev | 15 | 13 | 6/34 (17,6%) |
| ARCHER | 4 | 7 | 17/28 (60,7%) |
| BIRD dev | 90 | 2 | 34/126 (27,0%) |
| Spider train | 121 | 2 | 28/151 (18,5%) |
| BEAVER | 0 | 28 | 471/499 (94,4%) |

## Accuratezza sulle domande originali e sulle parafrasi

L’accuratezza è la quota di domande per cui il primo database restituito coincide con il clone gold. Ogni cella indica **originale → parafrasi**. Nelle righe «Senza match» selezioniamo le coppie in base alla parafrasi e misuriamo entrambe le versioni sulle stesse domande. Il totale somma le domande dei cinque benchmark.

| Benchmark | Domande considerate | Hybrid-DB | Iterative-JAR |
|---|---|---|---|
| Spider dev | Tutte | 34/34 (100,0%) → 32/34 (94,1%) | 9/34 (26,5%) → 10/34 (29,4%) |
| Spider dev | Senza match | 6/6 (100,0%) → 6/6 (100,0%) | 2/6 (33,3%) → 3/6 (50,0%) |
| ARCHER | Tutte | 25/28 (89,3%) → 22/28 (78,6%) | 14/28 (50,0%) → 12/28 (42,9%) |
| ARCHER | Senza match | 15/17 (88,2%) → 11/17 (64,7%) | 9/17 (52,9%) → 7/17 (41,2%) |
| BIRD dev | Tutte | 103/126 (81,7%) → 104/126 (82,5%) | 51/126 (40,5%) → 49/126 (38,9%) |
| BIRD dev | Senza match | 21/34 (61,8%) → 21/34 (61,8%) | 12/34 (35,3%) → 12/34 (35,3%) |
| Spider train | Tutte | 115/151 (76,2%) → 118/151 (78,1%) | 47/151 (31,1%) → 36/151 (23,8%) |
| Spider train | Senza match | 16/28 (57,1%) → 16/28 (57,1%) | 11/28 (39,3%) → 10/28 (35,7%) |
| BEAVER | Tutte | 380/499 (76,2%) → 382/499 (76,6%) | 180/499 (36,1%) → 163/499 (32,7%) |
| BEAVER | Senza match | 356/471 (75,6%) → 358/471 (76,0%) | 172/471 (36,5%) → 159/471 (33,8%) |
| **Totale** | **Tutte** | **657/838 (78,4%) → 658/838 (78,5%)** | **301/838 (35,9%) → 270/838 (32,2%)** |
| **Totale** | **Senza match** | **414/556 (74,5%) → 412/556 (74,1%)** | **206/556 (37,1%) → 191/556 (34,4%)** |

Hybrid-DB ha un conteggio stabile o in lieve aumento sui tre nuovi benchmark, sia sull’intero workload sia nel sottoinsieme senza match. Su ARCHER, in quel sottoinsieme, scende da 15 a 11 risposte corrette su 17. **Solo 24 coppie passano da un match rilevato nell’originale a nessun match nella parafrasi**. Sono 6 su Spider dev, 13 su ARCHER, 1 su BIRD dev, 2 su Spider train e 2 su BEAVER. In particolare, già 488 originali BEAVER su 499 erano senza match secondo questo controllo. L’esperimento documenta quindi la sensibilità alla riformulazione e offre un campione più piccolo per studiare la perdita del segnale lessicale.

Sulle 24 coppie in cui il controllo rileva la rimozione del match lessicale,
Hybrid-DB passa da **19/24 (79,2%)** a **16/24 (66,7%)**. Iterative-JAR passa
da **11/24 (45,8%)** a **10/24 (41,7%)**. Il dettaglio per benchmark è nel CSV
delle metriche, nel gruppo `lost_residual`.

## Baseline Iterative-JAR su ARCHER

Il valore **14/28** è riprodotto usando le decomposizioni archiviate delle domande originali. Nel run con decomposizioni rigenerate erano cambiate due predizioni su 28. Per la domanda 11, la predizione passava dal clone corretto `formula_1_1` a `formula_1_3`. La domanda 14 restava errata in entrambi i run. Questa variazione spiega il precedente 13/28. Nei confronti della tabella, le predizioni sulle domande originali vengono dall’archivio verificato.

Per BEAVER abbiamo riallineato per testo le 502 decomposizioni archiviate alle 499 domande del workload definitivo. Il replay ha riprodotto tutti i 499 database predetti del run del paper.

## Dati e riproducibilità

- [Predizioni per domanda](paired_predictions.csv) e [metriche per sottoinsieme](metrics.csv). Il CSV include anche Hybrid-DB senza valori. Per questa ablation su BIRD dev, otto predizioni originali differivano dall’archivio solo nella scelta tra cloni con input identici. Abbiamo applicato lo stesso spareggio lessicografico a entrambe le versioni, ottenendo 32/126 sull’originale, a fronte di 33/126 nell’archivio storico. L’Hybrid-DB completo ha riprodotto tutti i 126 ID originali senza richiedere lo spareggio.
- [Nuove parafrasi valutate](wordings/) e [impronte degli input](inputs.json). Le formulazioni precedenti sono archiviate per [Spider dev](../../../analysis/edbt2027/paraphrases/SPIDERdev1.0-ambiguous.json) e [ARCHER](../../../analysis/edbt2027/paraphrases/ARCHER-ambiguous.json).
- [Comandi di riproduzione](../../../analysis/edbt2027/README.md#extended-paraphrases-and-residual-lexical-evidence).
