# Effetto del riuso delle descrizioni per famiglia

L'esperimento usa le 678 domande originali dei tre benchmark ambigui per cui le descrizioni dei database erano state generate separatamente per clone. Per ogni famiglia abbiamo riutilizzato la descrizione archiviata del clone `_1`, senza nuove chiamate al LLM.

Abbiamo valutato due varianti. `family_reuse` applica la procedura del generatore usata su SQaLE3, sostituendo l'ID del clone `_1` con quello del clone destinatario nel testo. `literal_shared` assegna ai tre cloni esattamente lo stesso punteggio di similarità della descrizione del clone `_1`, prima della normalizzazione min-max. Gli archivi storici di Spider dev e BIRD dev contengono descrizioni letteralmente identiche per famiglia, con il nome della famiglia nel testo (4/4 e 9/9 famiglie); SQaLE3 contiene descrizioni equivalenti modulo ID (3.646/3.646 famiglie). Per tutte le condizioni abbiamo mantenuto fissi i punteggi dense delle tabelle, BM25, i pesi di fusione (0,25 / 0,50 / 0,25) e il criterio di spareggio lessicografico.

## Accuratezza esatta

| Benchmark | Descrizioni originali | Riuso con ID adattato | Δ punti percentuali | Descrizione letteralmente identica | Δ punti percentuali |
|---|---:|---:|---:|---:|---:|
| ARCHER | 25/28 (89,29%) | 24/28 (85,71%) | −3,57 | 24/28 (85,71%) | −3,57 |
| Spider train | 115/151 (76,16%) | 117/151 (77,48%) | +1,32 | 118/151 (78,15%) | +1,99 |
| BEAVER | 380/499 (76,15%) | 347/499 (69,54%) | −6,61 | 388/499 (77,76%) | +1,60 |
| Totale | 520/678 (76,70%) | 488/678 (71,98%) | −4,72 | 530/678 (78,17%) | +1,47 |

## Family Accuracy

| Benchmark | Descrizioni originali | Riuso con ID adattato | Descrizione letteralmente identica |
|---|---:|---:|---:|
| ARCHER | 28/28 (100%) | 28/28 (100%) | 28/28 (100%) |
| Spider train | 136/151 (90,07%) | 136/151 (90,07%) | 137/151 (90,73%) |
| BEAVER | 499/499 (100%) | 499/499 (100%) | 499/499 (100%) |

Le variazioni riguardano soprattutto la selezione del clone. In BEAVER la sola sostituzione dell'ID nel testo genera punteggi descrittivi diversi tra cloni, producendo un risultato sensibilmente diverso dalla condivisione esatta dello stesso punteggio. Il risultato per la descrizione letteralmente identica è anche indipendente dalle differenze testuali tra i tre cloni della famiglia. L'esperimento usa il clone `_1` come rappresentante, coerentemente con il generatore storico.

## Verifica e riproduzione

Le 678 predizioni originali e i punteggi normalizzati del canale descrizioni sono stati riprodotti esattamente. Abbiamo poi ricostruito l'indice e ricalcolato i canali usando il percorso originale di Hybrid-DB, confermando tutte le 2.034 predizioni delle tre condizioni. Un primo controllo con il percorso ottimizzato e vettori di descrizione duplicati ha prodotto due differenze di ID nella variante letterale di Spider train (domande 127 e 128), in presenza di divari tra punteggi dei cloni di circa 1,2 × 10⁻⁷. Per la variante letterale adottiamo la condivisione esplicita di un unico punteggio di similarità per ogni famiglia e il percorso originale per verificare la ricombinazione.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$out = 'results/edbt2027/description_family_ablation_replay'
python -B analysis/edbt2027/description_family_ablation.py --output-dir $out
python -B analysis/edbt2027/description_family_ablation.py --output-dir $out --verify
```

[Metriche e cambiamenti appaiati](summary.csv) · [Predizioni per domanda](predictions.csv) · [Verifica indipendente](verification.json). Le sottocartelle contengono le descrizioni riutilizzate, le matrici dei punteggi descrittivi e i manifest degli input.
