# Cause dei 21 errori within-family su BIRD ambiguo

Hybrid-DB risponde correttamente a 103/126 domande. Individua la famiglia corretta in 124/126 casi; in 21 di questi seleziona un clone errato. Abbiamo analizzato tutti i 21 casi, riproducendo esattamente i punteggi normalizzati dense e BM25 del paper e verificando direttamente la presenza del valore discriminante nel database gold SQLite. Tutte le 21 domande hanno il testo originale del benchmark BIRD dev.

## Disponibilità dell'evidenza discriminante

Per ciascun errore abbiamo estratto il valore del predicato SQL sulla colonna usata per lo split, esclusivamente per l'analisi a posteriori. Abbiamo controllato se il valore fosse presente nei 50 valori frequenti usati da BM25 e nei primi 5 usati dal canale dense delle tabelle. Per individuare i termini distintivi consideriamo gli stem e i 4-grammi del valore che compaiono nella domanda e nei documenti BM25 del clone gold e sono assenti dai documenti di entrambi gli altri cloni.

| Evidenza | Errori | Percentuale |
|---|---:|---:|
| Valore discriminante assente dai documenti indicizzati | 7/21 | 33,33% |
| Valore indicizzato, nessun termine distintivo del valore rispetto ai cloni fratelli | 11/21 | 52,38% |
| Valore indicizzato e almeno un termine distintivo rilevato | 3/21 | 14,29% |

Tutti i 21 valori sono presenti nelle celle del database gold. Il valore è riconoscibile come frase normalizzata in 20/21 domande; la domanda restante contiene un riferimento testuale anomalo. Dieci valori su 21 sono assenti dai primi cinque esempi usati dal canale dense, di cui sette assenti anche da BM25.

### Valore assente dall'indice (7 casi)

| Caso | ID domanda | Causa dell'esclusione |
|---|---|---|
| `Alpine` in `california_schools.County` | 70 | 56º per frequenza, oltre il limite di 50. Il clone predetto contiene `Alpine` nelle colonne `City` e `mailing city`. |
| `outliers` in `codebase_community.badges.Name` | 650 | 140º per frequenza, oltre il limite di 50. |
| `Vice President` in `student_club.member.position` | 1331, 1370, 1429 | Nel clone gold c'è una sola riga con il valore; la regola di indicizzazione esclude le colonne con tutti i valori distinti. |
| `Secretary` in `student_club.member.position` | 1393, 1466 | Nel clone gold ci sono 6 valori non nulli, di cui 4 distinti. Il rapporto 4/6 supera la soglia 0,50 per indicizzare i valori. |

### Valore presente, termini condivisi (11 casi)

- **6 errori su `student_club`** (1421, 1424, 1426, 1428, 1432, 1441). `Member` è indicizzato nel clone gold e compare come nome di tabella negli schemi di tutti i cloni. I termini derivati da questo valore sono quindi condivisi.
- **3 errori su `card_games`** (430, 431, 434). Le lingue `Italian` e `Japanese` compaiono anche in `foreign data` negli altri cloni. La tabella di split `set translations` resta fuori dalle due migliori tabelle BM25 e dalla migliore tabella dense. I tre cloni ottengono punteggi identici e lo spareggio seleziona `card_games_1`.
- **1 errore su `card_games`** (529). La domanda chiede esplicitamente la traduzione coreana e l'assenza di traduzione giapponese. `Japanese` contribuisce positivamente ai punteggi del clone giapponese: BM25 tratta i termini come evidenza lessicale e anche il dense favorisce quel clone.
- **1 errore su `financial`** (150). La regione `north Bohemia` è presente nel clone gold; il clone predetto contiene regioni come `north Moravia`, `central Bohemia` e `south Bohemia`. Gli stem e i 4-grammi della regione compaiono quindi anche nel clone predetto.

### Termine distintivo disponibile, punteggio insufficiente (3 casi)

- **Organizer** (638, `codebase_community`): 22º valore per frequenza. BM25 favorisce il gold, mentre il canale dense delle tabelle, che non include il valore tra i primi cinque esempi, favorisce il clone predetto.
- **AORTITIS** (1178, `thrombosis_prediction`): 14º valore per frequenza. La stessa dinamica è osservata nella fusione BM25/dense.
- **Chinese Grand Prix** (937, `formula_1`): 21º valore per frequenza. La domanda originale contiene `AustChineseralian Grand Prix`, che genera 4-grammi compatibili anche con `Australian Grand Prix`. Entrambi i canali delle tabelle favoriscono il clone Australian.

## Decisione dei tre canali

Le descrizioni dei database sono letteralmente identiche tra i cloni di BIRD dev (9/9 famiglie). Il punteggio del canale descrittivo è esattamente uguale per tutti i cloni della stessa famiglia, per tutte le 126 domande. Analizzando il margine tra gold e clone predetto si ottengono le seguenti categorie, distinte da quelle relative all'evidenza.

| Causa a livello di punteggi | Errori |
|---|---:|
| Nessuno dei due canali delle tabelle favorisce il gold; almeno uno favorisce il clone predetto | 13/21 (61,90%) |
| BM25 favorisce il gold e il peso del dense prevale nella fusione | 4/21 (19,05%) |
| Dense favorisce il gold e il contributo BM25 prevale nella fusione | 1/21 (4,76%) |
| Tutti i canali sono esattamente in parità e lo spareggio sceglie il clone errato | 3/21 (14,29%) |

Queste categorie confrontano il gold con il clone effettivamente predetto. Limitando la selezione alla famiglia corretta, BM25 da solo avrebbe recuperato 3/21 casi (638, 1178, 1432), il dense da solo 1/21 (70). Eliminare il canale descrittivo mantenendo la proporzione dense/BM25 non recupera alcuno dei 21 errori within-family.

Gli errori sono concentrati nella famiglia `student_club` (11 errori within-family su 17 domande) e in `card_games` (4 su 18). Nel complesso, per 18/21 domande il valore di split è assente dall'indice oppure i suoi termini presenti nella domanda non sono distintivi dei cloni. I 3 casi con termini distintivi mostrano anche i limiti dei 5 valori frequenti per il dense e della formulazione della domanda.

## Verifica e dati

Lo script verifica le 126 predizioni originali, ricostruisce i punteggi dei canali delle tabelle, controlla il contenuto SQLite delle colonne di split e calcola i margini di fusione. Il massimo scarto dei punteggi normalizzati ricostruiti rispetto alla cache è 0 per entrambi i canali.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -B analysis/edbt2027/bird_within_family_errors.py --output-dir results/edbt2027/bird_within_family_errors_replay
```

[Dettaglio completo dei 21 casi](details.csv) · [Dati e punteggi per domanda](details.json) · [Conteggi e impronte degli input](summary.json).
