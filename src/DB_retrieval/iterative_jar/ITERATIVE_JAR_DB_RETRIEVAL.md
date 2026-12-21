# Iterative JAR — DB retrieval con K=1

Lo script seleziona la prima tabella con il metodo greedy di JAR iterative
e restituisce il database a cui appartiene. L'esecuzione avviene in **due
passaggi separati**: `decompose` genera i concetti; `run` li usa per il retrieval.

## Da dove eseguire i comandi

Tutti i comandi della guida partono da questa cartella, con Conda `thesis` attivo:

```text
(thesis) PS C:\Users\aless\dev\NLQ-Tables\src\DB_retrieval\iterative_jar>
```

I percorsi `../../../datasets/` e `../../../results/` puntano alle cartelle
nella root di NLQ-Tables. Le cartelle di output vengono create automaticamente.

Su questa macchina si usano due interpreti già disponibili:

| Fase | Python | Motivo |
|---|---|---|
| `decompose` | `python` dell'ambiente `thesis` attivo | SDK Bedrock con supporto a Converse |
| `run` | `C:\Users\aless\anaconda3\python.exe` | PyTorch 2.6 compatibile con il caricamento dei pesi Contriever |

Il percorso esplicito del secondo comando usa il Python base senza disattivare
`thesis`. Su un'altra macchina basta un unico ambiente con dipendenze compatibili.

## Passaggio 1 — Generare i concetti

```powershell
python iterative_jar_k1.py decompose --dataset-dir ../../../datasets/SPIDERdev1.0 --output ../../../results/iterative_jar/SPIDERdev1.0_decomp.json
```

Per ogni domanda lo script invia a Bedrock il testo e il prompt originale
degli autori, incorporato nel codice. Usa `openai.gpt-oss-120b-1:0`,
temperatura 0, tramite `src/llm.py` e la configurazione `.env` del progetto.
Non invia schemi o SQL.

Il file `SPIDERdev1.0_decomp.json` salva concetti, risposte grezze e
configurazione dopo ogni domanda. Se l'esecuzione si interrompe, **ripeti
lo stesso comando**: riprende dalle domande mancanti, purché input e
impostazioni coincidano.

Passa al retrieval quando il comando termina senza errori e mostra
`Saved 1034/1034 decompositions ...` per questo benchmark.

## Passaggio 2 — Eseguire il retrieval

```powershell
& 'C:\Users\aless\anaconda3\python.exe' iterative_jar_k1.py run --dataset-dir ../../../datasets/SPIDERdev1.0 --decompositions ../../../results/iterative_jar/SPIDERdev1.0_decomp.json --output ../../../results/iterative_jar/SPIDERdev1.0_k1.json --cache-dir ../../../results/iterative_jar/cache
```

`run` legge i concetti già salvati e **non effettua chiamate LLM**. Usa
`facebook/contriever-msmarco` per gli embedding, sceglie tra le prime 20
tabelle candidate e si ferma alla prima selezione greedy. K=1 è fisso;
i pesi predefiniti sono 4 per la similarità globale e 2 per la copertura.
Usa la GPU se disponibile, altrimenti la CPU.

Al primo avvio scarica i pesi Contriever se assenti dalla cache Hugging Face.
Per ripetere solo il retrieval non occorre rilanciare `decompose`.
Se l'output esiste già, scegli un nuovo nome oppure aggiungi `--overwrite`
al comando `run` per sostituire risultati e metadati.

## Dove trovare i risultati e a cosa serve la cache

Con i comandi sopra vengono prodotti questi file nella root del progetto:

```text
results/iterative_jar/
  SPIDERdev1.0_decomp.json        # Concetti riutilizzabili e stato della decomposizione
  SPIDERdev1.0_k1.json            # Predizioni per domanda
  SPIDERdev1.0_k1.metadata.json   # Metriche e configurazione dell'esperimento
  cache/                        # Embedding riutilizzabili (.npy)
```

Il JSON delle predizioni conserva i campi originali e aggiunge:

| Campo | Significato |
|---|---|
| `DB_result` | DB predetto, proprietario della tabella scelta |
| `selected_table`, `selected_table_id` | Nome della tabella scelta e identificatore con DB |
| `coarse_DB_result` | DB della prima tabella del solo Contriever, prima del greedy |
| `candidate_DBs` | DB presenti nelle tabelle candidate |
| `jar_scores` | Punteggi della selezione |

`db_id` resta il DB corretto del benchmark. Nei metadati, `db_accuracy`
confronta `DB_result` con `db_id`; `coarse_db_accuracy` misura la baseline
Contriever e `candidate_db_hit_rate` la presenza del DB corretto nei candidati.
Le metriche sono frazioni tra 0 e 1. I metadati includono anche modello,
revisione, parametri, fingerprint degli input e tempi.

La **cache degli embedding** evita di ricalcolare i vettori di domande,
tabelle, colonne e concetti. Le chiavi dipendono dai testi e dall'identità
dell'encoder, comprese revisione e versioni software. Puoi eliminarla:
il prossimo `run` ricostruirà gli embedding. Conserva invece il file
`*_decomp.json` per riutilizzare i concetti senza nuove chiamate Bedrock.
La cache dei pesi Hugging Face è separata da questa cartella.

## Input e prove ridotte

Ogni directory passata a `--dataset-dir` deve contenere:

- `dev.json`: lista delle domande, con `question` e `db_id` per la valutazione.
- `dev_tables.json`: lista degli schemi DB con `db_id`,
  `table_names_original` e `column_names_original`.

Il formato locale dei benchmark è già supportato: non occorre riscrivere
i JSON. Lo script ricava in memoria tutte le tabelle di tutti i DB e ignora
la colonna wildcard `*`. Non usa contenuti delle celle, descrizioni, evidence
o SQL per scegliere il DB.

Per cambiare benchmark, sostituisci `SPIDERdev1.0` in **entrambi i comandi**,
nelle directory e nei nomi dei file; ad esempio con `BIRDdev`.

| Opzione facoltativa | Uso |
|---|---|
| `decompose --max-new 3` | Genera al massimo 3 nuove decomposizioni; poi ripeti senza questa opzione per completarle |
| `run --limit 10` | Valuta solo le prime 10 domande, mantenendo tutte le tabelle del catalogo |
| `run --device cpu` | Forza il calcolo su CPU |

Le opzioni vanno aggiunte al rispettivo comando completo. **Anche con
`--limit`, `run` richiede le decomposizioni di tutto il benchmark.**
Per una prova ridotta usa un nome distinto, ad esempio `SPIDERdev1.0_k1_sample.json`.

Per controllare gli input senza modelli né chiamate API:

```powershell
python iterative_jar_k1.py inspect --dataset-dir ../../../datasets/SPIDERdev1.0
```

## Metodo e riproducibilità

Riferimenti: [paper](https://arxiv.org/pdf/2511.13418) e
[codice degli autori al commit b905049](https://github.com/Allaa-boutaleb/iterative-jar/tree/b90504969c2c4f5056142dc98e183974c60c646c).

Contriever confronta la domanda con gli schemi serializzati come
`db_id tabella colonna1 colonna2 ...` e conserva le prime 20 tabelle.
Per ogni concetto confronta il suo embedding con quelli delle colonne
serializzate come `tabella:colonna`, prendendo la similarità coseno massima
per ciascuna tabella. La prima scelta massimizza:

```text
score = 4 × similarità domanda-tabella + 2 × somma dei massimi concetto-colonna, troncati a zero
DB_result = DB della tabella con score massimo
```

**Non impostare `--candidate-count 1` per ottenere K=1**: eliminerebbe la
possibilità che la copertura dei concetti cambi il vincitore tra i candidati.

L'adattatore riproduce la prima scelta del codice greedy, incluso il taglio
dei contributi negativi, non esplicitato nell'equazione 4 del paper.
In questa prima scelta il contributo dei join è zero. Lo script si ferma
qui e non implementa le iterazioni successive per K=2 o K=10.

Rispetto agli esperimenti originali, la decomposizione usa GPT-OSS 120B
su Bedrock invece di GPT-3.5-Turbo; la valutazione misura accuracy DB su tutte
le domande, incluse quelle a tabella singola. Queste differenze vanno dichiarate:
non implicano risultati numerici identici a quelli del paper.
Per confronti riproducibili conserva codice, decomposizioni e metadati del run.

I test offline sono accanto allo script e si eseguono dalla stessa cartella:

```powershell
& 'C:\Users\aless\anaconda3\python.exe' test_iterative_jar_k1.py -v
```

Verificano selezione, formati, decomposizioni e output con dati controllati,
senza chiamate LLM. Non sostituiscono la valutazione sui benchmark reali.
