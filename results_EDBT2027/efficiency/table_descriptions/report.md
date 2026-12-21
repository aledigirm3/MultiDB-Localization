# Costo LLM offline delle descrizioni delle tabelle

Per descrivere semanticamente le tabelle, il generatore usa GPT-OSS-120B su Bedrock con il prompt già presente nel progetto. La stima considera una generazione delle descrizioni di tutte le tabelle di ciascuna famiglia, che può poi essere riusata sui tre cloni. Abbiamo verificato l'identità di nomi di tabelle e colonne dei tre cloni di tutte le famiglie dei sei cataloghi ambigui. Per gli schemi grandi abbiamo suddiviso le tabelle in richieste da al massimo 32 tabelle, con un obiettivo di massimo 5.000 token di input per richiesta. Questo mantiene piccoli gli output richiesti e aumenta il numero di chiamate per le famiglie grandi.

Abbiamo ricostruito i prompt di tutte le richieste e misurato **70 chiamate di calibrazione**, campionate in tre fasce per dimensione del prompt (12 chiamate su SQaLE3). Tutte le risposte hanno superato la validazione del generatore originale, senza tentativi aggiuntivi. I token in input derivano dai prompt ricostruiti, corretti con la misura dei token aggiunti dal servizio. Per output e durata seriale abbiamo proiettato le medie osservate in ciascuna fascia. I costi usano le stesse tariffe dell'esperimento sulle descrizioni dei database, 0,20 USD per milione di token in input e 0,79 USD in output.

| Catalogo | Famiglie | Chiamate previste | Chiamate misurate | Token input stimati | Token output stimati | Tempo seriale stimato | Costo stimato (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spider dev | 20 | 20 | 6 | 13.070 | 9.619 | 50,4 s | 0,010 |
| Spider dev ambiguo | 4 | 4 | 4 | 2.743 | 1.980 | 10,8 s | 0,002 |
| BIRD dev | 11 | 11 | 6 | 10.737 | 8.766 | 45,2 s | 0,009 |
| BIRD dev ambiguo | 9 | 9 | 6 | 9.430 | 8.932 | 43,6 s | 0,009 |
| Spider train | 140 | 140 | 6 | 96.285 | 79.665 | 4,2 min | 0,082 |
| Spider train ambiguo | 36 | 36 | 6 | 28.534 | 26.208 | 1,9 min | 0,026 |
| ARCHER | 10 | 10 | 6 | 7.903 | 5.684 | 22,8 s | 0,006 |
| ARCHER ambiguo | 6 | 6 | 6 | 4.899 | 3.275 | 12,4 s | 0,004 |
| BEAVER | 3 | 15 | 6 | 34.213 | 46.977 | 2,5 min | 0,044 |
| BEAVER ambiguo | 3 | 15 | 6 | 34.243 | 37.392 | 2,0 min | 0,036 |
| SQaLE3 ambiguo | 3.646 | 15.242 | 12 | 22.825.781 | 30.076.247 | 30,2 ore | 28,325 |

Per SQaLE3, le 3.646 famiglie contengono complessivamente 429.469 tabelle, contando una sola volta ciascuno schema di famiglia. La stima da campionamento è di 28,33 USD e 30,2 ore seriali (errori standard campionari di circa 1,95 USD e 2,18 ore). Con la stima precedente delle descrizioni dei database, il costo offline complessivo di entrambe le generazioni sarebbe circa 45,69 USD. Il costo stimato delle 70 chiamate effettivamente misurate è 0,08518 USD.

Le stime descrivono il protocollo con richieste suddivise per gli schemi grandi. Gli archivi storici delle descrizioni di tabella sono disponibili per quattro cataloghi standard. Il costo di tutti gli altri cataloghi è una proiezione della generazione delle descrizioni, utilizzando le chiamate di calibrazione e i prompt di ciascun catalogo.

[Misure per catalogo](table_description_cost_estimates.csv)
[Piano di campionamento](table_description_plan.json)
[Risposte delle chiamate di calibrazione](table_description_calls.jsonl)
[Errori standard di campionamento](sampling_standard_errors.csv)
