# Efficienza con Hybrid-DB ottimizzato

Abbiamo ripetuto le misure sui cataloghi piccoli con l'indice invertito BM25 e il riuso degli embedding per testi identici, su RTX 3080. In questi cataloghi i vettori dense sono residenti sulla GPU. Sul catalogo SQaLE3, i vettori sono trasferiti a blocchi per rispettare la memoria disponibile. I pesi di fusione e le predizioni sono identici a quelli del paper.

## Curva di scalabilità

128 domande fisse di Spider train, 16 database gold, cataloghi annidati da 20 a 140 database. Tre ripetizioni per catalogo, con un processo nuovo per ciascuna dimensione. La latenza include l'encoding della domanda e il retrieval su indice pronto. Il throughput è la mediana delle tre misure per batch. Le 512 coppie catalogo-domanda riproducono tutte le predizioni della versione originale, anche nelle misure a batch 1, 16 e 64.

| Database | Tabelle | Mediana | p95 | Query/s batch 1 | Query/s batch 16 | Query/s batch 64 | Costruzione indice | Dimensione stimata indice |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 145 | 22,74 ms | 32,29 ms | 35,97 | 397,00 | 479,56 | 2,17 s | 0,80 MiB |
| 50 | 310 | 23,80 ms | 32,35 ms | 33,11 | 368,50 | 465,77 | 2,65 s | 1,62 MiB |
| 100 | 513 | 26,03 ms | 37,28 ms | 32,67 | 354,40 | 435,32 | 3,52 s | 2,70 MiB |
| 140 | 737 | 27,37 ms | 40,40 ms | 31,30 | 353,81 | 413,51 | 4,38 s | 3,83 MiB |

Il carico e il criterio di misurazione sono quelli dell'esperimento iniziale. La dimensione dell'indice stima vettori e componenti serializzabili dell'indice invertito e delle mappature. Per SQaLE3 rimane la [misura effettiva sul catalogo completo](../../sqale/full/report.md) di 1,788 s mediana, 2,206 s p95, 45 min 17 s di costruzione e 5,72 GiB di indice serializzato.

## Confronto con il catalog-wide LLM

Abbiamo ripetuto Hybrid-DB ottimizzato sulle stesse 50 domande per catalogo, per tre ripetizioni locali. Le 150 richieste LLM GPT-OSS-120B su Bedrock sono quelle già misurate, una per domanda. Tutte le predizioni Hybrid-DB coincidono con il precedente esperimento.

| Catalogo | DB / tabelle | Token input mediani LLM | Hybrid-DB mediana / p95 | LLM mediana / p95 | DB corretto Hybrid-DB / LLM |
|---|---:|---:|---:|---:|---|
| Spider dev | 20 / 81 | 9.833 | 22,22 / 27,99 ms | 1,025 / 1,570 s | 49/50 (98%) / 50/50 (100%) |
| BIRD dev | 11 / 75 | 37.939 | 21,57 / 34,38 ms | 2,555 / 5,061 s | 50/50 (100%) / 50/50 (100%) |
| Spider train ambiguo | 108 / 822 | 112.965 | 27,27 / 40,04 ms | 8,002 / 19,631 s | 39/50 (78%) / 36/50 (72%) |

Il rapporto tra le latenze mediane LLM e Hybrid-DB ottimizzato è rispettivamente 46,1, 118,4 e 293,4. Le nuove misure sono esclusivamente locali, senza ulteriori chiamate Bedrock.

## Riproduzione e dati

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -B analysis/edbt2027/optimized_efficiency.py --output-dir results/edbt2027/optimized_efficiency_followup_replay --repeats 3
```

- [Curva di scalabilità](curve/summary.csv) e osservazioni individuali (`curve/catalog_*.json`).
- [Confronto con LLM](paired/summary.csv), [richieste appaiate](paired/requests.csv) e [impronte degli input](paired/manifest.json).
- [Controllo delle predizioni e delle osservazioni](verification.json).
