# Progetto di Record Linkage per Dati su Automobili

## Obiettivo
Integrare dati su automobili da due diverse sorgenti e implementare strategie di record linkage per identificare record che si riferiscono allo stesso veicolo.

## Sorgenti Dati
1. Craigslist Cars/Trucks Data: https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data
2. US Used Cars Dataset: https://www.kaggle.com/datasets/ananaymital/us-used-cars-dataset

## Struttura del Progetto

```
progetto_6_idd_2026/
├── data/
│   ├── raw/                    # Dataset originali
│   ├── processed/              # Dati elaborati e allineati
│   └── ground_truth/           # Ground truth per la valutazione
├── notebooks/                  # Jupyter notebooks per EDA e analisi
├── src/                        # Script Python riutilizzabili
│   ├── __init__.py
│   ├── data_loader.py          # Caricamento dati da Kaggle
│   ├── exploratory_analysis.py # Analisi esplorativa
│   ├── schema_alignment.py     # Allineamento schema mediato
│   ├── blocking_strategies.py  # Strategie di blocking B1, B2
│   ├── record_linkage.py       # Implementazioni record linkage
│   └── evaluation.py           # Metriche di valutazione
├── models/                     # Modelli addestrati
├── results/                    # Risultati e metriche
├── config.py                   # Configurazioni generali
├── requirements.txt            # Dipendenze Python
└── README.md                   # Questo file
```

## Fasi del Progetto

### Fase 1: Esplorazione e Analisi dei Dati
- [ ] Caricamento dataset da Kaggle
- [ ] Analisi null values (percentuale)
- [ ] Analisi unique values per attributo
- [ ] Statistiche descrittive

### Fase 2: Schema Mediato e Allineamento
- [ ] Definire schema mediato
- [ ] Mappare attributi delle due sorgenti
- [ ] Allineare dati allo schema mediato

### Fase 3: Ground Truth e Preparazione
- [ ] Generare ground truth usando VIN
- [ ] Pulizia dati rumorosi
- [ ] Eliminare VIN (4.B)
- [ ] Creare split train/val/test (4.C)

### Fase 4: Record Linkage
- [ ] Definire strategie blocking B1, B2 (4.D)
- [ ] Implementare regole con Record Linkage library (4.E)
- [ ] Addestrare modello Dedupe (4.F)
- [ ] Addestrare modello Ditto (4.G)
- [ ] Valutare pipeline (4.H): precision, recall, F1, tempi

## Requisiti Python
- pandas
- numpy
- scikit-learn
- recordlinkage
- dedupe
- openpyxl (per exportare results)

## Come Usare
1. Installare dipendenze: `pip install -r requirements.txt`
2. Scaricare i dataset da Kaggle in `data/raw/`
3. Eseguire i notebook in ordine per l'EDA
4. Eseguire gli script per l'implementazione

## Prossimi Passi
- Scaricare i dataset da Kaggle
- Completare le analisi esplorative
- Definire lo schema mediato
