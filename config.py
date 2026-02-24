"""
Configurazioni generali del progetto
"""
import os
from pathlib import Path

# Paths principali
PROJECT_ROOT = Path(__file__).parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_GROUND_TRUTH = PROJECT_ROOT / "data" / "ground_truth"
NOTEBOOKS = PROJECT_ROOT / "notebooks"
SRC = PROJECT_ROOT / "src"
MODELS = PROJECT_ROOT / "models"
RESULTS = PROJECT_ROOT / "results"

# Nomi dataset Kaggle
CRAIGSLIST_FILENAME = "craigslist_cars.csv"
US_CARS_FILENAME = "us_cars.csv"

# Schema mediato - CORE PULITO (18 attributi)
# Solo attributi rilevanti per il record linkage, escludendo ID piattaforma e URL specifici
MEDIATED_SCHEMA = {
    # === IDENTIFICATORE UNIVERSALE (1) ===
    'vin': str,                  # Vehicle Identification Number (ID universale veicolo)
    
    # === SPECIFICHE VEICOLO BASE (3) ===
    'make': str,                 # Marca
    'model': str,                # Modello
    'year': int,                 # Anno
    
    # === PREZZO E VALORI (2) ===
    'price': float,              # Prezzo di vendita
    'mileage': float,            # Chilometraggio/Miglia
    
    # === CONDIZIONE (1) ===
    'condition': str,            # Condizione (new/used)
    
    # === MOTORE E MECCANICA (4) ===
    'fuel_type': str,            # Tipo carburante
    'transmission': str,         # Trasmissione
    'drive_type': str,           # Trazione (FWD, RWD, AWD)
    'cylinders': str,            # Numero cilindri motore
    
    # === ASPETTO (2) ===
    'body_type': str,            # Tipo carrozzeria
    'color': str,                # Colore esterno
    
    # === METADATA (2) ===
    'description': str,          # Descrizione testuale
    'posting_date': str,         # Data pubblicazione annuncio
    
    # === LOCALIZZAZIONE (3) ===
    'location': str,             # Città/Regione (granularità diversa ma utile per blocking)
    'latitude': float,           # Latitudine GPS
    'longitude': float,          # Longitudine GPS
}

# Parametri per splitting dati
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

# Parametri blocking
BLOCKING_B1 = {
    'name': 'B1: Year + Make',
    'description': 'Blocking by year and make'
}

BLOCKING_B2 = {
    'name': 'B2: Year + Make + Model',
    'description': 'Blocking by year, make and model'
}

# Random seed per riproducibilità
RANDOM_SEED = 42

# Soglie decisione record linkage
LINKAGE_THRESHOLD = 0.8

# Parametri Dedupe
DEDUPE_CONFIG = {
    'sample_size': None,  # Usa tutti i dati
    'core_preprocessor': True,
}

# Parametri valutazione
EVALUATION_METRICS = ['precision', 'recall', 'f1', 'roc_auc']
