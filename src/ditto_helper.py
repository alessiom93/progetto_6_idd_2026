"""
Helper functions for Ditto model training and inference.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
import subprocess
from datetime import datetime


def serialize_record_for_ditto(record, exclude_cols=None):
    """Serializza un record nel formato Ditto: 'COL attr1 VAL value1 COL attr2 VAL value2 ...'"""
    if exclude_cols is None:
        exclude_cols = []
    
    parts = []
    for col, val in record.items():
        if col in exclude_cols:
            continue
        # Converti None/NaN in stringa vuota
        if pd.isna(val):
            val = ''
        else:
            val = str(val).strip()
        parts.append(f"COL {col} VAL {val}")
    
    return ' '.join(parts)


def create_ditto_file(df_craigslist, df_us_cars, gt_df, output_path, exclude_cols=None):
    """
    Crea un file di training/validation/test nel formato Ditto.
    Formato: left_entity\tright_entity\tlabel
    """
    lines = []
    for _, row in gt_df.iterrows():
        idx_cl = int(row['idx_craigslist'])
        idx_us = int(row['idx_us_cars'])
        label = int(row['match_score'])  # 0 o 1
        
        # Prendi i record
        rec_cl = df_craigslist.iloc[idx_cl]
        rec_us = df_us_cars.iloc[idx_us]
        
        # Serializza
        left_str = serialize_record_for_ditto(rec_cl, exclude_cols=exclude_cols)
        right_str = serialize_record_for_ditto(rec_us, exclude_cols=exclude_cols)
        
        # Formato tab-separated
        line = f"{left_str}\t{right_str}\t{label}\n"
        lines.append(line)
    
    # Scrivi su file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    return len(lines)


def setup_ditto_config(ditto_root, task_name='craigslist_us_cars'):
    """Configura il task in configs.json"""
    configs_path = ditto_root / 'configs.json'
    
    # Leggi configs esistenti
    if configs_path.exists():
        with open(configs_path, 'r', encoding='utf-8') as f:
            configs = json.load(f)
    else:
        configs = []
    
    # Aggiungi o aggiorna il nostro task
    task_config = {
        "name": task_name,
        "task_type": "classification",
        "vocab": ["0", "1"],
        "trainset": f"data/{task_name}/train.txt",
        "validset": f"data/{task_name}/valid.txt",
        "testset": f"data/{task_name}/test.txt"
    }
    
    # Rimuovi config esistente con stesso name, se presente
    configs = [c for c in configs if c.get('name') != task_name]
    configs.append(task_config)
    
    # Salva configs aggiornati
    with open(configs_path, 'w', encoding='utf-8') as f:
        json.dump(configs, f, indent=2)
    
    return task_config


def train_ditto_model(ditto_root, task_name='craigslist_us_cars',
                      lm='distilbert', batch_size=64, max_len=256, 
                      lr=3e-5, n_epochs=15, device='cuda', 
                      run_id=0, force_retrain=False):
    """Addestra il modello Ditto"""
    
    # Controlla se modello già esiste
    run_tag = f'{task_name}_lm={lm}_da=None_dk=None_su=False_size=None_id={run_id}'
    checkpoint_path = ditto_root / 'checkpoints' / run_tag
    model_exists = checkpoint_path.exists() and (checkpoint_path / 'model.pt').exists()
    
    if model_exists and not force_retrain:
        print(f"✓ Modello già addestrato: {checkpoint_path}")
        print("  Set force_retrain=True per riaddestrare")
        return checkpoint_path, None
    
    starting_time = datetime.now()
    print("=" * 80)
    print("TRAINING DITTO MODEL")
    print("=" * 80)
    print(f"\nStart time: {starting_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    if model_exists:
        print(f"\n⚠ force_retrain=True: riaddestrando modello esistente")
    
    # Comando di training
    cmd = [
        'python',
        str(ditto_root / 'train_ditto.py'),
        '--task', task_name,
        '--lm', lm,
        '--batch_size', str(batch_size),
        '--max_len', str(max_len),
        '--lr', str(lr),
        '--n_epochs', str(n_epochs),
        '--device', device,
        '--run_id', str(run_id),
        '--save_model'
    ]
    
    print(f"\n🚀 Training in corso...")
    print(f"   Command: {' '.join(cmd)}")
    print(f"   Epochs: {n_epochs}")
    print(f"   Device: {device}")
    print(f"   Questo può richiedere 30-90 minuti...\n")
    
    # Esegui training
    result = subprocess.run(cmd, cwd=str(ditto_root), capture_output=True, text=True)
    
    if result.returncode == 0:
        print("\n✓ Training completato con successo!")
        # Mostra ultime righe dell'output (metriche finali)
        output_lines = result.stdout.split('\n')
        print("\nUltime righe di output:")
        for line in output_lines[-20:]:
            if line.strip():
                print(f"  {line}")
    else:
        print(f"\n❌ Errore durante il training!")
        print(f"Return code: {result.returncode}")
        print(f"\nStderr:\n{result.stderr}")
        print(f"\nStdout:\n{result.stdout}")
        raise RuntimeError("Training failed")
    
    duration = datetime.now() - starting_time
    print(f"\n⏱️  Training duration: {duration}")
    print(f"📁 Checkpoint salvato in: {checkpoint_path}")
    
    return checkpoint_path, result


def predict_with_ditto(ditto_root, checkpoint_path, input_pairs_file, 
                       output_file, lm='distilbert', max_len=256, 
                       batch_size=1024, threshold=0.5):
    """
    Esegue predizioni usando il modello addestrato.
    
    Args:
        ditto_root: Path alla directory ditto
        checkpoint_path: Path al checkpoint del modello
        input_pairs_file: File con coppie da classificare (formato Ditto)
        output_file: File di output per le predizioni
        lm: Language model usato
        max_len: Lunghezza massima sequenza
        batch_size: Batch size per inference
        threshold: Soglia per classificazione
    """
    from ditto_light.ditto import DittoModel
    import torch
    
    print(f"\n🔮 Inference con Ditto...")
    print(f"  - Checkpoint: {checkpoint_path}")
    print(f"  - Input: {input_pairs_file}")
    print(f"  - Output: {output_file}")
    
    # Carica modello
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DittoModel(device=device, lm=lm)
    model.load_state_dict(torch.load(checkpoint_path / 'model.pt', map_location=device))
    model.eval()
    
    # TODO: Implementare inference batch-wise
    # Per ora restituisco checkpoint per permettere uso diretto con matcher.py
    
    return checkpoint_path
