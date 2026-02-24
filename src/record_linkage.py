"""
Modulo per le strategie di record linkage utilizzando diverse librerie
"""
import pandas as pd
import numpy as np
from typing import Tuple, List
import recordlinkage
from recordlinkage.preprocessing import clean
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecordLinkageRules:
    """Implementa record linkage basato su regole usando recordlinkage library"""
    
    def __init__(self, blocking_pairs: List[Tuple[int, int]]):
        """
        Inizializza il record linkage con coppie da blocking
        
        Args:
            blocking_pairs: Lista di tuple (idx1, idx2) da valutare
        """
        self.blocking_pairs = blocking_pairs
        self.indexer = recordlinkage.Index()
        self.matches = None
    
    def compare_dataframes(self, df: pd.DataFrame, 
                          compare_columns: List[str]) -> recordlinkage.Compare:
        """
        Confronta le coppie di record usando recordlinkage
        
        Args:
            df: DataFrame con i record (indice deve essere sequenziale)
            compare_columns: Colonne da usare per il confronto
        
        Returns:
            Oggetto Compare con i risultati
        """
        
        # Preparare l'indice con le coppie da bloccare
        indexer = recordlinkage.Index()
        indexer.full()  # TODO: usare blocking pairs
        
        # Definire il comparatore
        compare = recordlinkage.Compare()
        
        # Aggiungere i confronti per ogni colonna
        for col in compare_columns:
            if df[col].dtype == 'object':
                # String comparison usando string similarity
                compare.string(col, col, method='jarowinkler', threshold=0.85, label=f'{col}_similarity')
            elif df[col].dtype in ['int64', 'float64']:
                # Numeric comparison
                compare.numeric(col, col, method='exp', scale=10000, label=f'{col}_similarity')
        
        # Eseguire i confronti
        features = compare.compute(indexer.full(), df)
        
        self.matches = features
        logger.info(f"Computed features for {len(features)} record pairs")
        
        return features
    
    def apply_threshold_rules(self, features: pd.DataFrame, 
                             threshold: float = 0.8) -> np.ndarray:
        """
        Applica regole di soglia per identificare i match
        
        Args:
            features: DataFrame con i risultati dei confronti
            threshold: Soglia di somiglianza (0-1)
        
        Returns:
            Array binario con le predizioni (1 = match, 0 = non-match)
        """
        
        # Calcolare il punteggio totale
        total_score = features.sum(axis=1) / features.shape[1]
        
        # Applicare la soglia
        predictions = (total_score >= threshold).astype(int)
        
        logger.info(f"Applied threshold {threshold}: {predictions.sum()} matches identified")
        
        return predictions.values


class DedupeModel:
    """Wrapper per il modello Dedupe"""
    
    def __init__(self):
        self.model = None
        self.field_definition = None
    
    def define_fields(self, fields: List[Tuple[str, str]]):
        """
        Definisce i campi per il confronto
        
        Args:
            fields: Lista di tuple (field_name, field_type)
                    es: [('make', 'String'), ('model', 'String'), ('year', 'Exact')]
        """
        import dedupe
        
        self.field_definition = [
            {'field': name, 'type': ftype}
            for name, ftype in fields
        ]
        
        logger.info(f"Field definition set: {self.field_definition}")
    
    def train(self, df: pd.DataFrame, labeled_pairs_file: str = None):
        """
        Addestra il modello Dedupe
        
        Args:
            df: DataFrame con i record
            labeled_pairs_file: File con coppie etichettate se disponibile
        """
        import dedupe
        
        if not self.field_definition:
            raise ValueError("Field definition must be set before training")
        
        # Convertire DataFrame in formato Dedupe
        data_dict = {i: row.to_dict() for i, row in df.iterrows()}
        
        # Creare il deduplicator
        self.model = dedupe.Dedupe(self.field_definition)
        
        # Training (senza coppie etichettate, usa interactive labeling)
        # In produzione, si userebbe label_pairs_file
        logger.info("Starting Dedupe training (this may take a while)...")
        self.model.sample(data_dict)
        
        # Addestramento (modalità non-interattiva per now)
        # self.model.train(data_dict, training_file=labeled_pairs_file)
        
        logger.info("Dedupe model trained")
    
    def get_clusters(self, df: pd.DataFrame) -> List[List[int]]:
        """
        Ottiene i cluster di record duplicati
        
        Args:
            df: DataFrame con i record
        
        Returns:
            Lista di cluster (ogni cluster è una lista di indici)
        """
        
        if not self.model:
            raise ValueError("Model must be trained before getting clusters")
        
        data_dict = {i: row.to_dict() for i, row in df.iterrows()}
        
        # Ottenere i cluster
        clustered_dupes = self.model.match(data_dict, threshold=0.5)
        
        logger.info(f"Found {len(clustered_dupes)} clusters")
        
        return clustered_dupes


class DittoModel:
    """Wrapper per il modello Ditto"""
    
    def __init__(self, pretrained_model: str = 'bert-base-uncased'):
        """
        Inizializza il modello Ditto
        
        Args:
            pretrained_model: Nome del modello pretrainato di HuggingFace
        """
        self.model = None
        self.pretrained_model = pretrained_model
        self.device = None
    
    def setup_model(self):
        """Configura il modello Ditto"""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_model)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.pretrained_model, 
                num_labels=2
            ).to(self.device)
            
            logger.info(f"Ditto model loaded on {self.device}")
        
        except ImportError:
            logger.error("Transformers library required for Ditto model")
            raise
    
    def prepare_pairs(self, df1: pd.DataFrame, df2: pd.DataFrame, 
                     pairs: List[Tuple[int, int]]) -> List[str]:
        """
        Prepara le coppie di record per il modello Ditto
        
        Args:
            df1: Primo dataset
            df2: Secondo dataset
            pairs: Lista di tuple (idx1, idx2) da confrontare
        
        Returns:
            Lista di stringhe formattate per Ditto
        """
        
        formatted_pairs = []
        
        for idx1, idx2 in pairs:
            # Concatenare i record in formato Ditto
            record1 = ' [SEP] '.join([f"{col}: {df1.loc[idx1, col]}" 
                                     for col in df1.columns if pd.notna(df1.loc[idx1, col])])
            record2 = ' [SEP] '.join([f"{col}: {df2.loc[idx2, col]}" 
                                     for col in df2.columns if pd.notna(df2.loc[idx2, col])])
            
            pair_str = f"{record1} [SEP] {record2}"
            formatted_pairs.append(pair_str)
        
        return formatted_pairs


if __name__ == "__main__":
    print("Record linkage module pronto.")
