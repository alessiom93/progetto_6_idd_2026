"""
Modulo per le strategie di blocking per il record linkage
"""
import pandas as pd
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BlockingStrategy:
    """Classe base per le strategie di blocking"""
    
    def __init__(self, name: str):
        self.name = name
    
    def block(self, df: pd.DataFrame) -> List[Tuple[int, int]]:
        """Ritorna lista di coppie di indici potenzialmente duplicati"""
        raise NotImplementedError


class BlockingB1(BlockingStrategy):
    """
    Blocking Strategy B1: Anno + Marca
    Riduce lo spazio di ricerca raggruppando per anno e marca
    """
    
    def __init__(self):
        super().__init__("B1: Year + Make")
    
    def block(self, df: pd.DataFrame) -> List[Tuple[int, int]]:
        """
        Genera blocchi basati su anno e marca
        
        Args:
            df: DataFrame con colonne 'year' e 'make'
        
        Returns:
            Lista di tuple (idx1, idx2) per coppie potenzialmente duplicate
        """
        if 'year' not in df.columns or 'make' not in df.columns:
            raise ValueError("DataFrame must contain 'year' and 'make' columns")
        
        pairs = []
        grouped = df.groupby(['year', 'make']).groups
        
        for group_key, indices in grouped.items():
            indices_list = list(indices)
            # Generare tutte le coppie non ordinate all'interno del blocco
            for i, idx1 in enumerate(indices_list):
                for idx2 in indices_list[i+1:]:
                    pairs.append((min(idx1, idx2), max(idx1, idx2)))
        
        logger.info(f"B1 Blocking ha generato {len(pairs)} coppie candidate")
        return sorted(list(set(pairs)))


class BlockingB2(BlockingStrategy):
    """
    Blocking Strategy B2: Anno + Marca + Modello
    Blocking più restrittivo di B1
    """
    
    def __init__(self):
        super().__init__("B2: Year + Make + Model")
    
    def block(self, df: pd.DataFrame) -> List[Tuple[int, int]]:
        """
        Genera blocchi basati su anno, marca e modello
        
        Args:
            df: DataFrame con colonne 'year', 'make' e 'model'
        
        Returns:
            Lista di tuple (idx1, idx2) per coppie potenzialmente duplicate
        """
        if not all(col in df.columns for col in ['year', 'make', 'model']):
            raise ValueError("DataFrame must contain 'year', 'make' and 'model' columns")
        
        pairs = []
        grouped = df.groupby(['year', 'make', 'model']).groups
        
        for group_key, indices in grouped.items():
            indices_list = list(indices)
            # Generare tutte le coppie non ordinate all'interno del blocco
            for i, idx1 in enumerate(indices_list):
                for idx2 in indices_list[i+1:]:
                    pairs.append((min(idx1, idx2), max(idx1, idx2)))
        
        logger.info(f"B2 Blocking ha generato {len(pairs)} coppie candidate")
        return sorted(list(set(pairs)))


class BlockingStatistics:
    """Analizza le statistiche dei blocchi"""
    
    @staticmethod
    def analyze_blocking(df: pd.DataFrame, pairs: List[Tuple[int, int]]) -> dict:
        """Analizza le proprietà dei blocchi generati"""
        
        # Numero di coppie candidate
        num_pairs = len(pairs)
        
        # Potenziale di riduzione (confronto con naive approach)
        total_possible_pairs = len(df) * (len(df) - 1) / 2
        reduction_ratio = 1 - (num_pairs / total_possible_pairs)
        
        stats = {
            'num_candidate_pairs': num_pairs,
            'total_possible_pairs': int(total_possible_pairs),
            'reduction_ratio': reduction_ratio,
            'reduction_percentage': reduction_ratio * 100
        }
        
        logger.info(f"Statistics: {num_pairs} candidate pairs out of {int(total_possible_pairs)}")
        logger.info(f"Reduction: {reduction_ratio*100:.2f}%")
        
        return stats


if __name__ == "__main__":
    # Esempio di utilizzo
    print("Blocking strategies pronte.")
