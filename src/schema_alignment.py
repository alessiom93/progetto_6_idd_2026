"""
Modulo per l'allineamento allo schema mediato
"""
import pandas as pd
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SchemaAligner:
    """Gestisce l'allineamento dei dati allo schema mediato"""
    
    def __init__(self, mediated_schema: Dict):
        self.mediated_schema = mediated_schema
        self.mapping_craigslist = {}
        self.mapping_us_cars = {}
    
    def set_column_mapping(self, source: str, mapping: Dict[str, str]):
        """
        Definisce la mappatura dei colonne sorgente ai colonne dello schema mediato
        
        Args:
            source: 'craigslist' o 'us_cars'
            mapping: dict {source_col: mediated_col}
        """
        if source == 'craigslist':
            self.mapping_craigslist = mapping
        elif source == 'us_cars':
            self.mapping_us_cars = mapping
        else:
            raise ValueError(f"Sorgente non riconosciuta: {source}")
        
        logger.info(f"Mapping per {source} definito: {mapping}")
    
    def align_craigslist(self, df: pd.DataFrame) -> pd.DataFrame:
        """Allinea il dataset Craigslist allo schema mediato"""
        # Preserva la colonna 'source' se esiste
        source_col = df['source'].copy() if 'source' in df.columns else None
        
        df_aligned = df[list(self.mapping_craigslist.keys())].copy()
        df_aligned.rename(columns=self.mapping_craigslist, inplace=True)
        
        # Aggiungere colonne mancanti
        for col in self.mediated_schema.keys():
            if col not in df_aligned.columns:
                df_aligned[col] = None
        
        # Riordinare colonne secondo lo schema mediato
        df_aligned = df_aligned[list(self.mediated_schema.keys())]
        
        # Aggiungi la colonna 'source' alla fine
        if source_col is not None:
            df_aligned['source'] = source_col.values
        
        logger.info(f"Dataset Craigslist allineato: {df_aligned.shape}")
        return df_aligned
    
    def align_us_cars(self, df: pd.DataFrame) -> pd.DataFrame:
        """Allinea il dataset US Cars allo schema mediato"""
        # Preserva la colonna 'source' se esiste
        source_col = df['source'].copy() if 'source' in df.columns else None
        
        df_aligned = df[list(self.mapping_us_cars.keys())].copy()
        df_aligned.rename(columns=self.mapping_us_cars, inplace=True)
        
        # Aggiungere colonne mancanti
        for col in self.mediated_schema.keys():
            if col not in df_aligned.columns:
                df_aligned[col] = None
        
        # Riordinare colonne secondo lo schema mediato
        df_aligned = df_aligned[list(self.mediated_schema.keys())]
        
        # Aggiungi la colonna 'source' alla fine
        if source_col is not None:
            df_aligned['source'] = source_col.values
        
        logger.info(f"Dataset US Cars allineato: {df_aligned.shape}")
        return df_aligned
    
    def merge_datasets(self, df_craigslist: pd.DataFrame, 
                      df_us_cars: pd.DataFrame) -> pd.DataFrame:
        """Unisce i due dataset allineati"""
        df_merged = pd.concat([df_craigslist, df_us_cars], ignore_index=True)
        logger.info(f"Dataset uniti: {df_merged.shape}")
        return df_merged
    
    def validate_schema(self, df: pd.DataFrame) -> bool:
        """Valida che il dataframe rispetti lo schema mediato"""
        required_cols = set(self.mediated_schema.keys())
        actual_cols = set(df.columns)
        
        if required_cols != actual_cols:
            logger.warning(f"Colonne mancanti: {required_cols - actual_cols}")
            logger.warning(f"Colonne extra: {actual_cols - required_cols}")
            return False
        
        logger.info("Schema validato correttamente")
        return True


if __name__ == "__main__":
    # Esempio di utilizzo
    print("SchemaAligner pronto per allineare i dati.")
