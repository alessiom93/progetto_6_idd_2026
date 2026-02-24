"""
Modulo unificato per caricamento, analisi ed esplorazione dei dati automobilistici
Combina caricamento, analisi base e visualizzazioni in una singola classe
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataAnalysis:
    """Classe unificata per caricamento, analisi e visualizzazione dei dataset automobilistici"""
    
    def __init__(self, data_path: Path = None, output_path: Path = None):
        """
        Inizializza DataAnalysis
        
        Args:
            data_path: Path alla cartella con i CSV (per load_*_data methods)
            output_path: Path dove salvare i grafici/report
        """
        self.data_path = Path(data_path) if data_path else None
        self.output_path = Path(output_path) if output_path else None
        if self.output_path:
            self.output_path.mkdir(parents=True, exist_ok=True)
        self.reports = {}
        sns.set_style("whitegrid")
    
    # ==================== CARICAMENTO DATI ====================
    
    def load_craigslist_data(self, filename: str = "craigslist_cars.csv") -> pd.DataFrame:
        """Carica il dataset Craigslist Cars"""
        if self.data_path is None:
            raise ValueError("data_path non specificato nell'inizializzazione")
        
        filepath = self.data_path / filename
        logger.info(f"Caricando dataset Craigslist da {filepath}")
        
        df = pd.read_csv(filepath)
        df['source'] = 'craigslist'
        logger.info(f"Dataset Craigslist caricato: {df.shape[0]} righe, {df.shape[1]} colonne")
        return df
    
    def load_us_cars_data(self, filename: str = "us_cars.csv") -> pd.DataFrame:
        """Carica il dataset US Used Cars"""
        if self.data_path is None:
            raise ValueError("data_path non specificato nell'inizializzazione")
        
        filepath = self.data_path / filename
        logger.info(f"Caricando dataset US Cars da {filepath}")
        
        df = pd.read_csv(filepath)
        df['source'] = 'us_cars'
        logger.info(f"Dataset US Cars caricato: {df.shape[0]} righe, {df.shape[1]} colonne")
        return df
    
    # ==================== ANALISI DATI ====================
    
    @staticmethod
    def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """Analizza i valori nulli nel dataset"""
        missing_analysis = pd.DataFrame({
            'Column': df.columns,
            'Missing_Count': df.isnull().sum().values,
            'Missing_Percentage': (df.isnull().sum().values / len(df) * 100).round(2),
            'Data_Type': df.dtypes.values
        })
        return missing_analysis.sort_values('Missing_Percentage', ascending=False)
    
    @staticmethod
    def analyze_unique_values(df: pd.DataFrame) -> pd.DataFrame:
        """Analizza i valori unici nel dataset"""
        unique_analysis = pd.DataFrame({
            'Column': df.columns,
            'Unique_Count': [df[col].nunique() for col in df.columns],
            'Unique_Percentage': [df[col].nunique() / len(df) * 100 for col in df.columns],
            'Data_Type': df.dtypes.values
        })
        return unique_analysis.sort_values('Unique_Count', ascending=False)
    
    def analyze_dataset(self, df: pd.DataFrame, dataset_name: str) -> Dict:
        """
        Esegue analisi completa di un dataset
        
        Args:
            df: DataFrame da analizzare
            dataset_name: Nome del dataset (es. 'Craigslist', 'US Cars')
        
        Returns:
            Dict con i risultati dell'analisi
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"ANALIZZANDO: {dataset_name}")
        logger.info(f"{'='*60}")
        
        missing = self.analyze_missing_values(df)
        unique = self.analyze_unique_values(df)
        
        report = {
            'name': dataset_name,
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': missing,
            'unique_values': unique,
            'descriptive_stats': df.describe().to_dict()
        }
        
        # Logging
        logger.info(f"\nShape: {df.shape[0]} righe × {df.shape[1]} colonne")
        logger.info(f"\nValori Nulli:\n{missing.to_string()}")
        logger.info(f"\nValori Unici:\n{unique.to_string()}")
        
        self.reports[dataset_name] = report
        return report
    
    def compare_datasets(self, df1: pd.DataFrame, df2: pd.DataFrame, 
                        name1: str = 'Dataset 1', name2: str = 'Dataset 2') -> Dict:
        """
        Confronta due dataset
        
        Args:
            df1, df2: DataFrame da confrontare
            name1, name2: Nomi dei dataset
        
        Returns:
            Dict con i risultati del confronto
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"CONFRONTO: {name1} vs {name2}")
        logger.info(f"{'='*60}")
        
        comparison = {
            f'{name1}_shape': df1.shape,
            f'{name2}_shape': df2.shape,
            'total_records': df1.shape[0] + df2.shape[0],
        }
        
        # Confronto colonne
        cols1 = set(df1.columns)
        cols2 = set(df2.columns)
        common = cols1 & cols2
        only_in_1 = cols1 - cols2
        only_in_2 = cols2 - cols1
        
        logger.info(f"\n{name1}: {df1.shape[0]:,} righe x {df1.shape[1]} colonne")
        logger.info(f"{name2}: {df2.shape[0]:,} righe x {df2.shape[1]} colonne")
        logger.info(f"Totale record: {comparison['total_records']:,}")
        
        logger.info(f"\nColonne in comune ({len(common)}):")
        logger.info(f"{sorted(common)}")
        
        logger.info(f"\nColonne solo in {name1} ({len(only_in_1)}):")
        logger.info(f"{sorted(only_in_1)}")
        
        logger.info(f"\nColonne solo in {name2} ({len(only_in_2)}):")
        logger.info(f"{sorted(only_in_2)}")
        
        comparison['common_columns'] = sorted(common)
        comparison['only_in_1'] = sorted(only_in_1)
        comparison['only_in_2'] = sorted(only_in_2)
        
        return comparison
    
    # ==================== VISUALIZZAZIONI ====================
    
    def plot_missing_values(self, df1: pd.DataFrame, df2: pd.DataFrame,
                           name1: str = 'Dataset 1', name2: str = 'Dataset 2',
                           top_n: int = 15) -> None:
        """
        Crea grafici comparativi dei valori mancanti
        
        Args:
            df1, df2: DataFrame da visualizzare
            name1, name2: Nomi dei dataset
            top_n: Numero di colonne da visualizzare
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Dataset 1
        missing1 = (df1.isnull().sum() / len(df1) * 100).sort_values(ascending=False).head(top_n)
        axes[0].barh(missing1.index, missing1.values, color='coral')
        axes[0].set_xlabel('Missing Percentage (%)')
        axes[0].set_title(f'Top {top_n} Missing Values - {name1}')
        axes[0].invert_yaxis()
        
        # Dataset 2
        missing2 = (df2.isnull().sum() / len(df2) * 100).sort_values(ascending=False).head(top_n)
        axes[1].barh(missing2.index, missing2.values, color='skyblue')
        axes[1].set_xlabel('Missing Percentage (%)')
        axes[1].set_title(f'Top {top_n} Missing Values - {name2}')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        
        if self.output_path:
            plt.savefig(self.output_path / 'missing_values_comparison.png', dpi=300, bbox_inches='tight')
            logger.info(f"Grafico salvato: {self.output_path / 'missing_values_comparison.png'}")
        
        plt.show()
    
    def plot_unique_values(self, df1: pd.DataFrame, df2: pd.DataFrame,
                          name1: str = 'Dataset 1', name2: str = 'Dataset 2',
                          top_n: int = 15) -> None:
        """
        Crea grafici comparativi dei valori unici
        
        Args:
            df1, df2: DataFrame da visualizzare
            name1, name2: Nomi dei dataset
            top_n: Numero di colonne da visualizzare
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Dataset 1
        unique1 = df1.nunique().sort_values(ascending=False).head(top_n)
        axes[0].barh(unique1.index, unique1.values, color='lightgreen')
        axes[0].set_xlabel('Number of Unique Values')
        axes[0].set_title(f'Top {top_n} Unique Values - {name1}')
        axes[0].invert_yaxis()
        
        # Dataset 2
        unique2 = df2.nunique().sort_values(ascending=False).head(top_n)
        axes[1].barh(unique2.index, unique2.values, color='lightblue')
        axes[1].set_xlabel('Number of Unique Values')
        axes[1].set_title(f'Top {top_n} Unique Values - {name2}')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        
        if self.output_path:
            plt.savefig(self.output_path / 'unique_values_comparison.png', dpi=300, bbox_inches='tight')
            logger.info(f"Grafico salvato: {self.output_path / 'unique_values_comparison.png'}")
        
        plt.show()
    
    # ==================== REPORT ====================
    
    def get_summary(self) -> str:
        """Ritorna un summary testuale dell'analisi"""
        summary = "="*70 + "\n"
        summary += "EXPLORATORY DATA ANALYSIS SUMMARY\n"
        summary += "="*70 + "\n\n"
        
        for name, report in self.reports.items():
            total_cells = report['shape'][0] * report['shape'][1]
            missing_cells = report['missing_values']['Missing_Count'].sum()
            missing_pct = (missing_cells / total_cells * 100) if total_cells else 0.0
            unique_pct_mean = report['unique_values']['Unique_Percentage'].mean()

            summary += f"Dataset: {name}\n"
            summary += f"  Shape: {report['shape']}\n"
            summary += f"  Columns: {len(report['columns'])}\n"
            summary += f"  Missing values (overall): {missing_pct:.2f}%\n"
            summary += f"  Unique values (mean column %): {unique_pct_mean:.2f}%\n\n"
        
        return summary


if __name__ == "__main__":
    from config import DATA_RAW, RESULTS
    
    # Inizializzazione con data_path
    analysis = DataAnalysis(data_path=DATA_RAW, output_path=RESULTS)
    
    # Caricamento dati
    df_craigslist = analysis.load_craigslist_data()
    df_us_cars = analysis.load_us_cars_data()
    
    # Analizzare singoli dataset
    analysis.analyze_dataset(df_craigslist, 'Craigslist')
    analysis.analyze_dataset(df_us_cars, 'US Cars')
    
    # Confrontare dataset
    comparison = analysis.compare_datasets(df_craigslist, df_us_cars, 'Craigslist', 'US Cars')
    
    # Visualizzazioni
    analysis.plot_missing_values(df_craigslist, df_us_cars, 'Craigslist', 'US Cars')
    analysis.plot_unique_values(df_craigslist, df_us_cars, 'Craigslist', 'US Cars')
    
    # Summary
    print(analysis.get_summary())
