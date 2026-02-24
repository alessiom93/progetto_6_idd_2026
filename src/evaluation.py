"""
Modulo per la valutazione delle strategie di record linkage
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecordLinkageEvaluator:
    """Valuta le prestazioni delle strategie di record linkage"""
    
    def __init__(self):
        self.results = []
    
    def evaluate_pipeline(self, 
                         y_true: np.ndarray, 
                         y_pred: np.ndarray,
                         pipeline_name: str,
                         training_time: float = None,
                         inference_time: float = None) -> Dict:
        """
        Valuta una pipeline di record linkage
        
        Args:
            y_true: Etichette vere (0/1)
            y_pred: Predizioni della pipeline (0/1 o probabilità)
            pipeline_name: Nome della pipeline (es. "B1-Dedupe")
            training_time: Tempo di training in secondi
            inference_time: Tempo di inference in secondi
        
        Returns:
            Dict con le metriche di valutazione
        """
        
        # Convertire probabilità a classi se necessario
        if y_pred.max() > 1:
            y_pred_binary = (y_pred > 0.5).astype(int)
        else:
            y_pred_binary = y_pred
        
        # Calcolare metriche
        precision = precision_score(y_true, y_pred_binary, zero_division=0)
        recall = recall_score(y_true, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true, y_pred_binary, zero_division=0)
        
        # ROC-AUC è calcolabile solo con probabilità
        try:
            if y_pred.max() > 1:
                roc_auc = None  # Non calcolabile con classificazione binaria
            else:
                roc_auc = roc_auc_score(y_true, y_pred)
        except:
            roc_auc = None
        
        result = {
            'pipeline': pipeline_name,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'training_time': training_time,
            'inference_time': inference_time,
            'num_predictions': len(y_true),
            'num_positives': sum(y_true)
        }
        
        self.results.append(result)
        
        logger.info(f"\nPipeline: {pipeline_name}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        if roc_auc:
            logger.info(f"ROC-AUC: {roc_auc:.4f}")
        if training_time:
            logger.info(f"Training Time: {training_time:.2f}s")
        if inference_time:
            logger.info(f"Inference Time: {inference_time:.2f}s")
        
        return result
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Ritorna i risultati come DataFrame"""
        return pd.DataFrame(self.results)
    
    def compare_pipelines(self) -> pd.DataFrame:
        """Confronta tutte le pipeline valutate"""
        df_results = self.get_results_dataframe()
        
        # Ordinare per F1-score decrescente
        df_results_sorted = df_results.sort_values('f1', ascending=False)
        
        logger.info("\n=== COMPARISON OF ALL PIPELINES ===")
        logger.info(df_results_sorted.to_string())
        
        return df_results_sorted
    
    def export_results(self, filepath: str):
        """Esporta i risultati in CSV"""
        df_results = self.get_results_dataframe()
        df_results.to_csv(filepath, index=False)
        logger.info(f"Results esportati in {filepath}")
    
    @staticmethod
    def confusion_matrix_analysis(y_true: np.ndarray, 
                                  y_pred: np.ndarray) -> Dict:
        """Analizza la matrice di confusione"""
        from sklearn.metrics import confusion_matrix
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        return {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp)
        }


class PerformanceProfiler:
    """Profila le prestazioni di training e inference"""
    
    def __init__(self):
        self.measurements = {}
    
    def start_timer(self, name: str):
        """Avvia un timer"""
        self.measurements[name] = {'start': time.time()}
    
    def stop_timer(self, name: str) -> float:
        """Ferma il timer e ritorna il tempo trascorso"""
        if name not in self.measurements:
            raise ValueError(f"Timer {name} not started")
        
        elapsed = time.time() - self.measurements[name]['start']
        self.measurements[name]['elapsed'] = elapsed
        logger.info(f"Timer {name}: {elapsed:.4f}s")
        return elapsed
    
    def get_time(self, name: str) -> float:
        """Ritorna il tempo misurato"""
        if name not in self.measurements or 'elapsed' not in self.measurements[name]:
            return None
        return self.measurements[name]['elapsed']


if __name__ == "__main__":
    print("Evaluation module pronto.")
