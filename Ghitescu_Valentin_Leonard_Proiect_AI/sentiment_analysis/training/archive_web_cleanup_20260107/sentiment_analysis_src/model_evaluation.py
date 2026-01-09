"""
Modul pentru evaluarea modelelor de analiză a sentimentelor.
Include metrici, vizualizări și analize detaliate ale performanței.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import json
import os
from datetime import datetime

# Imports pentru metrici și evaluare
try:
    from sklearn.metrics import (
        classification_report, confusion_matrix, accuracy_score,
        precision_recall_fscore_support, roc_auc_score, roc_curve,
        precision_recall_curve, average_precision_score
    )
    from sklearn.model_selection import learning_curve
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Scikit-learn nu este disponibil pentru evaluare.")

# Imports pentru vizualizări matplotlib/seaborn
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None
    sns = None
    print("Matplotlib/seaborn nu sunt disponibile pentru grafice.")

# Imports pentru vizualizări interactive
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Plotly nu este disponibil pentru vizualizări interactive.")


class ModelEvaluator:
    """
    Clasă pentru evaluarea comprehensivă a modelelor de sentiment analysis.
    
    Oferă metrici detaliate, vizualizări și analize comparative.
    """
    
    def __init__(self, model=None, label_encoder=None):
        """
        Inițializează evaluatorul.
        
        Args:
            model: Modelul antrenat
            label_encoder (dict): Dicționarul pentru decodarea etichetelor
        """
        self.model = model
        self.label_encoder = label_encoder
        self.label_decoder = {v: k for k, v in label_encoder.items()} if label_encoder else None
        self.results = {}
    
    def evaluate_model(self, X_test, y_test, y_pred=None, y_pred_proba=None):
        """
        Evaluează modelul folosind multiple metrici.
        
        Args:
            X_test: Datele de test
            y_test: Etichetele reale
            y_pred: Predicțiile modelului (opțional)
            y_pred_proba: Probabilitățile predicțiilor (opțional)
            
        Returns:
            dict: Dicționar cu toate metricile calculate
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn este necesar pentru evaluare")
        
        # Generarea predicțiilor dacă nu sunt furnizate
        if y_pred is None and self.model is not None:
            y_pred = self.model.predict(X_test)
        
        if y_pred_proba is None and self.model is not None:
            if hasattr(self.model, 'predict_proba'):
                y_pred_proba = self.model.predict_proba(X_test)
        
        # Calculul metricilor de bază
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average=None
        )
        
        # Metrici ponderate
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted'
        )
        
        # Matricea de confuzie
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        # Raportul de clasificare
        target_names = None
        if self.label_decoder:
            target_names = [self.label_decoder[i] for i in sorted(self.label_decoder.keys())]
        
        class_report = classification_report(
            y_test, y_pred, 
            target_names=target_names,
            output_dict=True
        )
        
        # Stocarea rezultatelor
        self.results = {
            'accuracy': accuracy,
            'precision_per_class': precision.tolist(),
            'recall_per_class': recall.tolist(),
            'f1_per_class': f1.tolist(),
            'support_per_class': support.tolist(),
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'confusion_matrix': conf_matrix.tolist(),
            'classification_report': class_report,
            'predictions': y_pred.tolist(),
            'true_labels': y_test.tolist()
        }
        
        # Adăugarea probabilităților dacă sunt disponibile
        if y_pred_proba is not None:
            self.results['prediction_probabilities'] = y_pred_proba.tolist()
            
            # AUC pentru clasificare multi-class
            if len(np.unique(y_test)) > 2:
                try:
                    auc_score = roc_auc_score(y_test, y_pred_proba, multi_class='ovr')
                    self.results['auc_score'] = auc_score
                except:
                    self.results['auc_score'] = None
        
        # Afișarea rezultatelor
        self._print_results()
        
        return self.results
    
    def _print_results(self):
        """Afișează rezultatele în consolă."""
        print("\n" + "="*50)
        print("REZULTATE EVALUARE MODEL")
        print("="*50)
        
        print(f"Acuratețe: {self.results['accuracy']:.4f}")
        print(f"Precision (ponderat): {self.results['precision_weighted']:.4f}")
        print(f"Recall (ponderat): {self.results['recall_weighted']:.4f}")
        print(f"F1-Score (ponderat): {self.results['f1_weighted']:.4f}")
        
        if 'auc_score' in self.results and self.results['auc_score']:
            print(f"AUC Score: {self.results['auc_score']:.4f}")
        
        print("\nPerformanță per clasă:")
        if self.label_decoder:
            for i, (precision, recall, f1, support) in enumerate(zip(
                self.results['precision_per_class'],
                self.results['recall_per_class'],
                self.results['f1_per_class'],
                self.results['support_per_class']
            )):
                class_name = self.label_decoder.get(i, f"Clasa {i}")
                print(f"{class_name:>10}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}, Support={support}")
    
    def plot_confusion_matrix(self, save_path=None, figsize=(8, 6)):
        """
        Plotează matricea de confuzie.
        
        Args:
            save_path (str): Calea pentru salvarea graficului
            figsize (tuple): Dimensiunea figurii
            
        Returns:
            matplotlib.figure.Figure: Figura cu matricea de confuzie
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib nu este disponibil pentru plotare.")
            return None
            
        if 'confusion_matrix' not in self.results:
            raise ValueError("Trebuie să rulezi evaluate_model() mai întâi")
        
        conf_matrix = np.array(self.results['confusion_matrix'])
        
        plt.figure(figsize=figsize)
        
        # Crearea heatmap-ului
        if self.label_decoder:
            labels = [self.label_decoder[i] for i in sorted(self.label_decoder.keys())]
        else:
            labels = [f"Clasa {i}" for i in range(len(conf_matrix))]
        
        sns.heatmap(
            conf_matrix, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels
        )
        
        plt.title('Matricea de Confuzie')
        plt.ylabel('Eticheta Reală')
        plt.xlabel('Eticheta Prezisă')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Matricea de confuzie salvată în {save_path}")
        
        return plt.gcf()
    
    def plot_classification_report(self, save_path=None, figsize=(10, 6)):
        """
        Plotează raportul de clasificare ca heatmap.
        
        Args:
            save_path (str): Calea pentru salvarea graficului
            figsize (tuple): Dimensiunea figurii
            
        Returns:
            matplotlib.figure.Figure: Figura cu raportul de clasificare
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib nu este disponibil pentru plotare.")
            return None
            
        if 'classification_report' not in self.results:
            raise ValueError("Trebuie să rulezi evaluate_model() mai întâi")
        
        report = self.results['classification_report']
        
        # Extragerea datelor pentru vizualizare
        classes = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for class_name, metrics in report.items():
            if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
                classes.append(class_name)
                precision_scores.append(metrics['precision'])
                recall_scores.append(metrics['recall'])
                f1_scores.append(metrics['f1-score'])
        
        # Crearea DataFrame pentru vizualizare
        df_report = pd.DataFrame({
            'Precision': precision_scores,
            'Recall': recall_scores,
            'F1-Score': f1_scores
        }, index=classes)
        
        plt.figure(figsize=figsize)
        sns.heatmap(
            df_report.T, 
            annot=True, 
            fmt='.3f', 
            cmap='RdYlBu_r',
            center=0.5,
            vmin=0, 
            vmax=1
        )
        
        plt.title('Raport de Clasificare')
        plt.xlabel('Clase')
        plt.ylabel('Metrici')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Raportul de clasificare salvat în {save_path}")
        
        return plt.gcf()
    
    def plot_prediction_confidence(self, save_path=None, figsize=(12, 8)):
        """
        Plotează distribuția încrederii în predicții.
        
        Args:
            save_path (str): Calea pentru salvarea graficului
            figsize (tuple): Dimensiunea figurii
            
        Returns:
            matplotlib.figure.Figure: Figura cu distribuția încrederii
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib nu este disponibil pentru plotare.")
            return None
            
        if 'prediction_probabilities' not in self.results:
            raise ValueError("Probabilitățile predicțiilor nu sunt disponibile")
        
        proba = np.array(self.results['prediction_probabilities'])
        confidence = np.max(proba, axis=1)
        predictions = np.array(self.results['predictions'])
        true_labels = np.array(self.results['true_labels'])
        
        # Calcularea corectitudinii predicțiilor
        correct_predictions = predictions == true_labels
        
        plt.figure(figsize=figsize)
        
        # Subplot pentru distribuția încrederii
        plt.subplot(2, 2, 1)
        plt.hist(confidence, bins=30, alpha=0.7, edgecolor='black')
        plt.title('Distribuția Încrederii în Predicții')
        plt.xlabel('Încredere')
        plt.ylabel('Frecvența')
        
        # Subplot pentru încrederea în predicțiile corecte vs incorecte
        plt.subplot(2, 2, 2)
        plt.hist(confidence[correct_predictions], bins=20, alpha=0.7, 
                label='Corecte', color='green', edgecolor='black')
        plt.hist(confidence[~correct_predictions], bins=20, alpha=0.7, 
                label='Incorecte', color='red', edgecolor='black')
        plt.title('Încrederea: Corecte vs Incorecte')
        plt.xlabel('Încredere')
        plt.ylabel('Frecvența')
        plt.legend()
        
        # Subplot pentru acuratețea pe nivele de încredere
        plt.subplot(2, 2, 3)
        confidence_bins = np.linspace(0, 1, 11)
        bin_accuracies = []
        bin_counts = []
        
        for i in range(len(confidence_bins)-1):
            mask = (confidence >= confidence_bins[i]) & (confidence < confidence_bins[i+1])
            if np.sum(mask) > 0:
                bin_accuracy = np.mean(correct_predictions[mask])
                bin_accuracies.append(bin_accuracy)
                bin_counts.append(np.sum(mask))
            else:
                bin_accuracies.append(0)
                bin_counts.append(0)
        
        bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
        plt.bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, edgecolor='black')
        plt.title('Acuratețea pe Nivele de Încredere')
        plt.xlabel('Încredere')
        plt.ylabel('Acuratețe')
        plt.ylim(0, 1)
        
        # Subplot pentru numărul de predicții pe nivele de încredere
        plt.subplot(2, 2, 4)
        plt.bar(bin_centers, bin_counts, width=0.08, alpha=0.7, edgecolor='black')
        plt.title('Numărul de Predicții pe Nivele de Încredere')
        plt.xlabel('Încredere')
        plt.ylabel('Numărul de Predicții')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Graficul încrederii salvat în {save_path}")
        
        return plt.gcf()
    
    def analyze_errors(self, texts=None, top_n=10):
        """
        Analizează erorile modelului pentru a identifica tipare.
        
        Args:
            texts (List[str]): Textele originale (opțional)
            top_n (int): Numărul de exemple de afișat
            
        Returns:
            dict: Analiza erorilor
        """
        if 'predictions' not in self.results:
            raise ValueError("Trebuie să rulezi evaluate_model() mai întâi")
        
        predictions = np.array(self.results['predictions'])
        true_labels = np.array(self.results['true_labels'])
        
        # Identificarea erorilor
        errors = predictions != true_labels
        error_indices = np.where(errors)[0]
        
        if len(error_indices) == 0:
            return {"message": "Nu există erori în predicții!"}
        
        # Analiza tipurilor de erori
        error_analysis = {
            'total_errors': len(error_indices),
            'error_rate': len(error_indices) / len(predictions),
            'error_types': {}
        }
        
        # Tipurile de erori (confuzii între clase)
        for i in error_indices:
            true_label = true_labels[i]
            pred_label = predictions[i]
            
            true_name = self.label_decoder.get(true_label, f"Class_{true_label}") if self.label_decoder else f"Class_{true_label}"
            pred_name = self.label_decoder.get(pred_label, f"Class_{pred_label}") if self.label_decoder else f"Class_{pred_label}"
            
            error_type = f"{true_name} -> {pred_name}"
            
            if error_type not in error_analysis['error_types']:
                error_analysis['error_types'][error_type] = []
            
            error_info = {
                'index': i,
                'true_label': true_label,
                'predicted_label': pred_label,
                'confidence': None
            }
            
            # Adăugarea încrederii dacă este disponibilă
            if 'prediction_probabilities' in self.results:
                confidence = np.max(self.results['prediction_probabilities'][i])
                error_info['confidence'] = confidence
            
            # Adăugarea textului dacă este disponibil
            if texts and i < len(texts):
                error_info['text'] = texts[i]
            
            error_analysis['error_types'][error_type].append(error_info)
        
        # Sortarea tipurilor de erori după frecvență
        for error_type in error_analysis['error_types']:
            error_analysis['error_types'][error_type] = sorted(
                error_analysis['error_types'][error_type],
                key=lambda x: x['confidence'] if x['confidence'] else 0,
                reverse=True
            )[:top_n]
        
        # Afișarea analizei
        print(f"\n=== ANALIZA ERORILOR ===")
        print(f"Total erori: {error_analysis['total_errors']}")
        print(f"Rata de eroare: {error_analysis['error_rate']:.4f}")
        
        print(f"\nTipurile de erori:")
        for error_type, errors_list in error_analysis['error_types'].items():
            print(f"\n{error_type}: {len(errors_list)} erori")
            for i, error in enumerate(errors_list[:3]):  # Primele 3 exemple
                conf_str = f", Încredere: {error['confidence']:.3f}" if error['confidence'] else ""
                text_str = f", Text: '{error['text'][:50]}...'" if 'text' in error else ""
                print(f"  {i+1}. Index {error['index']}{conf_str}{text_str}")
        
        return error_analysis
    
    def save_results(self, output_dir, prefix="evaluation"):
        """
        Salvează toate rezultatele evaluării.
        
        Args:
            output_dir (str): Directorul pentru salvare
            prefix (str): Prefixul pentru numele fișierelor
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Salvarea rezultatelor JSON
        results_path = os.path.join(output_dir, f"{prefix}_results.json")
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # Salvarea graficelor
        if self.results:
            # Matricea de confuzie
            conf_matrix_path = os.path.join(output_dir, f"{prefix}_confusion_matrix.png")
            self.plot_confusion_matrix(save_path=conf_matrix_path)
            plt.close()
            
            # Raportul de clasificare
            class_report_path = os.path.join(output_dir, f"{prefix}_classification_report.png")
            self.plot_classification_report(save_path=class_report_path)
            plt.close()
            
            # Încrederea în predicții (dacă există probabilități)
            if 'prediction_probabilities' in self.results:
                confidence_path = os.path.join(output_dir, f"{prefix}_confidence_analysis.png")
                self.plot_prediction_confidence(save_path=confidence_path)
                plt.close()
        
        print(f"Rezultatele evaluării salvate în {output_dir}")


def compare_models(results_list, model_names, save_path=None):
    """
    Compară performanța mai multor modele.
    
    Args:
        results_list (List[dict]): Lista cu rezultatele fiecărui model
        model_names (List[str]): Numele modelelor
        save_path (str): Calea pentru salvarea comparației
        
    Returns:
        pd.DataFrame: DataFrame cu comparația modelelor
    """
    if not MATPLOTLIB_AVAILABLE and save_path:
        print("Matplotlib nu este disponibil pentru salvarea graficelor. Doar DataFrame va fi returnat.")
    
    comparison_data = []
    
    for i, (results, name) in enumerate(zip(results_list, model_names)):
        comparison_data.append({
            'Model': name,
            'Accuracy': results.get('accuracy', 0),
            'Precision': results.get('precision_weighted', 0),
            'Recall': results.get('recall_weighted', 0),
            'F1-Score': results.get('f1_weighted', 0),
            'AUC': results.get('auc_score', 0) if results.get('auc_score') else 0
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Vizualizarea comparației
    if MATPLOTLIB_AVAILABLE:
        plt.figure(figsize=(12, 8))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(model_names))
    width = 0.2
    
    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, comparison_df[metric], width, label=metric)
    
        plt.xlabel('Modele')
        plt.ylabel('Scor')
        plt.title('Comparația Performanței Modelelor')
        plt.xticks(x + width * 1.5, model_names, rotation=45)
        plt.legend()
        plt.ylim(0, 1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparația modelelor salvată în {save_path}")
    
    return comparison_df


if __name__ == "__main__":
    # Exemplu de utilizare
    print("Test evaluator - necesită date reale pentru funcționare completă")
    
    # Simulare rezultate pentru testare
    np.random.seed(42)
    y_true = np.random.randint(0, 3, 100)
    y_pred = y_true.copy()
    # Introducem câteva erori
    error_indices = np.random.choice(100, 20, replace=False)
    y_pred[error_indices] = np.random.randint(0, 3, 20)
    
    # Test evaluator
    label_encoder = {0: 'negative', 1: 'neutral', 2: 'positive'}
    evaluator = ModelEvaluator(label_encoder=label_encoder)
    
    # Simulare X_test (nu este folosit în acest exemplu)
    X_test = np.random.randn(100, 10)
    
    results = evaluator.evaluate_model(X_test, y_true, y_pred)
    print("Test evaluator completat!")