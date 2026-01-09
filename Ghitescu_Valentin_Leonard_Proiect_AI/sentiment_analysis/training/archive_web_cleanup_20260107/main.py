"""
Script principal pentru executarea completă a pipeline-ului de analiză a sentimentelor.
Poate fi rulat pentru a antrena modele și a evalua performanța sistemului.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Implementare simplificată pentru funcționare rapidă
print("Folosesc implementare simplificata pentru sentiment analysis...")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
import pickle
import json
import re

# Definim clase și funcții simplificate pentru funcționare rapidă
class TextPreprocessor:
    def preprocess_text(self, text):
        """Improved preprocessing: lowercase, URLs/mentions/hashtags removal, negation handling, emoticons mapping, and whitespace normalization."""
        if pd.isna(text) or not text:
            return ""
        text = str(text)
        # Map common emoticons to tokens
        emoticons = {
            r':\)': ' smile ', r':-\)': ' smile ', r':D': ' grin ', r':\(': ' sad ', r':-\(': ' sad ', r";\)": ' wink '
        }
        for patt, rep in emoticons.items():
            text = re.sub(patt, rep, text)

        # Lowercase and remove URLs/mentions/hashtags
        text = text.lower()
        text = re.sub(r'http[s]?://\S+', ' ', text)
        text = re.sub(r'@\w+', ' ', text)
        text = re.sub(r'#\w+', ' ', text)

        # Handle simple negation: join 'nu <word>' -> 'not_<word>' to preserve scope for model
        text = re.sub(r'\bnu\s+(\w+)', r'not_\1', text)

        # Remove special characters but keep Romanian diacritics and underscores (for negation token)
        text = re.sub(r'[^\w\s_\u0103\u00e2\u00ee\u0219\u021b\u0102\u00c2\u00ce\u0218\u021a]', ' ', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

class FeatureExtractor:
    def __init__(self):
        # Use word n-grams up to tri-grams and sublinear tf to better capture small text signals
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 3), sublinear_tf=True)
    
    def fit_transform(self, texts):
        return self.vectorizer.fit_transform(texts)
    
    def transform(self, texts):
        return self.vectorizer.transform(texts)

class ClassicalMLTrainer:
    def __init__(self):
        self.model = LogisticRegression(random_state=42, max_iter=1000)
    
    def train(self, X, y):
        # Use a small GridSearchCV to find best regularization strength for logistic regression
        try:
            from sklearn.model_selection import GridSearchCV
            param_grid = {'C': [0.01, 0.1, 1, 10]}
            clf = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
            grid = GridSearchCV(clf, param_grid, scoring='f1_weighted', cv=3, n_jobs=-1)
            grid.fit(X, y)
            self.model = grid.best_estimator_
        except Exception:
            # Fallback to default fit if GridSearchCV not available or fails
            self.model.fit(X, y)
        return self.model

class ModelEvaluator:
    def evaluate(self, model, X_test, y_test):
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        return {"accuracy": accuracy, "f1_score": f1, "predictions": y_pred}

def train_model(df, model_type='logistic_regression', feature_method='tfidf', output_dir="models", use_grid_search=False):
    """Antrenează un model simplu de sentiment analysis."""
    print(f"Antrenez model {model_type}...")
    
    # Preprocesare
    preprocessor = TextPreprocessor()
    df['processed_text'] = df['text'].apply(preprocessor.preprocess_text)
    
    # Elimină textele goale
    df = df[df['processed_text'].str.len() > 0]
    
    # Encodare labels
    label_encoder = {'negative': 0, 'neutral': 1, 'positive': 2}
    df['encoded_sentiment'] = df['sentiment'].map(label_encoder)
    
    # Split data (adjust test_size for small datasets)
    min_class_count = df['encoded_sentiment'].value_counts().min()
    if len(df) < 10 or min_class_count < 2:
        # For very small datasets, use simple split without stratification
        X_train, X_test, y_train, y_test = train_test_split(
            df['processed_text'], df['encoded_sentiment'], 
            test_size=0.3, random_state=42
        )
    else:
        # For larger datasets, use stratified split
        X_train, X_test, y_train, y_test = train_test_split(
            df['processed_text'], df['encoded_sentiment'], 
            test_size=0.2, random_state=42, stratify=df['encoded_sentiment']
        )
    
    # Feature extraction
    extractor = FeatureExtractor()
    X_train_vec = extractor.fit_transform(X_train)
    X_test_vec = extractor.transform(X_test)
    
    # Model training
    trainer = ClassicalMLTrainer()
    model = trainer.train(X_train_vec, y_train)
    
    # Evaluation
    evaluator = ModelEvaluator()
    results = evaluator.evaluate(model, X_test_vec, y_test)
    
    # Save model artifacts in `best_model` subfolder for compatibility with the web app
    best_dir = os.path.join(output_dir, 'best_model')
    os.makedirs(best_dir, exist_ok=True)

    # Save model and feature extractor separately
    with open(os.path.join(best_dir, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)

    with open(os.path.join(best_dir, 'feature_extractor.pkl'), 'wb') as f:
        pickle.dump(extractor.vectorizer, f)

    # Save label encoder and decoder
    label_decoder = {v: k for k, v in label_encoder.items()}  # {0: 'negative', ...}
    with open(os.path.join(best_dir, 'label_encoder.json'), 'w', encoding='utf-8') as f:
        json.dump({'label_encoder': label_encoder, 'label_decoder': label_decoder}, f, ensure_ascii=False, indent=2)

    # Optional metadata
    with open(os.path.join(best_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump({'model_type': model_type, 'trained_at': datetime.now().isoformat()}, f, ensure_ascii=False, indent=2)

    results['model_path'] = best_dir
    results['model_type'] = model_type

    return results

def compare_models(results_list, model_names, save_path=None):
    """Compară rezultatele modelelor."""
    comparison_data = []
    for i, (results, name) in enumerate(zip(results_list, model_names)):
        comparison_data.append({
            'Model': name,
            'Accuracy': results.get('accuracy', 0),
            'F1-Score': results.get('f1_score', 0)
        })
    
    return pd.DataFrame(comparison_data)

def load_data(path):
    """Încarcă date din fișier."""
    if os.path.exists(path):
        return pd.read_csv(path)
    else:
        # Return sample data dacă fișierul nu există
        return create_sample_data(100)

def explore_data(df):
    """Explorează dataset-ul."""
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    if 'sentiment' in df.columns:
        print("Sentiment distribution:")
        print(df['sentiment'].value_counts())
    return {"shape": df.shape, "columns": list(df.columns)}

def create_sample_data(n_samples):
    """Creează date sample pentru testare."""
    import random
    
    # Exemple în română și engleză
    positive_texts = [
        "Sunt foarte fericit cu acest produs!",
        "Imi place foarte mult!",
        "Excelent, recomand!",
        "Minunat, exact ce cautam!",
        "Perfect, multumesc!",
        "I love this product!",
        "Amazing quality!",
        "Excellent service!",
        "Perfect, thank you!",
        "Great experience!"
    ] * (n_samples // 30 + 1)
    
    negative_texts = [
        "Sunt foarte dezamagit.",
        "Nu imi place deloc.",
        "Groaznic, nu recomand!",
        "Foarte rau, pierdere de timp.",
        "Dezastru total!",
        "I hate this product!",
        "Terrible quality!",
        "Worst experience ever!",
        "Don't buy this!",
        "Complete waste of money!"
    ] * (n_samples // 30 + 1)
    
    neutral_texts = [
        "Este ok, nimic special.",
        "Normal, fara impresii deosebite.",
        "Decent, dar poate fi imbunatatit.",
        "Satisfacator pentru pret.",
        "In regula, indeplineste scopul.",
        "It's okay, nothing special.",
        "Average quality.",
        "Fair enough.",
        "Decent product.",
        "Works as expected."
    ] * (n_samples // 30 + 1)
    
    # Crează dataset balansat
    texts = []
    sentiments = []
    
    samples_per_class = n_samples // 3
    
    for i in range(samples_per_class):
        texts.append(positive_texts[i % len(positive_texts)])
        sentiments.append('positive')
        
        texts.append(negative_texts[i % len(negative_texts)])
        sentiments.append('negative')
        
        texts.append(neutral_texts[i % len(neutral_texts)])
        sentiments.append('neutral')
    
    # Adaugă restul pentru a ajunge la n_samples
    remaining = n_samples - len(texts)
    for i in range(remaining):
        if i % 3 == 0:
            texts.append(positive_texts[i % len(positive_texts)])
            sentiments.append('positive')
        elif i % 3 == 1:
            texts.append(negative_texts[i % len(negative_texts)])
            sentiments.append('negative')
        else:
            texts.append(neutral_texts[i % len(neutral_texts)])
            sentiments.append('neutral')
    
    # Shuffle data
    combined = list(zip(texts, sentiments))
    random.shuffle(combined)
    texts, sentiments = zip(*combined)
    
    return pd.DataFrame({
        "text": texts[:n_samples],
        "sentiment": sentiments[:n_samples]
    })

def split_data_stratified(df, test_size=0.2):
    """Split stratificat al datelor."""
    train_df, test_df = train_test_split(df, test_size=test_size, stratify=df['sentiment'], random_state=42)
    return train_df, test_df

def create_sample_dataset(n_samples=2000, save_path="data/sample_dataset.csv"):
    """Creează și salvează un dataset sample pentru testare."""
    print(f"Creez dataset sample cu {n_samples} exemple...")
    
    # Crearea dataset-ului
    df = create_sample_data(n_samples)
    
    # Salvarea dataset-ului
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    
    print(f"Dataset salvat in {save_path}")
    return df

def run_preprocessing(df, save_processed=True):
    """Execută preprocesarea datelor."""
    print("Incep preprocesarea datelor...")
    
    # Inițializarea preprocessorului
    preprocessor = TextPreprocessor()
    
    # Aplicarea preprocesării
    df['processed_text'] = df['text'].apply(lambda x: preprocessor.preprocess_text(x))
    
    # Eliminarea textelor goale
    initial_count = len(df)
    df = df[df['processed_text'].str.len() > 0].copy()
    after_empty_removal = len(df)

    # Eliminarea duplicatelor pe baza textului procesat pentru a evita leakage-ul
    before_dedup = len(df)
    df = df.drop_duplicates(subset=['processed_text']).reset_index(drop=True)
    after_dedup = len(df)
    duplicates_removed = before_dedup - after_dedup
    
    print(f"   • Texte initiale: {initial_count:,}")
    print(f"   • Texte dupa eliminarea textelor goale: {after_empty_removal:,}")
    print(f"   • Duplicate eliminate: {duplicates_removed:,}")
    print(f"   • Texte finale: {after_dedup:,}")
    
    if save_processed:
        processed_path = "data/processed_dataset.csv"
        df.to_csv(processed_path, index=False)
        print(f"   • Dataset procesat salvat in {processed_path}")
    
    return df, preprocessor

def run_training(df, models_to_train=None, output_dir="models"):
    """Execută antrenarea modelelor."""
    if models_to_train is None:
        models_to_train = ['logistic_regression']
    
    print(f"Incep antrenarea a {len(models_to_train)} modele...")
    
    results = {}
    
    for model_type in models_to_train:
        print(f"\nAntrenez {model_type}...")
        try:
            result = train_model(
                df, 
                model_type=model_type,
                feature_method='tfidf',
                output_dir=output_dir,
                use_grid_search=False  # Dezactivat pentru viteză
            )
            results[model_type] = result
            print(f"{model_type} antrenat cu succes!")
        except Exception as e:
            print(f"Eroare la antrenarea {model_type}: {str(e)}")
    
    return results

def run_evaluation(results, df):
    """Execută evaluarea și comparația modelelor."""
    print("Incep evaluarea modelelor...")
    
    if not results:
        print("Nu exista rezultate de evaluat!")
        return None
    
    # Comparația modelelor
    model_names = list(results.keys())
    results_list = list(results.values())
    
    comparison_df = compare_models(results_list, model_names, save_path="results/model_comparison.png")
    
    print("Evaluarea completa!")
    print("\nComparatia finala:")
    print(comparison_df.to_string(index=False))
    
    # Identificarea celui mai bun model
    best_model_idx = comparison_df['F1-Score'].idxmax()
    best_model_name = comparison_df.iloc[best_model_idx]['Model']
    
    print(f"\nCel mai bun model: {best_model_name}")
    print(f"   • F1-Score: {comparison_df.iloc[best_model_idx]['F1-Score']:.4f}")
    print(f"   • Acuratete: {comparison_df.iloc[best_model_idx]['Accuracy']:.4f}")
    
    return comparison_df, best_model_name

def generate_report(df, results, comparison_df, best_model_name, output_path="results/final_report.txt"):
    """Generează un raport final cu toate rezultatele."""
    print("Generez raportul final...")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("RAPORT FINAL - SISTEM DE ANALIZA A SENTIMENTELOR\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Data generarii: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Informații despre dataset
        f.write("INFORMATII DATASET:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Total texte: {len(df):,}\n")
        f.write(f"Distributia claselor:\n")
        for sentiment, count in df['sentiment'].value_counts().items():
            percentage = (count / len(df)) * 100
            f.write(f"  • {sentiment.title()}: {count:,} ({percentage:.1f}%)\n")
        f.write(f"Lungime medie text: {df['text'].str.len().mean():.1f} caractere\n")
        f.write(f"Numar mediu cuvinte: {df['text'].str.split().str.len().mean():.1f}\n\n")
        
        # Rezultatele modelelor
        f.write("REZULTATELE MODELELOR:\n")
        f.write("-" * 30 + "\n")
        if comparison_df is not None:
            f.write(comparison_df.to_string(index=False))
            f.write(f"\n\nCel mai bun model: {best_model_name}\n")
        else:
            f.write("Nu s-au obtinut rezultate valide.\n")
        
        f.write("\n\nRECOMANDARI:\n")
        f.write("-" * 20 + "\n")
        f.write("1. Pentru imbunatatirea performantei, considerati:\n")
        f.write("   • Utilizarea unui dataset mai mare si diversificat\n")
        f.write("   • Fine-tuning pe modele BERT pentru acuratete superioara\n")
        f.write("   • Implementarea tehnicilor de data augmentation\n")
        f.write("2. Pentru aplicatii practice:\n")
        f.write("   • Testati sistemul pe date reale din social media\n")
        f.write("   • Implementati sistem de feedback pentru imbunatatire continua\n")
        f.write("   • Monitorizati performanta in timp pentru drift detection\n\n")
        
        # Nota tehnica despre imbunatatiri recente
        f.write("NOTA TEHNICA:\n")
        f.write(" • Preprocesare imbunatatita: manipulare negatii, tokenizare emoticoane, normalizare\n")
        f.write(" • Feature extraction: TF-IDF cu n-gramuri 1-3 si sublinear_tf pentru semnale mai bune in texte scurte\n")
        f.write(" • Model tuning: GridSearchCV pentru LogisticRegression (C tuning) si salvare model/artifacts pentru interfata web\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("Raport generat de Sistemul de Analiza a Sentimentelor\n")
        f.write("=" * 80 + "\n")
    
    print(f"Raport salvat in {output_path}")

def main():
    """Funcția principală care orchestrează întregul pipeline."""
    parser = argparse.ArgumentParser(description='Pipeline complet pentru analiza sentimentelor')
    parser.add_argument('--data-path', type=str, help='Calea catre dataset (optional)')
    parser.add_argument('--n-samples', type=int, default=500, help='Numarul de exemple pentru dataset sample')
    parser.add_argument('--models', nargs='+', default=['logistic_regression'], 
                       help='Modelele de antrenat')
    parser.add_argument('--output-dir', type=str, default='models', help='Directorul pentru salvarea modelelor')
    parser.add_argument('--skip-training', action='store_true', help='Sare peste antrenare')
    
    args = parser.parse_args()
    
    print("PIPELINE COMPLET - ANALIZA SENTIMENTE")
    print("=" * 60)
    print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Modele de antrenat: {', '.join(args.models)}")
    print("=" * 60)
    
    # ETAPA 1: Încărcarea sau crearea datelor
    print("\n1. INCARCAREA DATELOR")
    print("-" * 30)
    
    if args.data_path and os.path.exists(args.data_path):
        print(f"Incarcare date din {args.data_path}...")
        df = load_data(args.data_path)
    else:
        print("Creez dataset sample pentru demonstratie...")
        df = create_sample_dataset(args.n_samples)
    
    # Explorarea datelor
    stats = explore_data(df)
    
    # ETAPA 2: Preprocesarea
    print("\n2. PREPROCESAREA DATELOR")
    print("-" * 30)
    
    df, preprocessor = run_preprocessing(df)
    
    # ETAPA 3: Antrenarea modelelor
    results = {}
    if not args.skip_training:
        print("\n3. ANTRENAREA MODELELOR")
        print("-" * 30)
        
        results = run_training(df, args.models, args.output_dir)
    else:
        print("\n3. ANTRENAREA SARITA")
        print("-" * 30)
        print("Antrenarea a fost sarita conform parametrilor.")
    
    # ETAPA 4: Evaluarea
    print("\n4. EVALUAREA MODELELOR")
    print("-" * 30)
    
    comparison_df = None
    best_model_name = None
    
    if results:
        comparison_df, best_model_name = run_evaluation(results, df)
    else:
        print("Nu exista modele antrenate pentru evaluare.")
    
    # ETAPA 5: Generarea raportului
    print("\n5. GENERAREA RAPORTULUI")
    print("-" * 30)
    
    generate_report(df, results, comparison_df, best_model_name)
    
    # Finalizare
    print("\nPIPELINE COMPLET!")
    print("=" * 60)
    print("Toate etapele au fost finalizate cu succes!")
    
    if best_model_name:
        print(f"Cel mai bun model: {best_model_name}")
    
    print("\nFisiere generate:")
    print("   • data/sample_dataset.csv - Dataset-ul original")
    print("   • data/processed_dataset.csv - Dataset-ul procesat")
    print("   • models/ - Modelele antrenate")
    print("   • results/final_report.txt - Raportul final")
    
    print("\nPentru interfata web, ruleaza:")
    print("   streamlit run web_app/app.py")

print("Implementare simplificata incarcata cu succes!")

if __name__ == "__main__":
    main()