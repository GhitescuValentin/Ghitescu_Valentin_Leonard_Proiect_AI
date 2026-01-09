"""
Modul pentru extragerea caracteristicilor din texte pentru analiza sentimentelor.
Include implementări pentru TF-IDF și embeddings cu modele pre-antrenate.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pickle
import os
from typing import List, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

# Imports pentru modele Transformer (vor fi încărcate doar dacă sunt disponibile)
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    AutoTokenizer = None
    AutoModel = None
    torch = None
    print("Transformers și torch nu sunt disponibile. Doar TF-IDF va fi utilizat.")


class TFIDFFeatureExtractor:
    """
    Extrage caracteristici folosind TF-IDF (Term Frequency-Inverse Document Frequency).
    
    TF-IDF este o metodă statistică pentru evaluarea importanței unui cuvânt
    într-un document relativă la o colecție de documente.
    """
    
    def __init__(self, max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95):
        """
        Inițializează extractorul TF-IDF.
        
        Args:
            max_features (int): Numărul maxim de caracteristici
            ngram_range (tuple): Gama de n-grame (ex: (1,2) pentru unigrame și bigrame)
            min_df (int): Frecvența minimă a termenilor
            max_df (float): Frecvența maximă a termenilor (pentru eliminarea stop words)
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        
        self.vectorizer = None
        self.is_fitted = False
    
    def fit(self, texts: List[str]):
        """
        Antrenează vectorizatorul TF-IDF pe corpus.
        
        Args:
            texts (List[str]): Lista de texte pentru antrenare
        """
        print(f"Antrenez TF-IDF cu {len(texts)} texte...")
        
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            lowercase=True,
            stop_words='english'
        )
        
        self.vectorizer.fit(texts)
        self.is_fitted = True
        
        print(f"TF-IDF antrenat cu {len(self.vectorizer.vocabulary_)} caracteristici.")
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transformă textele în vectori TF-IDF.
        
        Args:
            texts (List[str]): Lista de texte de transformat
            
        Returns:
            np.ndarray: Matricea de caracteristici TF-IDF
        """
        if not self.is_fitted:
            raise ValueError("Vectorizatorul trebuie antrenat mai întâi cu fit()")
        
        return self.vectorizer.transform(texts).toarray()
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Antrenează și transformă textele într-un singur pas.
        
        Args:
            texts (List[str]): Lista de texte
            
        Returns:
            np.ndarray: Matricea de caracteristici TF-IDF
        """
        self.fit(texts)
        return self.transform(texts)
    
    def get_feature_names(self) -> List[str]:
        """
        Returnează numele caracteristicilor (termenii vocabularului).
        
        Returns:
            List[str]: Lista cu termenii vocabularului
        """
        if not self.is_fitted:
            raise ValueError("Vectorizatorul trebuie antrenat mai întâi")
        
        return self.vectorizer.get_feature_names_out().tolist()
    
    def save(self, filepath: str):
        """
        Salvează vectorizatorul antrenat.
        
        Args:
            filepath (str): Calea pentru salvare
        """
        if not self.is_fitted:
            raise ValueError("Nu există vectorizator antrenat de salvat")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"Vectorizator TF-IDF salvat în {filepath}")
    
    def load(self, filepath: str):
        """
        Încarcă un vectorizator antrenat.
        
        Args:
            filepath (str): Calea către fișierul cu vectorizatorul
        """
        with open(filepath, 'rb') as f:
            self.vectorizer = pickle.load(f)
        self.is_fitted = True
        print(f"TF-IDF Vectorizer loaded from {filepath}")


class BERTFeatureExtractor:
    """
    Extrage caracteristici folosind modele BERT pre-antrenate.
    
    BERT (Bidirectional Encoder Representations from Transformers) oferă
    reprezentări contextuale ale cuvintelor, capturând semnificația semantică.
    """
    
    def __init__(self, model_name='distilbert-base-uncased', max_length=512):
        """
        Inițializează extractorul BERT.
        
        Args:
            model_name (str): Numele modelului BERT de utilizat
            max_length (int): Lungimea maximă a secvențelor
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers nu este instalat. Instalează cu: pip install transformers torch")
        
        self.model_name = model_name
        self.max_length = max_length
        
        print(f"Încărcare model {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Setează modelul în modul evaluare
        self.model.eval()
        
        # Verifică dacă GPU este disponibil
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        print(f"Model BERT încărcat pe {self.device}")
    
    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encodează textele folosind BERT.
        
        Args:
            texts (List[str]): Lista de texte de encodat
            batch_size (int): Dimensiunea batch-ului pentru procesare
            
        Returns:
            np.ndarray: Matricea de embeddings BERT
        """
        embeddings = []
        
        print(f"Encodez {len(texts)} texte cu BERT (batch_size={batch_size})...")
        
        # Procesare în batch-uri
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenizare
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Mutare pe device (GPU/CPU)
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            # Generare embeddings
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Folosim pooler_output sau media ultimului hidden state
                if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                    batch_embeddings = outputs.pooler_output
                else:
                    # Media pe dimensiunea secvenței
                    batch_embeddings = outputs.last_hidden_state.mean(dim=1)
                
                embeddings.append(batch_embeddings.cpu().numpy())
            
            if (i // batch_size + 1) % 10 == 0:
                print(f"Procesat batch {i // batch_size + 1}/{(len(texts) + batch_size - 1) // batch_size}")
        
        # Concatenare rezultate
        all_embeddings = np.vstack(embeddings)
        print(f"Embeddings BERT generat: {all_embeddings.shape}")
        
        return all_embeddings
    
    def save_embeddings(self, embeddings: np.ndarray, filepath: str):
        """
        Salvează embeddings-urile generate.
        
        Args:
            embeddings (np.ndarray): Embeddings-urile de salvat
            filepath (str): Calea pentru salvare
        """
        np.save(filepath, embeddings)
        print(f"Embeddings salvat în {filepath}")
    
    def load_embeddings(self, filepath: str) -> np.ndarray:
        """
        Încarcă embeddings-uri salvate.
        
        Args:
            filepath (str): Calea către fișier
            
        Returns:
            np.ndarray: Embeddings-urile încărcate
        """
        embeddings = np.load(filepath)
        print(f"Embeddings încărcat din {filepath}: {embeddings.shape}")
        return embeddings


class FeatureExtractor:
    """
    Clasă principală pentru extragerea caracteristicilor cu multiple metode.
    
    Combină TF-IDF și BERT pentru flexibilitate maximă.
    """
    
    def __init__(self, method='tfidf', **kwargs):
        """
        Inițializează extractorul de caracteristici.
        
        Args:
            method (str): Metoda de extragere ('tfidf' sau 'bert')
            **kwargs: Parametri specifici metodei alese
        """
        self.method = method.lower()
        
        if self.method == 'tfidf':
            self.extractor = TFIDFFeatureExtractor(**kwargs)
        elif self.method == 'bert':
            self.extractor = BERTFeatureExtractor(**kwargs)
        else:
            raise ValueError("Metoda trebuie să fie 'tfidf' sau 'bert'")
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Antrenează și transformă textele.
        
        Args:
            texts (List[str]): Lista de texte
            
        Returns:
            np.ndarray: Matricea de caracteristici
        """
        if self.method == 'tfidf':
            return self.extractor.fit_transform(texts)
        elif self.method == 'bert':
            return self.extractor.encode_texts(texts)
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transformă texte noi folosind extractorul antrenat.
        
        Args:
            texts (List[str]): Lista de texte noi
            
        Returns:
            np.ndarray: Matricea de caracteristici
        """
        if self.method == 'tfidf':
            return self.extractor.transform(texts)
        elif self.method == 'bert':
            return self.extractor.encode_texts(texts)
    
    def save(self, filepath: str):
        """
        Salvează extractorul antrenat.
        
        Args:
            filepath (str): Calea pentru salvare
        """
        if self.method == 'tfidf':
            self.extractor.save(filepath)
        else:
            print("Salvarea nu este implementată pentru BERT (modelul este re-încărcat la fiecare utilizare)")


def compare_methods(texts: List[str], labels: List[str], test_size: float = 0.2):
    """
    Compară performența TF-IDF vs BERT pe un set de date.
    
    Args:
        texts (List[str]): Lista de texte
        labels (List[str]): Lista de etichete
        test_size (float): Proporția pentru testare
        
    Returns:
        dict: Rezultatele comparației
    """
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    
    # Împărțirea datelor
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=42
    )
    
    results = {}
    
    # Test TF-IDF
    print("Testez TF-IDF...")
    tfidf_extractor = FeatureExtractor('tfidf')
    X_train_tfidf = tfidf_extractor.fit_transform(X_train)
    X_test_tfidf = tfidf_extractor.transform(X_test)
    
    clf_tfidf = LogisticRegression(random_state=42)
    clf_tfidf.fit(X_train_tfidf, y_train)
    y_pred_tfidf = clf_tfidf.predict(X_test_tfidf)
    
    results['tfidf'] = classification_report(y_test, y_pred_tfidf, output_dict=True)
    
    # Test BERT (doar dacă este disponibil)
    if TRANSFORMERS_AVAILABLE:
        print("Testez BERT...")
        bert_extractor = FeatureExtractor('bert')
        X_train_bert = bert_extractor.fit_transform(X_train)
        X_test_bert = bert_extractor.transform(X_test)
        
        clf_bert = LogisticRegression(random_state=42, max_iter=1000)
        clf_bert.fit(X_train_bert, y_train)
        y_pred_bert = clf_bert.predict(X_test_bert)
        
        results['bert'] = classification_report(y_test, y_pred_bert, output_dict=True)
    
    return results


if __name__ == "__main__":
    # Exemplu de utilizare
    sample_texts = [
        "I love this product! It's amazing!",
        "This is terrible, worst experience ever",
        "It's okay, nothing special",
        "Great service, highly recommend!",
        "Poor quality, waste of money"
    ]
    
    print("Test TF-IDF:")
    tfidf_extractor = FeatureExtractor('tfidf', max_features=1000)
    tfidf_features = tfidf_extractor.fit_transform(sample_texts)
    print(f"TF-IDF features shape: {tfidf_features.shape}")
    
    if TRANSFORMERS_AVAILABLE:
        print("\nTest BERT:")
        bert_extractor = FeatureExtractor('bert')
        bert_features = bert_extractor.fit_transform(sample_texts)
        print(f"BERT features shape: {bert_features.shape}")
    else:
        print("\nBERT nu este disponibil în acest environment.")