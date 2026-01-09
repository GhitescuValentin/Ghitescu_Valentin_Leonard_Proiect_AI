"""
Modul pentru antrenarea modelelor de analiză a sentimentelor.
Include modele clasice (Logistic Regression, SVM) și modele neuronale (BERT).
"""

import pandas as pd
import numpy as np
import pickle
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Imports pentru ML clasic
try:
    from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.metrics import precision_recall_fscore_support
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Scikit-learn nu este disponibil.")

# Imports pentru modele Transformer - opționale
TRANSFORMERS_AVAILABLE = False
try:
    # Încercăm să importăm bibliotecile pentru BERT
    import importlib
    transformers_spec = importlib.util.find_spec("transformers")
    torch_spec = importlib.util.find_spec("torch")
    
    if transformers_spec is not None and torch_spec is not None:
        # Import doar dacă biblioteca este disponibilă
        transformers = importlib.import_module("transformers")
        torch = importlib.import_module("torch")
        
        AutoTokenizer = transformers.AutoTokenizer
        AutoModelForSequenceClassification = transformers.AutoModelForSequenceClassification
        TrainingArguments = transformers.TrainingArguments
        Trainer = transformers.Trainer
        pipeline = transformers.pipeline
        Dataset = torch.utils.data.Dataset
        
        TRANSFORMERS_AVAILABLE = True
    else:
        # Bibliotecile nu sunt disponibile
        AutoTokenizer = None
        AutoModelForSequenceClassification = None
        TrainingArguments = None
        Trainer = None
        pipeline = None
        Dataset = None
        torch = None
    
    if Dataset is not None:
        class SentimentDataset(Dataset):
            """
            Dataset personalizat pentru antrenarea modelelor BERT cu PyTorch.
            """
            
            def __init__(self, texts, labels, tokenizer, max_length=512):
                """
                Inițializează dataset-ul.
                
                Args:
                    texts (List[str]): Lista de texte
                    labels (List[int]): Lista de etichete (0=negativ, 1=neutru, 2=pozitiv)
                    tokenizer: Tokenizer-ul BERT
                    max_length (int): Lungimea maximă a secvențelor
                """
                super().__init__()
                self.texts = texts
                self.labels = labels
                self.tokenizer = tokenizer
                self.max_length = max_length
            
            def __len__(self):
                return len(self.texts)
            
            def __getitem__(self, idx):
                text = str(self.texts[idx])
                label = self.labels[idx]
                
                # Tokenizare
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                
                return {
                    'input_ids': encoding['input_ids'].flatten(),
                    'attention_mask': encoding['attention_mask'].flatten(),
                    'labels': torch.tensor(label, dtype=torch.long)
                }
    else:
        # Placeholder class când transformers nu e disponibil
        class SentimentDataset:
            def __init__(self, *args, **kwargs):
                raise ImportError("Transformers și PyTorch nu sunt instalate. Pentru BERT, instalați: pip install transformers torch")
    
except ImportError as e:
    print(f"Transformers/PyTorch nu este disponibil: {e}")
    print("Folosind doar modele clasice de machine learning.")
    
    # Clasă dummy pentru compatibilitate
    class SentimentDataset:
        def __init__(self, *args, **kwargs):
            raise ImportError("Transformers package nu este instalat. Pentru a folosi BERT, instalați: pip install transformers torch")

# Import opțional pentru feature extraction
try:
    from feature_extraction import FeatureExtractor
except ImportError:
    print("FeatureExtractor nu este disponibil. Folosind TfidfVectorizer direct.")
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    class FeatureExtractor:
        """Implementare simplificată a feature extractor-ului."""
        def __init__(self, method='tfidf', max_features=1000, ngram_range=(1, 2)):
            self.method = method
            self.vectorizer = TfidfVectorizer(
                max_features=max_features, 
                ngram_range=ngram_range,
                lowercase=True
            )
            self.is_fitted = False
        
        def fit_transform(self, texts):
            """Antrenează și transformă textele."""
            self.is_fitted = True
            return self.vectorizer.fit_transform(texts)
        
        def transform(self, texts):
            """Transformă textele folosind vectorizer-ul antrenat."""
            if not self.is_fitted:
                raise ValueError("FeatureExtractor must be fitted first.")
            return self.vectorizer.transform(texts)
        
        def get_feature_names(self):
            """Returnează numele feature-urilor."""
            if not self.is_fitted:
                return []
            return self.vectorizer.get_feature_names_out().tolist()



class ClassicalMLTrainer:
    """
    Trainer pentru modele clasice de machine learning.
    
    Suportă Logistic Regression, SVM și Random Forest.
    """
    
    def __init__(self, model_type='logistic_regression'):
        """
        Inițializează trainer-ul.
        
        Args:
            model_type (str): Tipul modelului ('logistic_regression', 'svm', 'random_forest')
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn este necesar pentru modelele clasice")
        
        self.model_type = model_type
        self.model = None
        self.feature_extractor = None
        self.label_encoder = None
        self.is_trained = False
        
        # Inițializarea modelului
        self._initialize_model()
    
    def _initialize_model(self):
        """Inițializează modelul pe baza tipului specificat."""
        if self.model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=42,
                max_iter=1000,
                class_weight='balanced'
            )
        elif self.model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                random_state=42,
                probability=True,
                class_weight='balanced'
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced'
            )
        else:
            raise ValueError(f"Model type '{self.model_type}' nu este suportat")
    
    def prepare_data(self, df, text_column='processed_text', target_column='sentiment',
                    feature_method='tfidf', test_size=0.2):
        """
        Pregătește datele pentru antrenare.
        
        Args:
            df (pd.DataFrame): DataFrame cu datele
            text_column (str): Coloana cu textele
            target_column (str): Coloana cu etichetele
            feature_method (str): Metoda de extragere caracteristici ('tfidf' sau 'bert')
            test_size (float): Proporția pentru setul de test
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("Pregătesc datele pentru antrenare...")
        
        # Extragerea textelor și etichetelor
        texts = df[text_column].tolist()
        labels = df[target_column].tolist()
        
        # Encodarea etichetelor
        unique_labels = sorted(list(set(labels)))
        self.label_encoder = {label: idx for idx, label in enumerate(unique_labels)}
        self.label_decoder = {idx: label for label, idx in self.label_encoder.items()}
        
        encoded_labels = [self.label_encoder[label] for label in labels]
        
        print(f"Etichete detectate: {unique_labels}")
        print(f"Mapping etichete: {self.label_encoder}")
        
        # Extragerea caracteristicilor
        self.feature_extractor = FeatureExtractor(feature_method)
        X = self.feature_extractor.fit_transform(texts)
        
        # Împărțirea în train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, encoded_labels, test_size=test_size, random_state=42, stratify=encoded_labels
        )
        
        print(f"Set de antrenare: {X_train.shape[0]} exemple")
        print(f"Set de test: {X_test.shape[0]} exemple")
        print(f"Dimensiunea caracteristicilor: {X_train.shape[1]}")
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train, use_grid_search=False):
        """
        Antrenează modelul.
        
        Args:
            X_train: Datele de antrenare
            y_train: Etichetele de antrenare
            use_grid_search (bool): Utilizează grid search pentru optimizarea hiperparametrilor
        """
        print(f"Antrenez modelul {self.model_type}...")
        
        if use_grid_search:
            self._train_with_grid_search(X_train, y_train)
        else:
            self.model.fit(X_train, y_train)
        
        self.is_trained = True
        print("Antrenarea completă!")
    
    def _train_with_grid_search(self, X_train, y_train):
        """Antrenează cu optimizarea hiperparametrilor."""
        print("Utilizez Grid Search pentru optimizarea hiperparametrilor...")
        
        if self.model_type == 'logistic_regression':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            }
        elif self.model_type == 'svm':
            param_grid = {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.01, 0.1]
            }
        elif self.model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10]
            }
        
        grid_search = GridSearchCV(
            self.model, param_grid, 
            cv=5, scoring='f1_weighted', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        self.model = grid_search.best_estimator_
        
        print(f"Cei mai buni parametri: {grid_search.best_params_}")
        print(f"Cel mai bun scor CV: {grid_search.best_score_:.4f}")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluează modelul pe setul de test.
        
        Args:
            X_test: Datele de test
            y_test: Etichetele de test
            
        Returns:
            dict: Dicționar cu metricile de evaluare
        """
        if not self.is_trained:
            raise ValueError("Modelul trebuie antrenat mai întâi")
        
        print("Evaluez modelul...")
        
        # Predicții
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Calculul metricilor
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted'
        )
        
        # Raportul detaliat
        target_names = [self.label_decoder[idx] for idx in sorted(self.label_decoder.keys())]
        report = classification_report(
            y_test, y_pred, 
            target_names=target_names,
            output_dict=True
        )
        
        # Matricea de confuzie
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': report,
            'confusion_matrix': conf_matrix.tolist(),
            'predictions': y_pred.tolist(),
            'prediction_probabilities': y_pred_proba.tolist()
        }
        
        # Afișarea rezultatelor
        print(f"\n=== Rezultate Evaluare ===")
        print(f"Acuratețe: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        print(f"\nRaport detaliat:")
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        return results
    
    def predict(self, texts):
        """
        Face predicții pe texte noi.
        
        Args:
            texts (List[str]): Lista de texte pentru predicție
            
        Returns:
            dict: Dicționar cu predicțiile și probabilitățile
        """
        if not self.is_trained:
            raise ValueError("Modelul trebuie antrenat mai întâi")
        
        # Extragerea caracteristicilor
        X = self.feature_extractor.transform(texts)
        
        # Predicții
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Decodarea etichetelor
        predicted_labels = [self.label_decoder[str(int(pred))] for pred in predictions]
        
        results = {
            'predictions': predicted_labels,
            'probabilities': probabilities.tolist(),
            'confidence': [max(prob) for prob in probabilities]
        }
        
        return results
    
    def save_model(self, model_dir):
        """
        Salvează modelul antrenat.
        
        Args:
            model_dir (str): Directorul pentru salvare
        """
        if not self.is_trained:
            raise ValueError("Nu există model antrenat de salvat")
        
        os.makedirs(model_dir, exist_ok=True)
        
        # Salvarea modelului
        model_path = os.path.join(model_dir, 'model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Salvarea feature extractor-ului
        feature_path = os.path.join(model_dir, 'feature_extractor.pkl')
        self.feature_extractor.save(feature_path)
        
        # Salvarea label encoder-ului
        encoder_path = os.path.join(model_dir, 'label_encoder.json')
        with open(encoder_path, 'w') as f:
            json.dump({
                'label_encoder': self.label_encoder,
                'label_decoder': self.label_decoder
            }, f)
        
        # Salvarea metadatelor
        metadata = {
            'model_type': self.model_type,
            'timestamp': datetime.now().isoformat(),
            'feature_method': self.feature_extractor.method
        }
        
        metadata_path = os.path.join(model_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Model salvat în {model_dir}")
    
    def load_model(self, model_dir):
        """
        Încarcă un model salvat.
        
        Args:
            model_dir (str): Directorul cu modelul salvat
        """
        # Încărcarea modelului
        model_path = os.path.join(model_dir, 'model.pkl')
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # Încărcarea feature extractor-ului
        feature_path = os.path.join(model_dir, 'feature_extractor.pkl')
        from feature_extraction import TFIDFFeatureExtractor
        self.feature_extractor = TFIDFFeatureExtractor()
        self.feature_extractor.load(feature_path)
        
        # Încărcarea label encoder-ului
        encoder_path = os.path.join(model_dir, 'label_encoder.json')
        with open(encoder_path, 'r') as f:
            encoder_data = json.load(f)
            self.label_encoder = encoder_data['label_encoder']
            self.label_decoder = encoder_data['label_decoder']
        
        self.is_trained = True
        print(f"Model loaded from {model_dir}")


class BERTTrainer:
    """
    Trainer pentru modele BERT fine-tuned.
    
    Utilizează Hugging Face Transformers pentru fine-tuning pe date specifice.
    """
    
    def __init__(self, model_name='distilbert-base-uncased', num_labels=3):
        """
        Inițializează trainer-ul BERT.
        
        Args:
            model_name (str): Numele modelului BERT
            num_labels (int): Numărul de clase pentru clasificare
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers este necesar pentru BERT")
        
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer = None
        self.model = None
        self.trainer = None
        self.label_encoder = None
        self.label_decoder = None
        
        # Inițializarea modelului și tokenizer-ului
        self._initialize_model()
    
    def _initialize_model(self):
        """Inițializează modelul și tokenizer-ul BERT."""
        print(f"Încărcare model BERT: {self.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        
        # GPU support
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        print(f"Model BERT încărcat pe {self.device}")
    
    def prepare_data(self, df, text_column='processed_text', target_column='sentiment',
                    test_size=0.2, max_length=512):
        """
        Pregătește datele pentru fine-tuning BERT.
        
        Args:
            df (pd.DataFrame): DataFrame cu datele
            text_column (str): Coloana cu textele
            target_column (str): Coloana cu etichetele
            test_size (float): Proporția pentru setul de test
            max_length (int): Lungimea maximă a secvențelor
            
        Returns:
            tuple: (train_dataset, test_dataset)
        """
        print("Pregătesc datele pentru BERT...")
        
        # Extragerea datelor
        texts = df[text_column].tolist()
        labels = df[target_column].tolist()
        
        # Encodarea etichetelor
        unique_labels = sorted(list(set(labels)))
        self.label_encoder = {label: idx for idx, label in enumerate(unique_labels)}
        self.label_decoder = {idx: label for label, idx in self.label_encoder.items()}
        
        encoded_labels = [self.label_encoder[label] for label in labels]
        
        print(f"Etichete: {unique_labels}")
        
        # Împărțirea în train/test
        X_train, X_test, y_train, y_test = train_test_split(
            texts, encoded_labels, test_size=test_size, random_state=42, stratify=encoded_labels
        )
        
        # Crearea dataset-urilor
        train_dataset = SentimentDataset(X_train, y_train, self.tokenizer, max_length)
        test_dataset = SentimentDataset(X_test, y_test, self.tokenizer, max_length)
        
        print(f"Dataset antrenare: {len(train_dataset)} exemple")
        print(f"Dataset test: {len(test_dataset)} exemple")
        
        return train_dataset, test_dataset
    
    def train(self, train_dataset, eval_dataset, output_dir='./bert_model',
              num_epochs=3, batch_size=16, learning_rate=2e-5):
        """
        Fine-tune modelul BERT.
        
        Args:
            train_dataset: Dataset de antrenare
            eval_dataset: Dataset de evaluare
            output_dir (str): Directorul pentru salvarea modelului
            num_epochs (int): Numărul de epoci
            batch_size (int): Dimensiunea batch-ului
            learning_rate (float): Rata de învățare
        """
        print("Încep fine-tuning BERT...")
        
        # Configurarea argumentelor de antrenare
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir=f'{output_dir}/logs',
            logging_steps=100,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            learning_rate=learning_rate
        )
        
        # Inițializarea trainer-ului
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer
        )
        
        # Antrenarea
        self.trainer.train()
        
        # Salvarea modelului final
        self.trainer.save_model()
        print(f"Model BERT salvat în {output_dir}")


def train_model(df, model_type='logistic_regression', feature_method='tfidf', 
               text_column='processed_text', target_column='sentiment',
               output_dir='../models', use_grid_search=False):
    """
    Funcție utilitate pentru antrenarea rapidă a unui model.
    
    Args:
        df (pd.DataFrame): DataFrame cu datele
        model_type (str): Tipul modelului
        feature_method (str): Metoda de extragere caracteristici
        text_column (str): Coloana cu textele
        target_column (str): Coloana cu etichetele
        output_dir (str): Directorul pentru salvare
        use_grid_search (bool): Utilizează grid search
        
    Returns:
        dict: Rezultatele evaluării
    """
    print(f"=== Antrenare Model: {model_type} cu {feature_method} ===")
    
    if model_type in ['logistic_regression', 'svm', 'random_forest']:
        # Model clasic
        trainer = ClassicalMLTrainer(model_type)
        
        # Pregătirea datelor
        X_train, X_test, y_train, y_test = trainer.prepare_data(
            df, text_column, target_column, feature_method
        )
        
        # Antrenarea
        trainer.train(X_train, y_train, use_grid_search)
        
        # Evaluarea
        results = trainer.evaluate(X_test, y_test)
        
        # Salvarea
        model_dir = os.path.join(output_dir, f"{model_type}_{feature_method}")
        trainer.save_model(model_dir)
        
        return results
    
    elif model_type == 'bert':
        # Model BERT
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers este necesar pentru BERT")
        
        # Numărul de clase unice
        num_labels = df[target_column].nunique()
        
        trainer = BERTTrainer(num_labels=num_labels)
        
        # Pregătirea datelor
        train_dataset, test_dataset = trainer.prepare_data(df, text_column, target_column)
        
        # Antrenarea
        bert_output_dir = os.path.join(output_dir, 'bert_model')
        trainer.train(train_dataset, test_dataset, bert_output_dir)
        
        print("Antrenarea BERT completă!")
        return {"message": "BERT antrenat cu succes"}
    
    else:
        raise ValueError(f"Model type '{model_type}' nu este suportat")


# Funcție simplificată pentru compatibilitate cu main.py
def train_model_simple(df, model_type='logistic_regression', feature_method='tfidf', output_dir="models", use_grid_search=False):
    """
    Funcție simplificată pentru antrenarea modelelor - compatibilă cu main.py.
    
    Args:
        df (pd.DataFrame): DataFrame cu coloanele 'text' și 'sentiment'
        model_type (str): Tipul de model ('logistic_regression', 'svm', 'random_forest')
        feature_method (str): Metoda de extragere features ('tfidf')
        output_dir (str): Directorul pentru salvarea modelului
        use_grid_search (bool): Dacă să folosească grid search pentru optimizare
        
    Returns:
        dict: Rezultatele antrenării
    """
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    import re
    
    # Preprocesare simplă
    def simple_preprocess(text):
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    # Aplicare preprocesare
    if 'processed_text' not in df.columns:
        df['processed_text'] = df['text'].apply(simple_preprocess)
    
    # Elimină textele goale
    df = df[df['processed_text'].str.len() > 0]
    
    # Encodare labels
    label_encoder = {'negative': 0, 'neutral': 1, 'positive': 2}
    df['encoded_sentiment'] = df['sentiment'].map(label_encoder)
    
    # Split data
    min_class_count = df['encoded_sentiment'].value_counts().min()
    if len(df) < 10 or min_class_count < 2:
        X_train, X_test, y_train, y_test = train_test_split(
            df['processed_text'], df['encoded_sentiment'], 
            test_size=0.3, random_state=42
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            df['processed_text'], df['encoded_sentiment'], 
            test_size=0.2, random_state=42, stratify=df['encoded_sentiment']
        )
    
    # Feature extraction
    extractor = FeatureExtractor()
    X_train_vec = extractor.fit_transform(X_train)
    X_test_vec = extractor.transform(X_test)
    
    # Model selection
    if model_type == 'logistic_regression':
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(random_state=42, max_iter=1000)
    elif model_type == 'svm':
        from sklearn.svm import SVC
        model = SVC(random_state=42, probability=True)
    elif model_type == 'random_forest':
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(random_state=42, n_estimators=100)
    else:
        raise ValueError(f"Model type '{model_type}' nu este suportat")
    
    # Training
    model.fit(X_train_vec, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Save model
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, f"{model_type}_model.pkl")
    
    # Salvare model cu verificare pentru vectorizer
    model_data = {
        'model': model,
        'label_encoder': label_encoder
    }
    
    # Adăugă vectorizer dacă este disponibil
    if hasattr(extractor, 'vectorizer'):
        model_data['vectorizer'] = extractor.vectorizer
    elif hasattr(extractor, 'tfidf_vectorizer'):
        model_data['vectorizer'] = extractor.tfidf_vectorizer
    else:
        # Creăm un vectorizer minimal pentru compatibilitate
        from sklearn.feature_extraction.text import TfidfVectorizer
        backup_vectorizer = TfidfVectorizer()
        backup_vectorizer.fit(X_train)
        model_data['vectorizer'] = backup_vectorizer
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    results = {
        'accuracy': accuracy,
        'f1_score': f1,
        'model_path': model_path,
        'model_type': model_type,
        'predictions': y_pred
    }
    
    return results


if __name__ == "__main__":
    # Exemplu de utilizare
    print("Test antrenare modele - necesită date reale pentru funcționare completă")
    
    # Simulare date pentru testare
    sample_data = {
        'processed_text': [
            'love product amazing great',
            'terrible worst experience ever',
            'okay nothing special average',
            'excellent service recommend',
            'poor quality waste money'
        ],
        'sentiment': ['positive', 'negative', 'neutral', 'positive', 'negative']
    }
    
    df = pd.DataFrame(sample_data)
    print("Date de test create.")
    print(f"Shape: {df.shape}")
    print(f"Distribuția claselor: {df['sentiment'].value_counts()}")