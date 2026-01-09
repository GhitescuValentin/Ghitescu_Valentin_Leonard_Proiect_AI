"""
Utility helpers extracted from app.py for cleaner web_app structure.
Contains:
- SimpleTextPreprocessor
- SimpleModelLoader
- helper functions: load_model_default, predict_sentiment, create_confidence_chart, analyze_batch_text

Designed to be small and easy to read for students.
"""

import os
import json
import re
import pickle
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go


class SimpleTextPreprocessor:
    """Simplified text preprocessor for demonstration purposes."""
    def preprocess_text(self, text):
        if pd.isna(text) or not text:
            return ""
        text = str(text).lower()
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        # remove non-word characters but keep Romanian diacritics
        text = re.sub(r'[^\w\s\u0103\u00e2\u00ee\u0219\u021b\u0102\u00c2\u00ce\u0218\u021a]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()


class SimpleModelLoader:
    """Loads model, vectorizer and label encoder from a folder (model.pkl, feature_extractor.pkl, label_encoder.json)."""
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.label_decoder = {0: 'negative', 1: 'neutral', 2: 'positive'}
        self.model_type = "Scikit-learn Classifier"
        self.feature_extractor = type('SimpleFeatureExtractor', (), {'method': 'TF-IDF'})()

    def load_model(self, model_path):
        model_file = os.path.join(model_path, 'model.pkl')
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Modelul nu a fost găsit la: {model_file}")
        with open(model_file, 'rb') as f:
            self.model = pickle.load(f)

        vectorizer_file = os.path.join(model_path, 'feature_extractor.pkl')
        if not os.path.exists(vectorizer_file):
            raise FileNotFoundError(f"Feature extractor nu a fost găsit la: {vectorizer_file}")
        with open(vectorizer_file, 'rb') as f:
            self.vectorizer = pickle.load(f)

        label_file = os.path.join(model_path, 'label_encoder.json')
        if os.path.exists(label_file):
            with open(label_file, 'r', encoding='utf-8') as f:
                label_data = json.load(f)
            self.label_encoder = label_data.get('label_encoder', {})
            raw_decoder = label_data.get('label_decoder', {})
            # convert keys to ints when possible
            self.label_decoder = {}
            for key, value in raw_decoder.items():
                try:
                    self.label_decoder[int(key)] = value
                except Exception:
                    self.label_decoder[key] = value
        else:
            self.label_encoder = {'negative': 0, 'neutral': 1, 'positive': 2}
            self.label_decoder = {0: 'negative', 1: 'neutral', 2: 'positive'}

    def predict(self, texts):
        if not self.model or not self.vectorizer:
            raise ValueError("Modelul nu este încărcat. Rulează load_model() mai întâi.")
        if isinstance(texts, str):
            texts = [texts]
        preprocessor = SimpleTextPreprocessor()
        processed_texts = [preprocessor.preprocess_text(t) for t in texts]
        if not any(processed_texts):
            return {
                'predictions': ['neutral'] * len(texts),
                'confidence': [0.33] * len(texts),
                'probabilities': [[0.33, 0.33, 0.33]] * len(texts)
            }
        features = self.vectorizer.transform(processed_texts)
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        prediction_labels = []
        for pred in predictions:
            label = self.label_decoder.get(pred) or self.label_decoder.get(str(pred), 'neutral')
            prediction_labels.append(label)
        confidences = [max(prob) for prob in probabilities]
        return {
            'predictions': prediction_labels,
            'confidence': confidences,
            'probabilities': probabilities.tolist()
        }


# Aliases for backward compatibility
TextPreprocessor = SimpleTextPreprocessor
ClassicalMLTrainer = SimpleModelLoader


# Helper functions used by the app

def load_model_default():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model')
    if not os.path.exists(model_path):
        return None, "Modelul nu a fost găsit. Antrenează mai întâi un model."
    loader = SimpleModelLoader()
    loader.load_model(model_path)
    return loader, "Model încărcat cu succes!"


def predict_sentiment(text, model):
    if not text.strip():
        return None, None, "Te rog să introduci un text pentru analiză."
    try:
        result = model.predict([text])
        prediction = result['predictions'][0]
        confidence = result['confidence'][0]
        probabilities = result['probabilities'][0]
        return prediction, confidence, probabilities, None
    except Exception as e:
        return None, None, None, f"Eroare la predicție: {str(e)}"


def create_confidence_chart(probabilities, labels):
    fig = go.Figure()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    fig.add_trace(go.Bar(
        x=labels,
        y=probabilities,
        marker_color=colors[:len(labels)],
        text=[f'{p:.1%}' for p in probabilities],
        textposition='auto',
    ))
    fig.update_layout(
        title="Probabilități pentru fiecare Sentiment",
        xaxis_title="Sentiment",
        yaxis_title="Probabilitate",
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
        height=400
    )
    return fig


def analyze_batch_text(texts_input, model):
    texts = [text.strip() for text in texts_input.split('\n') if text.strip()]
    if not texts:
        return None, "Nu au fost introduse texte valide."
    try:
        results = model.predict(texts)
        preprocessor = TextPreprocessor()
        processed_texts = [preprocessor.preprocess_text(text) for text in texts]
        df_results = pd.DataFrame({
            'Text Original': texts,
            'Text Procesat': processed_texts,
            'Sentiment Prezis': results['predictions'],
            'Încredere': [f"{conf:.2%}" for conf in results['confidence']],
            'Probabilitate Positive': [prob[2] if len(prob) > 2 else 0 for prob in results['probabilities']],
            'Probabilitate Negative': [prob[0] if len(prob) > 0 else 0 for prob in results['probabilities']],
            'Probabilitate Neutral': [prob[1] if len(prob) > 1 else 0 for prob in results['probabilities']]
        })
        return df_results, None
    except Exception as e:
        return None, f"Eroare la analiza batch: {str(e)}"
