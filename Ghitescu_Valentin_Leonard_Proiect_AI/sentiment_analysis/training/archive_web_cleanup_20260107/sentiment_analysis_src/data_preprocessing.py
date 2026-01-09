"""
Modul pentru preprocesarea datelor textuale pentru analiza sentimentelor.
Această clasă se ocupă de curățarea și standardizarea textelor din social media.
"""

import re
import pandas as pd
import numpy as np
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Import-uri opționale
try:
    import contractions
    CONTRACTIONS_AVAILABLE = True
except ImportError:
    CONTRACTIONS_AVAILABLE = False
    print("Contractions nu este disponibil. Expansiunea contracțiilor va fi omisă.")

try:
    import emoji
    EMOJI_AVAILABLE = True
except ImportError:
    EMOJI_AVAILABLE = False
    print("Emoji nu este disponibil. Procesarea emoji-urilor va fi omisă.")

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class TextPreprocessor:
    """
    Clasă pentru preprocesarea textelor din social media.
    
    Funcționalități:
    - Eliminarea menționărilor (@user)
    - Eliminarea URL-urilor și link-urilor
    - Curățarea simbolurilor și caracterelor speciale
    - Expandarea contracțiilor (don't -> do not)
    - Tokenizare și lematizare
    - Eliminarea stop words
    """
    
    def __init__(self, remove_stopwords=True, lemmatize=True):
        """
        Inițializează preprocessorul cu opțiuni configurabile.
        
        Args:
            remove_stopwords (bool): Elimină stop words dacă True
            lemmatize (bool): Aplică lematizarea dacă True
        """
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        
        # Inițializare componente NLTK
        if self.remove_stopwords:
            self.stop_words = set(stopwords.words('english'))
        
        if self.lemmatize:
            self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """
        Curăță și standardizează un text individual.
        
        Args:
            text (str): Textul de curățat
            
        Returns:
            str: Textul curățat și standardizat
        """
        if pd.isna(text) or text == '':
            return ''
        
        # Conversie la string și lowercase
        text = str(text).lower()
        
        # Eliminarea emoji-urilor (le convertim în text apoi le eliminăm)
        if EMOJI_AVAILABLE:
            text = emoji.demojize(text, delimiters=("", ""))
            text = re.sub(r':[a-z_&+-]+:', '', text)
        else:
            # Eliminarea simplă a emoji-urilor fără librăria emoji
            text = re.sub(r'[^\w\s#@]', ' ', text)
        
        # Eliminarea menționărilor (@username)
        text = re.sub(r'@[A-Za-z0-9_]+', '', text)
        
        # Eliminarea hashtag-urilor (păstrăm doar textul)
        text = re.sub(r'#([A-Za-z0-9_]+)', r'\1', text)
        
        # Eliminarea URL-urilor
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        text = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Expandarea contracțiilor (don't -> do not)
        if CONTRACTIONS_AVAILABLE:
            text = contractions.fix(text)
        else:
            # Expandarea manuală a unor contracții comune
            contractions_dict = {
                "don't": "do not", "won't": "will not", "can't": "cannot",
                "n't": " not", "'re": " are", "'ve": " have", "'ll": " will",
                "'d": " would", "'m": " am"
            }
            for contraction, expansion in contractions_dict.items():
                text = text.replace(contraction, expansion)
        
        # Eliminarea punctuației și caracterelor speciale
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Eliminarea numerelor
        text = re.sub(r'\d+', '', text)
        
        # Eliminarea spațiilor multiple
        text = re.sub(r'\s+', ' ', text)
        
        # Eliminarea spațiilor de la început și sfârșit
        text = text.strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """
        Tokenizează și lematizează textul.
        
        Args:
            text (str): Textul de procesat
            
        Returns:
            list: Lista de tokens procesați
        """
        if not text:
            return []
        
        # Tokenizare
        tokens = word_tokenize(text)
        
        # Eliminarea stop words
        if self.remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        # Lematizare
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Eliminarea tokens foarte scurți (< 2 caractere)
        tokens = [token for token in tokens if len(token) > 1]
        
        return tokens
    
    def preprocess_text(self, text):
        """
        Aplică întregul proces de preprocesare pe un text.
        
        Args:
            text (str): Textul brut
            
        Returns:
            str: Textul procesat final
        """
        # Curățarea textului
        cleaned_text = self.clean_text(text)
        
        # Tokenizare și lematizare
        tokens = self.tokenize_and_lemmatize(cleaned_text)
        
        # Reconstitutirea textului
        processed_text = ' '.join(tokens)
        
        return processed_text
    
    def preprocess_dataframe(self, df, text_column='text', target_column='sentiment'):
        """
        Preprocesează un DataFrame întreg cu texte și etichete.
        
        Args:
            df (pd.DataFrame): DataFrame cu datele
            text_column (str): Numele coloanei cu textele
            target_column (str): Numele coloanei cu etichetele
            
        Returns:
            pd.DataFrame: DataFrame cu textele procesate
        """
        print("Încep preprocesarea datelor...")
        
        # Copie a DataFrame-ului
        processed_df = df.copy()
        
        # Eliminarea rândurilor cu valori lipsă
        processed_df = processed_df.dropna(subset=[text_column, target_column])
        
        # Aplicarea preprocesării pe coloana text
        processed_df['processed_text'] = processed_df[text_column].apply(
            lambda x: self.preprocess_text(x)
        )
        
        # Eliminarea textelor goale după preprocesare
        processed_df = processed_df[processed_df['processed_text'].str.len() > 0]
        
        print(f"Preprocesare completă. {len(processed_df)} texte procesate cu succes.")
        
        return processed_df
    
    def get_text_statistics(self, df, text_column='processed_text'):
        """
        Calculează statistici despre textele procesate.
        
        Args:
            df (pd.DataFrame): DataFrame cu textele procesate
            text_column (str): Numele coloanei cu textele
            
        Returns:
            dict: Dicționar cu statisticile
        """
        lengths = df[text_column].str.len()
        word_counts = df[text_column].str.split().str.len()
        
        stats = {
            'total_texts': len(df),
            'avg_char_length': lengths.mean(),
            'avg_word_count': word_counts.mean(),
            'min_char_length': lengths.min(),
            'max_char_length': lengths.max(),
            'min_word_count': word_counts.min(),
            'max_word_count': word_counts.max()
        }
        
        return stats


def load_and_preprocess_data(file_path, text_column='text', target_column='sentiment'):
    """
    Funcție utilitate pentru încărcarea și preprocesarea rapidă a datelor.
    
    Args:
        file_path (str): Calea către fișierul cu date
        text_column (str): Numele coloanei cu textele
        target_column (str): Numele coloanei cu etichetele
        
    Returns:
        pd.DataFrame: DataFrame cu datele preprocesate
    """
    # Încărcarea datelor
    print(f"Încărcare date din {file_path}...")
    df = pd.read_csv(file_path)
    
    # Inițializarea preprocessorului
    preprocessor = TextPreprocessor()
    
    # Preprocesarea datelor
    processed_df = preprocessor.preprocess_dataframe(df, text_column, target_column)
    
    # Afișarea statisticilor
    stats = preprocessor.get_text_statistics(processed_df)
    print("\nStatistici text procesat:")
    for key, value in stats.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
    
    return processed_df


if __name__ == "__main__":
    # Exemplu de utilizare
    sample_texts = [
        "I love this product! It's amazing @user #happy 😊",
        "This is terrible... worst experience ever http://example.com",
        "It's okay, nothing special. Could be better.",
        "Don't think it's worth the money, but it's not bad either."
    ]
    
    preprocessor = TextPreprocessor()
    
    print("Teste de preprocesare:")
    for i, text in enumerate(sample_texts):
        processed = preprocessor.preprocess_text(text)
        print(f"\nOriginal {i+1}: {text}")
        print(f"Procesat {i+1}: {processed}")