"""
Modul cu funcții utilitare pentru proiectul de analiză a sentimentelor.
Include funcții pentru încărcarea datelor, vizualizări și alte utilități.
"""

import pandas as pd
import numpy as np
import os
import json
import pickle
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import-uri opționale pentru vizualizări
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
    # Configurarea stilului pentru grafice
    plt.style.use('default')
    sns.set_palette("husl")
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None
    sns = None
    print("Matplotlib/seaborn nu sunt disponibile pentru vizualizări.")


def load_data(file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
    """
    Încarcă date din diferite formate de fișiere.
    
    Args:
        file_path (str): Calea către fișier
        encoding (str): Encodingul fișierului
        
    Returns:
        pd.DataFrame: DataFrame cu datele încărcate
    """
    print(f"Încărcare date din {file_path}...")
    
    _, ext = os.path.splitext(file_path.lower())
    
    try:
        if ext == '.csv':
            df = pd.read_csv(file_path, encoding=encoding)
        elif ext == '.json':
            df = pd.read_json(file_path, encoding=encoding)
        elif ext in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        elif ext == '.tsv':
            df = pd.read_csv(file_path, delimiter='\t', encoding=encoding)
        else:
            # Încearcă să detecteze formatul automat
            try:
                df = pd.read_csv(file_path, encoding=encoding)
            except:
                df = pd.read_json(file_path, encoding=encoding)
        
        print(f"Date încărcate cu succes: {df.shape[0]} rânduri, {df.shape[1]} coloane")
        return df
        
    except Exception as e:
        print(f"Eroare la încărcarea datelor: {str(e)}")
        raise


def explore_data(df: pd.DataFrame, text_column: str = 'text', 
                target_column: str = 'sentiment') -> Dict[str, Any]:
    """
    Explorează și analizează un dataset de sentimente.
    
    Args:
        df (pd.DataFrame): Dataset-ul de analizat
        text_column (str): Numele coloanei cu textele
        target_column (str): Numele coloanei cu etichetele
        
    Returns:
        Dict[str, Any]: Dicționar cu statisticile explorative
    """
    print("=== EXPLORAREA DATELOR ===")
    
    exploration_stats = {}
    
    # Informații generale
    exploration_stats['shape'] = df.shape
    exploration_stats['columns'] = df.columns.tolist()
    exploration_stats['missing_values'] = df.isnull().sum().to_dict()
    
    print(f"Dimensiuni dataset: {df.shape}")
    print(f"Coloane: {df.columns.tolist()}")
    
    # Verificarea coloanelor necesare
    if text_column not in df.columns:
        print(f"ATENȚIE: Coloana '{text_column}' nu există în dataset!")
        return exploration_stats
    
    if target_column not in df.columns:
        print(f"ATENȚIE: Coloana '{target_column}' nu există în dataset!")
        return exploration_stats
    
    # Analiza etichetelor
    label_counts = df[target_column].value_counts()
    exploration_stats['label_distribution'] = label_counts.to_dict()
    exploration_stats['unique_labels'] = df[target_column].unique().tolist()
    
    print(f"\nDistribuția etichetelor:")
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {label}: {count} ({percentage:.1f}%)")
    
    # Analiza textelor
    text_lengths = df[text_column].astype(str).str.len()
    word_counts = df[text_column].astype(str).str.split().str.len()
    
    exploration_stats['text_stats'] = {
        'avg_char_length': text_lengths.mean(),
        'median_char_length': text_lengths.median(),
        'min_char_length': text_lengths.min(),
        'max_char_length': text_lengths.max(),
        'avg_word_count': word_counts.mean(),
        'median_word_count': word_counts.median(),
        'min_word_count': word_counts.min(),
        'max_word_count': word_counts.max()
    }
    
    print(f"\nStatistici texte:")
    print(f"  Lungime medie (caractere): {text_lengths.mean():.1f}")
    print(f"  Lungime mediană (caractere): {text_lengths.median():.1f}")
    print(f"  Număr mediu de cuvinte: {word_counts.mean():.1f}")
    print(f"  Număr median de cuvinte: {word_counts.median():.1f}")
    
    # Identificarea valorilor lipsă sau problematice
    empty_texts = df[text_column].isna().sum() + (df[text_column].astype(str).str.strip() == '').sum()
    exploration_stats['empty_texts'] = empty_texts
    
    if empty_texts > 0:
        print(f"\nATENȚIE: {empty_texts} texte goale detectate!")
    
    # Verificarea duplicatelor
    duplicates = df.duplicated(subset=[text_column]).sum()
    exploration_stats['duplicate_texts'] = duplicates
    
    if duplicates > 0:
        print(f"ATENȚIE: {duplicates} texte duplicate detectate!")
    
    return exploration_stats


def plot_data_exploration(df: pd.DataFrame, text_column: str = 'text', 
                         target_column: str = 'sentiment', save_dir: str = None) -> None:
    """
    Creează vizualizări pentru explorarea datelor.
    
    Args:
        df (pd.DataFrame): Dataset-ul de vizualizat
        text_column (str): Numele coloanei cu textele
        target_column (str): Numele coloanei cu etichetele
        save_dir (str): Directorul pentru salvarea graficelor
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib nu este disponibil pentru vizualizări. Funcția va fi omisă.")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Explorarea Dataset-ului de Sentimente', fontsize=16)
    
    # 1. Distribuția etichetelor
    ax1 = axes[0, 0]
    label_counts = df[target_column].value_counts()
    colors = sns.color_palette("husl", len(label_counts))
    ax1.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%', colors=colors)
    ax1.set_title('Distribuția Etichetelor')
    
    # 2. Histogram lungimi texte (caractere)
    ax2 = axes[0, 1]
    text_lengths = df[text_column].astype(str).str.len()
    ax2.hist(text_lengths, bins=50, alpha=0.7, edgecolor='black')
    ax2.set_title('Distribuția Lungimilor Textelor (Caractere)')
    ax2.set_xlabel('Numărul de Caractere')
    ax2.set_ylabel('Frecvența')
    
    # 3. Histogram numărul de cuvinte
    ax3 = axes[0, 2]
    word_counts = df[text_column].astype(str).str.split().str.len()
    ax3.hist(word_counts, bins=50, alpha=0.7, edgecolor='black')
    ax3.set_title('Distribuția Numărul de Cuvinte')
    ax3.set_xlabel('Numărul de Cuvinte')
    ax3.set_ylabel('Frecvența')
    
    # 4. Boxplot lungimi pe etichete
    ax4 = axes[1, 0]
    df_plot = df.copy()
    df_plot['text_length'] = text_lengths
    sns.boxplot(data=df_plot, x=target_column, y='text_length', ax=ax4)
    ax4.set_title('Lungimea Textelor pe Etichete')
    ax4.tick_params(axis='x', rotation=45)
    
    # 5. Boxplot numărul de cuvinte pe etichete
    ax5 = axes[1, 1]
    df_plot['word_count'] = word_counts
    sns.boxplot(data=df_plot, x=target_column, y='word_count', ax=ax5)
    ax5.set_title('Numărul de Cuvinte pe Etichete')
    ax5.tick_params(axis='x', rotation=45)
    
    # 6. Heatmap statistici pe etichete
    ax6 = axes[1, 2]
    stats_by_label = df_plot.groupby(target_column)[['text_length', 'word_count']].agg(['mean', 'median'])
    stats_by_label.columns = ['_'.join(col).strip() for col in stats_by_label.columns]
    sns.heatmap(stats_by_label.T, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax6)
    ax6.set_title('Statistici pe Etichete')
    
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'data_exploration.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Graficul explorator salvat în {save_path}")
    
    plt.show()


def create_word_cloud(texts: List[str], sentiment: str = None, max_words: int = 100, 
                     save_path: str = None) -> None:
    """
    Creează un word cloud din texte.
    
    Args:
        texts (List[str]): Lista de texte
        sentiment (str): Eticheta sentimentului (pentru titlu)
        max_words (int): Numărul maxim de cuvinte în cloud
        save_path (str): Calea pentru salvarea imaginii
    """
    try:
        from wordcloud import WordCloud
        
        # Combinarea textelor
        combined_text = ' '.join(texts)
        
        # Crearea word cloud-ului
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=max_words,
            colormap='viridis'
        ).generate(combined_text)
        
        # Plotarea
        if MATPLOTLIB_AVAILABLE:
            plt.figure(figsize=(12, 6))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            
            title = f'Word Cloud - {sentiment.title()}' if sentiment else 'Word Cloud'
            plt.title(title, fontsize=16, pad=20)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Word cloud salvat în {save_path}")
            
            plt.show()
        else:
            print("Matplotlib nu este disponibil pentru afișarea word cloud-ului.")
        
    except ImportError:
        print("WordCloud nu este instalat. Instalează cu: pip install wordcloud")


def save_model_metadata(model_info: Dict[str, Any], save_path: str) -> None:
    """
    Salvează metadatele unui model.
    
    Args:
        model_info (Dict[str, Any]): Informațiile despre model
        save_path (str): Calea pentru salvare
    """
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'model_info': model_info
    }
    
    with open(save_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadatele modelului salvate în {save_path}")


def load_model_metadata(load_path: str) -> Dict[str, Any]:
    """
    Încarcă metadatele unui model.
    
    Args:
        load_path (str): Calea către fișierul cu metadate
        
    Returns:
        Dict[str, Any]: Metadatele încărcate
    """
    with open(load_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"Metadatele modelului încărcate din {load_path}")
    return metadata


def calculate_text_complexity(texts: List[str]) -> pd.DataFrame:
    """
    Calculează metrici de complexitate pentru texte.
    
    Args:
        texts (List[str]): Lista de texte de analizat
        
    Returns:
        pd.DataFrame: DataFrame cu metricile de complexitate
    """
    complexity_data = []
    
    for i, text in enumerate(texts):
        if pd.isna(text) or text == '':
            complexity_data.append({
                'text_index': i,
                'char_count': 0,
                'word_count': 0,
                'sentence_count': 0,
                'avg_word_length': 0,
                'unique_words': 0,
                'lexical_diversity': 0
            })
            continue
        
        text = str(text)
        words = text.split()
        sentences = text.split('.')
        
        # Calcularea metricilor
        char_count = len(text)
        word_count = len(words)
        sentence_count = len([s for s in sentences if s.strip()])
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        unique_words = len(set(words))
        lexical_diversity = unique_words / word_count if word_count > 0 else 0
        
        complexity_data.append({
            'text_index': i,
            'char_count': char_count,
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_word_length': avg_word_length,
            'unique_words': unique_words,
            'lexical_diversity': lexical_diversity
        })
    
    return pd.DataFrame(complexity_data)


def split_data_stratified(df: pd.DataFrame, target_column: str = 'sentiment',
                         train_size: float = 0.7, val_size: float = 0.15,
                         test_size: float = 0.15, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Împarte datele în seturi de antrenare, validare și test cu stratificare.
    
    Args:
        df (pd.DataFrame): Dataset-ul de împărțit
        target_column (str): Coloana cu etichetele
        train_size (float): Proporția pentru antrenare
        val_size (float): Proporția pentru validare
        test_size (float): Proporția pentru test
        random_state (int): Seed pentru reproducibilitate
        
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Train, validation, test DataFrames
    """
    from sklearn.model_selection import train_test_split
    
    # Verificarea proporțiilor
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 0.001:
        raise ValueError(f"Suma proporțiilor trebuie să fie 1.0, primită: {total}")
    
    # Prima împărțire: train + (val + test)
    temp_size = val_size + test_size
    train_df, temp_df = train_test_split(
        df, 
        test_size=temp_size,
        random_state=random_state,
        stratify=df[target_column]
    )
    
    # A doua împărțire: val și test
    test_ratio = test_size / temp_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio,
        random_state=random_state,
        stratify=temp_df[target_column]
    )
    
    print(f"Împărțirea datelor:")
    print(f"  Antrenare: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Validare: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  Test: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    # Verificarea distribuției claselor
    print(f"\nDistribuția claselor:")
    for split_name, split_df in [("Antrenare", train_df), ("Validare", val_df), ("Test", test_df)]:
        dist = split_df[target_column].value_counts(normalize=True)
        print(f"  {split_name}: {dist.to_dict()}")
    
    return train_df, val_df, test_df


def create_sample_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Creează un dataset sample pentru testare.
    
    Args:
        n_samples (int): Numărul de exemple de generat
        random_state (int): Seed pentru reproducibilitate
        
    Returns:
        pd.DataFrame: Dataset sample generat
    """
    np.random.seed(random_state)
    
    # Template-uri pentru fiecare sentiment
    positive_templates = [
        "I love this {product}! It's {adj}!",
        "Great {product}, highly recommend! {adj} quality.",
        "Amazing {adj} {product}. Worth every penny!",
        "Excellent {product}! Very {adj} and reliable.",
        "Perfect {product}! Exactly what I needed. {adj}!"
    ]
    
    negative_templates = [
        "This {product} is {adj}. Waste of money!",
        "Terrible {product}! Very {adj} quality.",
        "Awful {adj} {product}. Do not recommend!",
        "Poor {product}. {adj} and unreliable.",
        "Horrible {adj} {product}! Completely useless."
    ]
    
    neutral_templates = [
        "The {product} is {adj}. Nothing special.",
        "Average {product}. {adj} but acceptable.",
        "Okay {product}. {adj} for the price.",
        "Standard {product}. {adj} quality.",
        "Regular {adj} {product}. Works fine."
    ]
    
    products = ["phone", "laptop", "camera", "headphones", "tablet", "watch", "speaker"]
    positive_adjectives = ["amazing", "excellent", "fantastic", "wonderful", "outstanding", "brilliant"]
    negative_adjectives = ["terrible", "awful", "horrible", "disappointing", "useless", "frustrating"]
    neutral_adjectives = ["average", "standard", "regular", "typical", "normal", "basic"]
    
    data = []
    
    # Generarea textelor
    for i in range(n_samples):
        sentiment = np.random.choice(['positive', 'negative', 'neutral'])
        
        if sentiment == 'positive':
            template = np.random.choice(positive_templates)
            adj = np.random.choice(positive_adjectives)
        elif sentiment == 'negative':
            template = np.random.choice(negative_templates)
            adj = np.random.choice(negative_adjectives)
        else:
            template = np.random.choice(neutral_templates)
            adj = np.random.choice(neutral_adjectives)
        
        product = np.random.choice(products)
        text = template.format(product=product, adj=adj)
        
        data.append({
            'text': text,
            'sentiment': sentiment,
            'product': product
        })
    
    df = pd.DataFrame(data)
    print(f"Sample dataset created: {len(df)} examples")
    print(f"Distribuție: {df['sentiment'].value_counts().to_dict()}")
    
    return df


if __name__ == "__main__":
    # Exemplu de utilizare
    print("=== TEST FUNCȚII UTILITARE ===")
    
    # Crearea unui dataset sample pentru testare
    sample_df = create_sample_data(100)
    
    # Explorarea datelor
    stats = explore_data(sample_df)
    
    # Vizualizarea datelor
    plot_data_exploration(sample_df)
    
    # Împărțirea datelor
    train_df, val_df, test_df = split_data_stratified(sample_df)
    
    print("Test funcții utilitare completat!")