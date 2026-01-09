"""
Aplicație web Streamlit pentru analiza sentimentelor în timp real.
Oferă o interfață prietenoasă pentru testarea modelului antrenat.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime
import json

# Utilities (externalized to `web_app/utils.py`) to make the UI code compact and student-friendly.
# Try importing from package path when run as module; fallback to local import when run directly.
try:
    from web_app.utils import (
        SimpleTextPreprocessor, SimpleModelLoader, TextPreprocessor,
        load_model_default as load_model, predict_sentiment,
        create_confidence_chart, analyze_batch_text
    )
except Exception:
    # Local fallback
    from utils import (
        SimpleTextPreprocessor, SimpleModelLoader, TextPreprocessor,
        load_model_default as load_model, predict_sentiment,
        create_confidence_chart, analyze_batch_text
    )

# Module flag (kept for compatibility)
MODULES_AVAILABLE = True

# Project root path (used for local README links and relative paths)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Configurarea paginii
st.set_page_config(
    page_title="Sentiment Analysis Tool",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizat
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sentiment-positive {
        background-color: #E8F5E8;
        border-left: 5px solid #4CAF50;
        padding: 10px;
        margin: 10px 0;
    }
    .sentiment-negative {
        background-color: #FFF3E0;
        border-left: 5px solid #FF9800;
        padding: 10px;
        margin: 10px 0;
    }
    .sentiment-neutral {
        background-color: #F3F4F6;
        border-left: 5px solid #9E9E9E;
        padding: 10px;
        margin: 10px 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)


def load_model():
    """Încarcă modelul antrenat."""
    try:
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model')
        
        if not os.path.exists(model_path):
            return None, "Modelul nu a fost găsit. Antrenează mai întâi un model."
        
        # Folosim implementarea simplificată
        model_loader = SimpleModelLoader()
        model_loader.load_model(model_path)
        
        return model_loader, "Model încărcat cu succes!"
    except Exception as e:
        return None, f"Eroare la încărcarea modelului: {str(e)}"


def predict_sentiment(text, model):
    """Face predicția sentimentului pentru un text."""
    if not text.strip():
        return None, None, "Te rog să introduci un text pentru analiză."
    
    try:
        # Predicția folosind modelul încărcat
        result = model.predict([text])
        
        prediction = result['predictions'][0]
        confidence = result['confidence'][0]
        probabilities = result['probabilities'][0]
        
        return prediction, confidence, probabilities, None
    except Exception as e:
        return None, None, None, f"Eroare la predicție: {str(e)}"


def create_confidence_chart(probabilities, labels):
    """Creează un grafic cu probabilitățile pentru fiecare clasă."""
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
    """Analizează mai multe texte deodată."""
    texts = [text.strip() for text in texts_input.split('\n') if text.strip()]
    
    if not texts:
        return None, "Nu au fost introduse texte valide."
    
    try:
        # Predicțiile (preprocesarea se face în model.predict)
        results = model.predict(texts)
        
        # Preprocesare pentru afișare
        preprocessor = TextPreprocessor()
        processed_texts = [preprocessor.preprocess_text(text) for text in texts]
        
        # Crearea DataFrame-ului cu rezultatele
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


def main():
    """Funcția principală a aplicației."""
    
    # Header
    st.markdown('<h1 class="main-header">🎭 Analizor de Sentimente AI</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Verificarea disponibilității modulelor
    if not MODULES_AVAILABLE:
        st.error("Modulele proiectului nu sunt disponibile. Verifică instalarea dependințelor.")
        return
    
    # Sidebar pentru configurări
    st.sidebar.header("⚙️ Configurări")
    
    # Încărcarea modelului
    with st.spinner("Încărcare model..."):
        model, message = load_model()
    
    if model is None:
        st.sidebar.error(message)
        st.error("Nu se poate continua fără model antrenat. Te rog să antrenezi mai întâi un model folosind notebook-urile sau scripturile din proiect.")
        return
    else:
        st.sidebar.success(message)

    # Buton pentru reîncărcarea modelului (UX)
    if st.sidebar.button("🔄 Reîncarcă model"):
        with st.spinner("Reîncărcare model..."):
            model, message = load_model()
        if model:
            st.sidebar.success("Model reîncărcat cu succes!")
        else:
            st.sidebar.error(f"Eroare la reîncărcare: {message}")

    # Ajutor rapid
    readme_path = os.path.join(project_root, 'README.md')
    with st.sidebar.expander("❓ Ajutor", expanded=False):
        st.markdown(
            "- Scrie sau lipește texte în limba română.\n"
            "- Apasă **Analizează** pentru predicție individuală.\n"
            "- Folosește tab-ul **Analiză Batch** pentru multiple texte (câte unul pe linie).\n"
            "- Emojii se aleg în funcție de clasă și încredere; încrederea > 75% arată emoții puternice.\n\n"
            f"[Vezi README local](file://{readme_path})"
        )

    # Opțiuni sidebar
    show_preprocessing = st.sidebar.checkbox("Afișează textul procesat", value=False)
    show_probabilities = st.sidebar.checkbox("Afișează probabilitățile", value=True)
    
    # Tabs principale
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Analiză Individuală", "📊 Analiză Batch", "📈 Statistici", "ℹ️ Despre"])
    
    with tab1:
        st.header("Analizează un text individual")
        
        # Input pentru text
        user_text = st.text_area(
            "Introdu textul pentru analiză:",
            placeholder="Exemplu: I love this product! It's amazing and works perfectly.",
            height=100
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            analyze_button = st.button("🔍 Analizează", type="primary")
        
        with col2:
            clear_button = st.button("🗑️ Șterge")
        
        if clear_button:
            st.rerun()
        
        if analyze_button and user_text:
            with st.spinner("Analizez textul..."):
                prediction, confidence, probabilities, error = predict_sentiment(user_text, model)
            
            if error:
                st.error(error)
            else:
                # Afișarea rezultatelor
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    # Rezultatul principal
                    sentiment_class = f"sentiment-{prediction}"
                    def choose_emoji(prediction, confidence):
                        """Returnează un emoji mai expresiv pe baza clasei prezise și a încrederii."""
                        if prediction == 'positive':
                            if confidence >= 0.75:
                                return '😁'
                            if confidence >= 0.5:
                                return '😊'
                            return '🙂'
                        if prediction == 'negative':
                            if confidence >= 0.75:
                                return '😡'
                            if confidence >= 0.5:
                                return '😞'
                            return '🙁'
                        # neutral or fallback
                        if confidence >= 0.75:
                            return '😐'
                        if confidence >= 0.4:
                            return '😶'
                        return '🤔'
                    
                    emoji = choose_emoji(prediction, confidence)
                    
                    st.markdown(f"""
                    <div class="{sentiment_class}">
                        <h3>{emoji} Sentiment: {prediction.title()}</h3>
                        <p><strong>Încredere:</strong> {confidence:.2%}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Textul procesat (opțional)
                    if show_preprocessing:
                        preprocessor = TextPreprocessor()
                        processed = preprocessor.preprocess_text(user_text)
                        st.subheader("Text procesat:")
                        st.code(processed)
                
                with col2:
                    # Graficul cu probabilități
                    if show_probabilities and probabilities is not None:
                        labels = list(model.label_decoder.values())
                        fig = create_confidence_chart(probabilities, labels)
                        st.plotly_chart(fig, width='stretch')
    
    with tab2:
        st.header("Analizează multiple texte")
        st.markdown("Introdu mai multe texte, câte unul pe linie. Folosește butonul *Încarcă Exemple* pentru texte de probă.")

        # Input pentru texte multiple (folosim session state pentru a popula ușor)
        batch_text = st.text_area(
            "Introdu textele pentru analiză (câte unul pe linie):",
            placeholder="Exemplu (RO):\nImi place foarte mult!\nEste groaznic, nu recomand.\nEste OK, nimic special.",
            height=200,
            key="batch_text"
        )

        col1, col2 = st.columns([1, 1])

        with col1:
            analyze_batch_button = st.button("📊 Analizează Batch", type="primary")

        with col2:
            sample_button = st.button("📝 Încarcă Exemple")
            clear_batch = st.button("🗑️ Șterge Batch")

        if sample_button:
            sample_texts = """Imi place foarte mult!
Este groaznic, nu recomand.
Este OK, nimic special.
Excelent, recomand!
Nu imi place deloc."""
            # Populează zona principală de input
            st.session_state['batch_text'] = sample_texts
            st.success("Exemple încărcate în zona de input.")

        if clear_batch:
            st.session_state['batch_text'] = ''
            st.info("Zona de input a fost golită.")
            with st.spinner("Analizez textele..."):
                results_df, error = analyze_batch_text(batch_text, model)
            
            if error:
                st.error(error)
            else:
                # Afișarea rezultatelor
                st.subheader(f"Rezultate pentru {len(results_df)} texte:")
                
                # Statistici sumare
                col1, col2, col3, col4 = st.columns(4)
                
                sentiment_counts = results_df['Sentiment Prezis'].value_counts()
                
                with col1:
                    positive_count = sentiment_counts.get('positive', 0)
                    st.metric("😊 Pozitive", positive_count)
                
                with col2:
                    negative_count = sentiment_counts.get('negative', 0)
                    st.metric("😞 Negative", negative_count)
                
                with col3:
                    neutral_count = sentiment_counts.get('neutral', 0)
                    st.metric("😐 Neutre", neutral_count)
                
                with col4:
                    avg_confidence = results_df['Încredere'].str.rstrip('%').astype(float).mean()
                    st.metric("📊 Încredere Medie", f"{avg_confidence:.1f}%")
                
                # Grafic distribuție
                fig = px.pie(
                    values=sentiment_counts.values,
                    names=sentiment_counts.index,
                    title="Distribuția Sentimentelor",
                    color_discrete_map={
                        'positive': '#4CAF50',
                        'negative': '#FF5722',
                        'neutral': '#9E9E9E'
                    }
                )
                st.plotly_chart(fig, width='stretch')
                
                # Tabelul cu rezultate detaliate
                st.subheader("Rezultate Detaliate:")
                st.dataframe(results_df, width='stretch')
                
                # Opțiune de download
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Descarcă Rezultatele (CSV)",
                    data=csv,
                    file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
    
    with tab3:
        st.header("Statistici și Performanță")
        
        # Informații despre model
        st.subheader("Informații Model")
        
        model_info = {
            "Tip Model": model.model_type,
            "Metoda Caracteristici": model.feature_extractor.method if hasattr(model.feature_extractor, 'method') else 'N/A',
            "Clase Suportate": list(model.label_decoder.values()),
            "Numărul de Clase": len(model.label_decoder)
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            for key, value in model_info.items():
                st.metric(key, str(value))
        
        with col2:
            st.subheader("Distribuția Claselor Suportate")
            classes = list(model.label_decoder.values())
            fig = px.bar(
                x=classes,
                y=[1] * len(classes),
                title="Clase de Sentiment Suportate"
            )
            fig.update_layout(showlegend=False, yaxis_title="")
            st.plotly_chart(fig, width='stretch')
        
        # Exemplu de preprocessing
        st.subheader("Exemplu de Preprocessing")
        
        sample_text = "I absolutely LOVE this product!!! 😊 Best purchase ever @company #amazing"
        preprocessor = TextPreprocessor()
        processed_sample = preprocessor.preprocess_text(sample_text)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Text Original:**")
            st.code(sample_text)
        
        with col2:
            st.write("**Text Procesat:**")
            st.code(processed_sample)
    
    with tab4:
        st.header("Despre Aplicație")
        
        st.markdown("""
        ### 🎯 Scopul Aplicației
        
        Această aplicație demonstrează un sistem complet de analiză automată a sentimentelor în social media, 
        dezvoltat ca parte a unui proiect de Inteligență Artificială.
        
        ### 🔧 Funcționalități
        
        - **Analiză Individuală**: Analizează sentimentul unui text individual
        - **Analiză Batch**: Procesează multiple texte simultan
        - **Preprocessing Avansat**: Curățare și standardizare automată a textelor
        - **Încredere în Predicții**: Afișează probabilitățile pentru fiecare clasă
        - **Export Rezultate**: Descarcă rezultatele în format CSV
        
        ### 🧠 Tehnologii Utilizate
        
        - **Machine Learning**: Scikit-learn pentru modele clasice
        - **NLP**: NLTK pentru procesarea limbajului natural
        - **Interfața Web**: Streamlit pentru interfața interactivă
        - **Vizualizări**: Plotly pentru grafice interactive
        - **Preprocesare**: Curățare avansată de texte din social media
        
        ### 📊 Tipuri de Sentiment
        
        - **😊 Pozitiv**: Exprimă satisfacție, bucurie sau apreciere
        - **😞 Negativ**: Exprimă nemulțumire, frustrare sau critici
        - **😐 Neutru**: Neutru sau informativ, fără tonalitate emoțională clară
        
        ### 🚀 Despre Proiect
        
        Acest sistem a fost dezvoltat pentru a demonstra aplicarea practică a tehnicilor de învățare automată 
        în analiza sentimentelor din social media. Proiectul include:
        
        - Preprocesarea datelor textuale
        - Extragerea caracteristicilor (TF-IDF, Embeddings)
        - Antrenarea modelelor (Logistic Regression, SVM, BERT)
        - Evaluarea performanței
        - Implementarea unei interfețe prietenoase
        
        ### 📧 Contact
        
        Pentru întrebări sau sugestii despre acest proiect, vă rugăm să contactați dezvoltatorul.
        """)
        
        # Footer
        st.markdown("---")
        st.markdown(
            "<div style='text-align: center; color: #666;'>"
            f"© 2024 Sentiment Analysis Tool | Ultima actualizare: {datetime.now().strftime('%d/%m/%Y')}"
            "</div>",
            unsafe_allow_html=True
        )


if __name__ == "__main__":
    main()