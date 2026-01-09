# Proiect: Sentiment Analysis (Aplicație Web)

**Scurt:** Acest proiect conține o aplicație web (Streamlit) pentru analiză de sentimente și codul folosit la antrenament/explorare (notebook-uri și scripturi) în folderul arhivat.

## Structură (pe scurt) 🔧
- `web_app/` — aplicația Streamlit (`app.py`, `utils.py`) și dependențele pentru web în `web_app/requirements-web.txt` ✅
- `models/` — modele pregătite pentru inferență (`models/best_model/`, `models/logistic_regression_tfidf/`, etc.)
- `training/archive_web_cleanup_YYYYMMDD/` — cod de training, notebook-uri și seturi de date

## Cerințe (instalare) ⚙️
1. Creează un mediu virtual (recomandat):
```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
```
2. Instalează dependențele generale (fișierul `requirements.txt` din rădăcină):
```powershell
python -m pip install -r requirements.txt
```
3. Pentru rularea aplicației web instalează în plus dependențele din `web_app/requirements-web.txt` (dacă vrei doar web):
```powershell
python -m pip install -r sentiment_analysis/web_app/requirements-web.txt
```

## Cum rulezi aplicația web (local) 🚀
Se da run la run_web_windowed.bat

## Cum reproduc antrenamentele și noteboook-urile 🧪
- Găsești codul de antrenament, seturile de date și notebook-urile în `sentiment_analysis/training/archive_web_cleanup_20260107/`.
- Dacă vrei să rulezi antrenamente sau modele avansate, folosește fișierul de cerințe specific din folderul de training.

## Fișiere utile
- `sentiment_analysis/web_app/README.md` — instrucțiuni scurte pentru web
- `sentiment_analysis/training/archive_web_cleanup_20260107/requirements.txt` — dependențe pentru training și experimentare

