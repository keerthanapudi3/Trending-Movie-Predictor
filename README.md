# Trending-Movie-Predictor

End-to-end Machine Learning pipeline and FastAPI web application for predicting movie **popularity scores** (regression) and classifying **Trending Hits** (top 25% percentile, popularity >= 11.34).

---

## Project Structure

```text
Trending_Movies/
├── api/
│   ├── main.py              # FastAPI backend & prediction endpoints
│   ├── templates/index.html # Interactive dashboard UI
│   └── static/              # Stylesheet and client-side JS
├── artifacts/
│   ├── figures/             # Diagnostic plots (ROC, Confusion Matrix, Residuals, Feature Importance)
│   ├── metrics/             # evaluation_metrics.json
│   └── models/              # Serialized preprocessor, regressor, and classifier (.joblib)
├── data/
│   ├── raw/                 # Raw dataset (trending_movies.csv)
│   └── processed/           # Stratified train.csv & test.csv splits
├── src/
│   ├── config.py            # Paths, feature schema, and thresholds
│   ├── pipeline.py          # End-to-end CLI pipeline orchestrator
│   ├── data/                # Ingestion and cleaning modules
│   ├── features/            # Custom scikit-learn transformers + TF-IDF/SVD pipeline
│   ├── models/              # Cross-validation training, evaluation, and inference
│   └── utils/               # Logging utilities
└── requirements.txt
```

---

## Model Performance (Unseen Test Set)

- **Best Regressor:** Random Forest Regressor (`RMSE = 10.0949`, `MAE = 3.3619`, `R² = 0.4333`)
- **Best Classifier:** Random Forest Classifier (`ROC-AUC = 0.9106`, `PR-AUC = 0.8267`, `F1 = 0.7538`, `Accuracy = 0.8768`)
- **Engineered Features:** 43 features combining temporal release signals, title/overview metadata, log-transformed vote engagement, grouped languages, and TF-IDF + TruncatedSVD text topics.

---

## Quick Start

### 1. Create & activate virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the end-to-end ML pipeline
```bash
python -m src.pipeline
```

### 3. Launch the FastAPI Web UI
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/docs` for Swagger API docs).
