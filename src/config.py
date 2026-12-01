"""
Centralized Configuration for Trending Movies ML Pipeline.
Contains directory paths, feature schema, hyperparameters, and target definitions.
"""
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "trending_movies.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# Serialized Model Paths
REGRESSION_MODEL_PATH = MODELS_DIR / "popularity_regressor.joblib"
CLASSIFICATION_MODEL_PATH = MODELS_DIR / "hit_classifier.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "feature_preprocessor.joblib"

# Reproducibility
RANDOM_SEED = 42

# Target definitions
# Primary continuous target: popularity
TARGET_REGRESSION = "popularity"
# Primary binary classification target: is_trending_hit (top 25% percentile of popularity)
TARGET_CLASSIFICATION = "is_trending_hit"
POPULARITY_HIT_THRESHOLD = 11.34  # ~75th percentile in the dataset

# Features Configuration
DROP_COLUMNS = ["Unnamed: 0", "adult"]
ID_COLUMN = "id"
TEXT_COLUMNS = ["title", "original_title", "overview"]
DATE_COLUMN = "release_date"
CATEGORICAL_COLUMNS = ["original_language"]
NUMERICAL_COLUMNS = ["vote_count", "vote_average"]

# Top languages to keep; all others mapped to 'other'
TOP_LANGUAGES = ["en", "ja", "fr", "es", "ko", "zh", "cn", "de", "it", "ru"]

# Reference Date for temporal feature engineering
REFERENCE_DATE = "2026-11-18"
