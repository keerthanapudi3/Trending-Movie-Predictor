"""
Feature Engineering module for Trending Movies pipeline.
Defines custom scikit-learn transformers and preprocessing pipeline.
"""
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.utils.logger import get_logger

logger = get_logger("FeatureEngineer")


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts temporal features from movie release_date.
    """

    def __init__(self, date_col: str = config.DATE_COLUMN, ref_date: str = config.REFERENCE_DATE):
        self.date_col = date_col
        self.ref_date = pd.Timestamp(ref_date)

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = pd.DataFrame(index=X.index)
        dates = pd.to_datetime(X.get(self.date_col, self.ref_date), errors="coerce").fillna(self.ref_date)

        X_out["release_year"] = dates.dt.year.astype(float)
        X_out["release_month"] = dates.dt.month.astype(float)
        X_out["release_day"] = dates.dt.day.astype(float)
        X_out["release_dayofweek"] = dates.dt.dayofweek.astype(float)
        X_out["release_quarter"] = dates.dt.quarter.astype(float)
        X_out["is_weekend_release"] = dates.dt.dayofweek.isin([4, 5, 6]).astype(float)

        # Days relative to reference date (positive = past movie, negative = upcoming)
        days_diff = (self.ref_date - dates).dt.total_seconds() / (24 * 3600)
        X_out["movie_age_years"] = (days_diff / 365.25).clip(lower=-5.0, upper=120.0)
        X_out["is_future_release"] = (dates > self.ref_date).astype(float)

        return X_out


class TextMetadataExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts length and linguistic metadata features from movie titles and overviews.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = pd.DataFrame(index=X.index)

        title = X.get("title", pd.Series("", index=X.index)).fillna("").astype(str)
        orig_title = X.get("original_title", pd.Series("", index=X.index)).fillna("").astype(str)
        overview = X.get("overview", pd.Series("", index=X.index)).fillna("").astype(str)

        X_out["title_char_len"] = title.str.len().astype(float)
        X_out["title_word_count"] = title.apply(lambda s: len(s.split())).astype(float)
        X_out["overview_char_len"] = overview.str.len().astype(float)
        X_out["overview_word_count"] = overview.apply(lambda s: len(s.split())).astype(float)
        X_out["is_title_adapted"] = (
            title.str.lower().str.strip() != orig_title.str.lower().str.strip()
        ).astype(float)

        return X_out


class VoteFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts engagement and rating transformation features.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = pd.DataFrame(index=X.index)

        vote_count = pd.to_numeric(X.get("vote_count", 0), errors="coerce").fillna(0).clip(lower=0)
        vote_avg = pd.to_numeric(X.get("vote_average", 0.0), errors="coerce").fillna(0.0).clip(0.0, 10.0)

        X_out["has_votes"] = (vote_count > 0).astype(float)
        X_out["log_vote_count"] = np.log1p(vote_count).astype(float)
        X_out["vote_average"] = vote_avg.astype(float)
        X_out["vote_interaction"] = (X_out["log_vote_count"] * vote_avg).astype(float)

        return X_out


class LanguageGrouper(BaseEstimator, TransformerMixin):
    """
    Groups low-frequency languages into an 'other' bucket.
    """

    def __init__(self, top_languages: Optional[List[str]] = None):
        self.top_languages = top_languages or config.TOP_LANGUAGES

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = pd.DataFrame(index=X.index)
        lang = (
            X.get("original_language", pd.Series("en", index=X.index))
            .fillna("en")
            .astype(str)
            .str.lower()
            .str.strip()
        )
        X_out["language_grouped"] = lang.apply(
            lambda l: l if l in self.top_languages else "other"
        )
        return X_out


class FullFeaturePipeline(BaseEstimator, TransformerMixin):
    """
    Orchestrates all tabular and text transformations into a unified feature matrix.
    """

    def __init__(self, n_text_components: int = 15):
        self.n_text_components = n_text_components
        self.date_extractor = DateFeatureExtractor()
        self.text_meta_extractor = TextMetadataExtractor()
        self.vote_extractor = VoteFeatureExtractor()
        self.lang_grouper = LanguageGrouper()

        self.num_scaler = StandardScaler()
        self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.tfidf = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
        self.svd = TruncatedSVD(n_components=self.n_text_components, random_state=config.RANDOM_SEED)

        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        logger.info("Fitting FullFeaturePipeline...")
        # 1. Fit tabular features
        date_feats = self.date_extractor.fit_transform(X)
        meta_feats = self.text_meta_extractor.fit_transform(X)
        vote_feats = self.vote_extractor.fit_transform(X)
        dense_num = pd.concat([date_feats, meta_feats, vote_feats], axis=1)
        self.num_scaler.fit(dense_num)

        # 2. Fit categorical
        cat_df = self.lang_grouper.fit_transform(X)
        self.cat_encoder.fit(cat_df[["language_grouped"]])

        # 3. Fit NLP overview
        overviews = X.get("overview", pd.Series("", index=X.index)).fillna("").astype(str)
        tfidf_mat = self.tfidf.fit_transform(overviews)
        self.svd.fit(tfidf_mat)

        # Compile feature names
        num_names = list(dense_num.columns)
        cat_names = [f"lang_{c}" for c in self.cat_encoder.categories_[0]]
        svd_names = [f"overview_topic_{i+1}" for i in range(self.n_text_components)]
        self.feature_names_ = num_names + cat_names + svd_names

        logger.info(f"FullFeaturePipeline fitted successfully: {len(self.feature_names_)} total features")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        # Tabular numeric
        date_feats = self.date_extractor.transform(X)
        meta_feats = self.text_meta_extractor.transform(X)
        vote_feats = self.vote_extractor.transform(X)
        dense_num = pd.concat([date_feats, meta_feats, vote_feats], axis=1)
        scaled_num = self.num_scaler.transform(dense_num)

        # Categorical
        cat_df = self.lang_grouper.transform(X)
        encoded_cat = self.cat_encoder.transform(cat_df[["language_grouped"]])

        # NLP overview
        overviews = X.get("overview", pd.Series("", index=X.index)).fillna("").astype(str)
        tfidf_mat = self.tfidf.transform(overviews)
        svd_mat = self.svd.transform(tfidf_mat)

        return np.hstack([scaled_num, encoded_cat, svd_mat])

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return self.feature_names_


def build_preprocessor() -> FullFeaturePipeline:
    """Builds and returns the complete feature engineering pipeline."""
    return FullFeaturePipeline()
