"""
Inference engine for movie popularity and trending hit prediction.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import joblib
import numpy as np
import pandas as pd

from src import config
from src.utils.logger import get_logger

logger = get_logger("MoviePredictor")


class MoviePredictor:
    """
    Loads trained artifacts and exposes single and batch prediction methods.
    """

    def __init__(
        self,
        preprocessor_path: Optional[Union[Path, str]] = None,
        regression_model_path: Optional[Union[Path, str]] = None,
        classification_model_path: Optional[Union[Path, str]] = None,
    ):
        self.preprocessor_path = Path(preprocessor_path or config.PREPROCESSOR_PATH)
        self.regression_model_path = Path(regression_model_path or config.REGRESSION_MODEL_PATH)
        self.classification_model_path = Path(
            classification_model_path or config.CLASSIFICATION_MODEL_PATH
        )

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Loads serialized preprocessor and models from disk."""
        if not self.preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor not found: {self.preprocessor_path}")
        if not self.regression_model_path.exists():
            raise FileNotFoundError(f"Regressor model not found: {self.regression_model_path}")
        if not self.classification_model_path.exists():
            raise FileNotFoundError(f"Classifier model not found: {self.classification_model_path}")

        logger.info("Loading preprocessor and models into memory...")
        self.preprocessor = joblib.load(self.preprocessor_path)
        self.reg_model = joblib.load(self.regression_model_path)
        self.clf_model = joblib.load(self.classification_model_path)
        logger.info("All artifacts loaded successfully.")

    @staticmethod
    def _categorize_popularity(score: float) -> str:
        """Categorizes raw popularity score into an intuitive business tier."""
        if score >= 50.0:
            return "Viral Blockbuster"
        elif score >= config.POPULARITY_HIT_THRESHOLD:
            return "Trending Hit"
        elif score >= 6.5:
            return "Moderate Performer"
        else:
            return "Niche / Low Buzz"

    def predict_single(self, movie: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs inference on a single movie input dictionary.

        Args:
            movie: Dictionary containing keys such as 'title', 'original_title',
                   'overview', 'release_date', 'original_language', 'vote_count', 'vote_average'.

        Returns:
            Dict[str, Any]: Prediction results including popularity score, hit classification,
                            probability, and business tier.
        """
        input_df = pd.DataFrame([movie])
        X_trans = self.preprocessor.transform(input_df)

        # Regression prediction
        pred_pop = float(np.clip(self.reg_model.predict(X_trans)[0], 0.0, None))

        # Classification prediction & probability
        if hasattr(self.clf_model, "predict_proba"):
            hit_prob = float(self.clf_model.predict_proba(X_trans)[0][1])
        else:
            hit_prob = 1.0 if self.clf_model.predict(X_trans)[0] == 1 else 0.0

        is_hit = bool(hit_prob >= 0.5)
        tier = self._categorize_popularity(pred_pop)

        return {
            "title": movie.get("title", "Untitled Movie"),
            "predicted_popularity": round(pred_pop, 2),
            "is_trending_hit": is_hit,
            "hit_probability": round(hit_prob, 4),
            "popularity_tier": tier,
            "threshold_used": config.POPULARITY_HIT_THRESHOLD,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs inference across a DataFrame of movie inputs.

        Args:
            df: DataFrame containing movie feature columns.

        Returns:
            pd.DataFrame: Original DataFrame enriched with prediction columns.
        """
        df_out = df.copy()
        X_trans = self.preprocessor.transform(df_out)

        pred_pops = np.clip(self.reg_model.predict(X_trans), 0.0, None)
        df_out["predicted_popularity"] = np.round(pred_pops, 2)

        if hasattr(self.clf_model, "predict_proba"):
            probs = self.clf_model.predict_proba(X_trans)[:, 1]
        else:
            probs = (self.clf_model.predict(X_trans) == 1).astype(float)

        df_out["hit_probability"] = np.round(probs, 4)
        df_out["is_trending_hit"] = df_out["hit_probability"] >= 0.5
        df_out["popularity_tier"] = [self._categorize_popularity(p) for p in pred_pops]

        return df_out
