"""
Model Training, Cross-Validation, and Selection Module.
Supports Regression (Popularity score) and Classification (Trending Hit).
"""
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.features.engineer import FullFeaturePipeline, build_preprocessor
from src.utils.logger import get_logger

logger = get_logger("ModelTrainer")


def get_regression_models() -> Dict[str, Any]:
    """Returns candidate regression models wrapped with target log1p transform."""
    return {
        "Baseline (Mean)": DummyRegressor(strategy="mean"),
        "Ridge Regression": TransformedTargetRegressor(
            regressor=Ridge(alpha=10.0, random_state=config.RANDOM_SEED),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "Random Forest Regressor": TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                min_samples_split=5,
                random_state=config.RANDOM_SEED,
                n_jobs=-1,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "HistGradientBoosting Regressor": TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(
                max_iter=150,
                max_depth=8,
                learning_rate=0.08,
                min_samples_leaf=20,
                random_state=config.RANDOM_SEED,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }


def get_classification_models() -> Dict[str, Any]:
    """Returns candidate classification models."""
    return {
        "Baseline (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=config.RANDOM_SEED,
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        ),
        "HistGradientBoosting Classifier": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=8,
            learning_rate=0.08,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
        ),
    }


def train_regression_models(
    X_train_trans: np.ndarray, y_train: np.ndarray
) -> Tuple[Any, str, Dict[str, Dict[str, float]]]:
    """
    Evaluates candidate regression models using 5-Fold Cross-Validation,
    selects the top performing model, and fits it on all training data.
    """
    logger.info("--- Starting Regression Model Training & Cross-Validation ---")
    models = get_regression_models()
    kf = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    cv_results = {}
    best_score = -float("inf")
    best_name = ""
    best_model = None

    for name, model in models.items():
        logger.info(f"Evaluating {name} with 5-Fold CV...")
        scores = cross_validate(
            model,
            X_train_trans,
            y_train,
            cv=kf,
            scoring={
                "r2": "r2",
                "neg_rmse": "neg_root_mean_squared_error",
                "neg_mae": "neg_mean_absolute_error",
            },
            n_jobs=-1,
        )

        mean_r2 = float(np.mean(scores["test_r2"]))
        mean_rmse = float(-np.mean(scores["test_neg_rmse"]))
        mean_mae = float(-np.mean(scores["test_neg_mae"]))

        cv_results[name] = {
            "cv_r2": round(mean_r2, 4),
            "cv_rmse": round(mean_rmse, 4),
            "cv_mae": round(mean_mae, 4),
        }
        logger.info(
            f"[{name}] CV R²: {mean_r2:.4f} | CV RMSE: {mean_rmse:.4f} | CV MAE: {mean_mae:.4f}"
        )

        # Selection criterion: highest CV R²
        if mean_r2 > best_score:
            best_score = mean_r2
            best_name = name
            best_model = model

    logger.info(f"Selected Best Regression Model: {best_name} (CV R²: {best_score:.4f})")
    # Fit best model on complete training features
    best_model.fit(X_train_trans, y_train)

    return best_model, best_name, cv_results


def train_classification_models(
    X_train_trans: np.ndarray, y_train: np.ndarray
) -> Tuple[Any, str, Dict[str, Dict[str, float]]]:
    """
    Evaluates candidate classification models using 5-Fold Stratified Cross-Validation,
    selects the top model, and fits it on all training data.
    """
    logger.info("--- Starting Classification Model Training & Cross-Validation ---")
    models = get_classification_models()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    cv_results = {}
    best_score = -float("inf")
    best_name = ""
    best_model = None

    for name, model in models.items():
        logger.info(f"Evaluating {name} with 5-Fold Stratified CV...")
        scores = cross_validate(
            model,
            X_train_trans,
            y_train,
            cv=skf,
            scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
            n_jobs=-1,
        )

        mean_auc = float(np.mean(scores["test_roc_auc"]))
        mean_f1 = float(np.mean(scores["test_f1"]))
        mean_acc = float(np.mean(scores["test_accuracy"]))

        cv_results[name] = {
            "cv_roc_auc": round(mean_auc, 4),
            "cv_f1": round(mean_f1, 4),
            "cv_accuracy": round(mean_acc, 4),
        }
        logger.info(
            f"[{name}] CV ROC-AUC: {mean_auc:.4f} | CV F1: {mean_f1:.4f} | CV Accuracy: {mean_acc:.4f}"
        )

        # Selection criterion: highest ROC-AUC
        if mean_auc > best_score:
            best_score = mean_auc
            best_name = name
            best_model = model

    logger.info(f"Selected Best Classification Model: {best_name} (CV ROC-AUC: {best_score:.4f})")
    # Fit best model on complete training features
    best_model.fit(X_train_trans, y_train)

    return best_model, best_name, cv_results


def train_and_save_pipeline(
    train_df: pd.DataFrame,
) -> Tuple[FullFeaturePipeline, Any, Any, Dict[str, Any]]:
    """
    Orchestrates full feature preprocessor fitting and model training,
    and serializes models and preprocessors to disk.
    """
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fit Preprocessor
    preprocessor = build_preprocessor()
    X_train_trans = preprocessor.fit_transform(train_df)

    # Targets
    y_reg = train_df[config.TARGET_REGRESSION].values
    y_clf = train_df[config.TARGET_CLASSIFICATION].values

    # 2. Train Regressor
    best_reg_model, reg_name, reg_cv_metrics = train_regression_models(X_train_trans, y_reg)

    # 3. Train Classifier
    best_clf_model, clf_name, clf_cv_metrics = train_classification_models(X_train_trans, y_clf)

    # 4. Serialize Artifacts
    joblib.dump(preprocessor, config.PREPROCESSOR_PATH)
    joblib.dump(best_reg_model, config.REGRESSION_MODEL_PATH)
    joblib.dump(best_clf_model, config.CLASSIFICATION_MODEL_PATH)

    logger.info(f"Saved feature preprocessor to: {config.PREPROCESSOR_PATH}")
    logger.info(f"Saved regression model to: {config.REGRESSION_MODEL_PATH}")
    logger.info(f"Saved classification model to: {config.CLASSIFICATION_MODEL_PATH}")

    training_summary = {
        "best_regression_model": reg_name,
        "regression_cv_metrics": reg_cv_metrics,
        "best_classification_model": clf_name,
        "classification_cv_metrics": clf_cv_metrics,
        "n_features": len(preprocessor.get_feature_names_out()),
        "n_train_samples": len(train_df),
    }

    return preprocessor, best_reg_model, best_clf_model, training_summary
