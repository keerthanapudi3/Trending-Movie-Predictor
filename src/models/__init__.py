"""
Models package for training, evaluation, and inference.
"""
from src.models.trainer import (
    train_and_save_pipeline,
    train_regression_models,
    train_classification_models,
)
from src.models.evaluate import evaluate_pipeline
from src.models.predict import MoviePredictor

__all__ = [
    "train_and_save_pipeline",
    "train_regression_models",
    "train_classification_models",
    "evaluate_pipeline",
    "MoviePredictor",
]
