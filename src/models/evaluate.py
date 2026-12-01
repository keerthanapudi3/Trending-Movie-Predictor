"""
Model Evaluation and Diagnostic Visualizations Module.
Computes test metrics and generates evaluation plots.
"""
import json
from typing import Any, Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

from src import config
from src.features.engineer import FullFeaturePipeline
from src.utils.logger import get_logger

logger = get_logger("ModelEvaluator")

# Set aesthetic styling for plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})


def evaluate_regression(
    model: Any, X_test_trans: np.ndarray, y_test: np.ndarray
) -> Dict[str, float]:
    """Computes comprehensive regression evaluation metrics."""
    y_pred = model.predict(X_test_trans)
    # Clip negative predictions if any
    y_pred = np.clip(y_pred, 0.0, None)

    rmse = float(root_mean_squared_error(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    medae = float(median_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    # MAPE computed on positive non-zero targets
    mask = y_test > 0
    mape = float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100)

    metrics = {
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "test_medae": round(medae, 4),
        "test_r2": round(r2, 4),
        "test_mape_percent": round(mape, 2),
    }

    logger.info(
        f"Regression Test Metrics -> RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f} | MedAE: {medae:.4f}"
    )
    return metrics, y_pred


def evaluate_classification(
    model: Any, X_test_trans: np.ndarray, y_test: np.ndarray
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Computes comprehensive classification evaluation metrics."""
    y_pred = model.predict(X_test_trans)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_trans)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test_trans)
        y_prob = 1 / (1 + np.exp(-scores))
    else:
        y_prob = y_pred.astype(float)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))

    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    metrics = {
        "test_accuracy": round(acc, 4),
        "test_precision": round(prec, 4),
        "test_recall": round(rec, 4),
        "test_f1": round(f1, 4),
        "test_roc_auc": round(roc_auc, 4),
        "test_pr_auc": round(pr_auc, 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }

    logger.info(
        f"Classification Test Metrics -> ROC-AUC: {roc_auc:.4f} | F1: {f1:.4f} | Accuracy: {acc:.4f} | Recall: {rec:.4f}"
    )
    return metrics, y_pred, y_prob


def plot_and_save_visualizations(
    y_test_reg: np.ndarray,
    y_pred_reg: np.ndarray,
    y_test_clf: np.ndarray,
    y_pred_clf: np.ndarray,
    y_prob_clf: np.ndarray,
    feature_names: list,
    reg_model: Any,
) -> None:
    """Generates and saves publication-quality evaluation figures."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs Predicted Regression Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter with log-scale visualization
    axes[0].scatter(y_test_reg, y_pred_reg, alpha=0.35, color="#2563eb", edgecolors="none", s=25)
    max_val = max(np.percentile(y_test_reg, 99.5), np.percentile(y_pred_reg, 99.5))
    axes[0].plot([0, max_val], [0, max_val], "r--", lw=2, label="Perfect Fit (y = x)")
    axes[0].set_xlim(0, max_val)
    axes[0].set_ylim(0, max_val)
    axes[0].set_title("Actual vs Predicted Popularity (99.5th %ile)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Actual Popularity")
    axes[0].set_ylabel("Predicted Popularity")
    axes[0].legend()

    # Residuals
    residuals = y_test_reg - y_pred_reg
    axes[1].scatter(y_pred_reg, residuals, alpha=0.35, color="#059669", edgecolors="none", s=25)
    axes[1].axhline(0, color="red", linestyle="--", lw=2)
    axes[1].set_xlim(0, max_val)
    axes[1].set_title("Residuals vs Predicted", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Predicted Popularity")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    pred_path = config.FIGURES_DIR / "actual_vs_predicted.png"
    plt.savefig(pred_path, dpi=200)
    plt.close()
    logger.info(f"Saved regression plot to {pred_path}")

    # 2. Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test_clf, y_pred_clf)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Regular Movie", "Trending Hit"],
        yticklabels=["Regular Movie", "Trending Hit"],
        cbar=False,
    )
    plt.title("Confusion Matrix (Trending Hit Classifier)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = config.FIGURES_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()
    logger.info(f"Saved confusion matrix plot to {cm_path}")

    # 3. ROC Curve
    fpr, tpr, _ = roc_curve(y_test_clf, y_prob_clf)
    auc_score = roc_auc_score(y_test_clf, y_prob_clf)

    plt.figure(figsize=(7, 5.5))
    plt.plot(fpr, tpr, color="#dc2626", lw=2.5, label=f"ROC Curve (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], color="#6b7280", linestyle="--", lw=1.5, label="Random Guess")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = config.FIGURES_DIR / "roc_curve.png"
    plt.savefig(roc_path, dpi=200)
    plt.close()
    logger.info(f"Saved ROC curve plot to {roc_path}")

    # 4. Feature Importance Plot
    # Extract underlying estimator if wrapped in TransformedTargetRegressor
    core_model = getattr(reg_model, "regressor_", reg_model)
    importances = None
    if hasattr(core_model, "feature_importances_"):
        importances = core_model.feature_importances_
    elif hasattr(core_model, "coef_"):
        importances = np.abs(core_model.coef_)

    if importances is not None and len(importances) == len(feature_names):
        top_idx = np.argsort(importances)[-15:]
        plt.figure(figsize=(9, 6))
        plt.barh(
            [feature_names[i] for i in top_idx],
            importances[top_idx],
            color="#4f46e5",
        )
        plt.title("Top 15 Most Influential Features", fontsize=13, fontweight="bold")
        plt.xlabel("Importance / Coefficient Magnitude")
        plt.tight_layout()
        feat_path = config.FIGURES_DIR / "feature_importance.png"
        plt.savefig(feat_path, dpi=200)
        plt.close()
        logger.info(f"Saved feature importance plot to {feat_path}")


def evaluate_pipeline(
    preprocessor: FullFeaturePipeline,
    reg_model: Any,
    clf_model: Any,
    test_df: pd.DataFrame,
    training_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluates both models on unseen test data, saves JSON metrics and visual plots.
    """
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("--- Evaluating Models on Unseen Test Set ---")

    X_test_trans = preprocessor.transform(test_df)
    y_test_reg = test_df[config.TARGET_REGRESSION].values
    y_test_clf = test_df[config.TARGET_CLASSIFICATION].values

    reg_metrics, y_pred_reg = evaluate_regression(reg_model, X_test_trans, y_test_reg)
    clf_metrics, y_pred_clf, y_prob_clf = evaluate_classification(
        clf_model, X_test_trans, y_test_clf
    )

    feature_names = preprocessor.get_feature_names_out()

    plot_and_save_visualizations(
        y_test_reg=y_test_reg,
        y_pred_reg=y_pred_reg,
        y_test_clf=y_test_clf,
        y_pred_clf=y_pred_clf,
        y_prob_clf=y_prob_clf,
        feature_names=feature_names,
        reg_model=reg_model,
    )

    full_metrics = {
        "training_summary": training_summary,
        "test_metrics": {
            "regression": reg_metrics,
            "classification": clf_metrics,
        },
        "dataset_info": {
            "test_samples": len(test_df),
            "test_hit_ratio": float(np.mean(y_test_clf)),
            "feature_count": len(feature_names),
        },
    }

    metrics_file = config.METRICS_DIR / "evaluation_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    logger.info(f"Saved evaluation metrics to {metrics_file}")
    return full_metrics
