"""
End-to-End ML Pipeline Orchestrator.
Coordinates data ingestion, cleaning, feature engineering, model training,
cross-validation, test evaluation, and artifact generation.
"""
import argparse
import sys
from typing import Dict, Any

from src import config
from src.data.loader import load_raw_data
from src.data.cleaner import clean_and_split_data
from src.models.trainer import train_and_save_pipeline
from src.models.evaluate import evaluate_pipeline
from src.models.predict import MoviePredictor
from src.utils.logger import get_logger

logger = get_logger("PipelineOrchestrator")


def run_full_pipeline() -> Dict[str, Any]:
    """
    Executes the entire end-to-end Machine Learning pipeline:
    1. Loads raw dataset
    2. Cleans & splits into stratified train/test sets
    3. Fits custom feature transformers
    4. Trains and tunes regression and classification models via Cross-Validation
    5. Serializes best models and preprocessors to disk
    6. Evaluates models on unseen test data and generates diagnostic figures
    7. Runs sample test inferences

    Returns:
        Dict[str, Any]: Evaluation summary.
    """
    logger.info("==================================================")
    logger.info("   STARTING END-TO-END TRENDING MOVIES PIPELINE   ")
    logger.info("==================================================")

    # Step 1: Ingestion
    logger.info("[Step 1/5] Ingesting raw dataset...")
    raw_df = load_raw_data(config.RAW_DATA_PATH)

    # Step 2: Cleaning & Splitting
    logger.info("[Step 2/5] Cleaning and splitting dataset...")
    train_df, test_df = clean_and_split_data(raw_df)

    # Step 3: Model Training & Tuning
    logger.info("[Step 3/5] Fitting feature pipeline and training models...")
    preprocessor, reg_model, clf_model, training_summary = train_and_save_pipeline(train_df)

    # Step 4: Evaluation on Unseen Test Set
    logger.info("[Step 4/5] Evaluating on test set and producing diagnostic plots...")
    evaluation_results = evaluate_pipeline(
        preprocessor=preprocessor,
        reg_model=reg_model,
        clf_model=clf_model,
        test_df=test_df,
        training_summary=training_summary,
    )

    # Step 5: Verification Inference
    logger.info("[Step 5/5] Running sanity inference verification...")
    predictor = MoviePredictor()
    sample_movie = {
        "title": "Interstellar 2: Beyond The Event Horizon",
        "original_title": "Interstellar 2: Beyond The Event Horizon",
        "overview": (
            "A new crew of astronauts and astrophysicists embark on a perilous voyage "
            "through a newly opened singularity to recover lost temporal signals."
        ),
        "release_date": "2027-07-16",
        "original_language": "en",
        "vote_count": 0,
        "vote_average": 0.0,
    }
    pred = predictor.predict_single(sample_movie)
    logger.info(f"Sample Prediction Result:\n{pred}")

    logger.info("==================================================")
    logger.info("   PIPELINE EXECUTION COMPLETED SUCCESSFULLY!    ")
    logger.info("==================================================")

    return evaluation_results


def main():
    parser = argparse.ArgumentParser(description="Trending Movies ML Pipeline CLI")
    parser.add_argument(
        "--step",
        choices=["all", "data", "train", "eval", "predict"],
        default="all",
        help="Specify which pipeline step to run (default: 'all')",
    )

    args = parser.parse_args()

    if args.step == "all":
        run_full_pipeline()
    elif args.step == "data":
        raw_df = load_raw_data(config.RAW_DATA_PATH)
        clean_and_split_data(raw_df)
    elif args.step == "predict":
        predictor = MoviePredictor()
        sample = {
            "title": "Spider-Man: Brand New Day",
            "original_title": "Spider-Man: Brand New Day",
            "overview": "Peter Parker faces a new challenge in NYC.",
            "release_date": "2026-07-29",
            "original_language": "en",
            "vote_count": 5923,
            "vote_average": 8.47,
        }
        res = predictor.predict_single(sample)
        print("Prediction:", res)


if __name__ == "__main__":
    main()
