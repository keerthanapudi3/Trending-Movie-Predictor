"""
Data cleaning and dataset splitting module.
"""
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.utils.logger import get_logger

logger = get_logger("DataCleaner")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw DataFrame by removing duplicates, uninformative columns,
    and handling missing values.

    Args:
        df: Raw input DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    df = df.copy()
    initial_rows = len(df)

    # 1. Drop unused or artifact columns
    cols_to_drop = [c for c in config.DROP_COLUMNS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        logger.info(f"Dropped columns: {cols_to_drop}")

    # 2. Deduplicate based on movie id
    if config.ID_COLUMN in df.columns:
        dups = df.duplicated(subset=[config.ID_COLUMN]).sum()
        if dups > 0:
            df = df.drop_duplicates(subset=[config.ID_COLUMN], keep="first")
            logger.info(f"Removed {dups} duplicate records based on '{config.ID_COLUMN}'")

    # 3. Handle missing values
    if "title" in df.columns and "original_title" in df.columns:
        df["title"] = df["title"].fillna(df["original_title"]).fillna("Unknown Title")
        df["original_title"] = df["original_title"].fillna(df["title"]).fillna("Unknown Title")
    elif "title" in df.columns:
        df["title"] = df["title"].fillna("Unknown Title")

    if "overview" in df.columns:
        df["overview"] = df["overview"].fillna("").astype(str)

    if "original_language" in df.columns:
        df["original_language"] = df["original_language"].fillna("en").astype(str).str.lower().str.strip()

    if "vote_count" in df.columns:
        df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)

    if "vote_average" in df.columns:
        df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).astype(float)

    if "popularity" in df.columns:
        df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0).astype(float)
        # Ensure positive values for log stability
        df["popularity"] = df["popularity"].clip(lower=0.0)

    # Clean release_date
    if config.DATE_COLUMN in df.columns:
        # Convert valid dates, fill missing with dataset mode
        parsed_dates = pd.to_datetime(df[config.DATE_COLUMN], errors="coerce")
        mode_date = parsed_dates.mode()
        fallback_date = mode_date.iloc[0] if not mode_date.empty else pd.Timestamp(config.REFERENCE_DATE)
        df[config.DATE_COLUMN] = parsed_dates.fillna(fallback_date).dt.strftime("%Y-%m-%d")

    # 4. Generate Classification Target: is_trending_hit
    if config.TARGET_REGRESSION in df.columns:
        df[config.TARGET_CLASSIFICATION] = (
            df[config.TARGET_REGRESSION] >= config.POPULARITY_HIT_THRESHOLD
        ).astype(int)
        hit_ratio = df[config.TARGET_CLASSIFICATION].mean()
        logger.info(
            f"Created classification target '{config.TARGET_CLASSIFICATION}': "
            f"{df[config.TARGET_CLASSIFICATION].sum()} hits ({hit_ratio * 100:.1f}%)"
        )

    logger.info(f"Data cleaning complete: {initial_rows} -> {len(df)} records remaining")
    return df


def clean_and_split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = config.RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cleans raw DataFrame and performs stratified train/test split.

    Args:
        df: Raw DataFrame.
        test_size: Proportion of test set (default 0.2).
        random_state: Seed for reproducibility.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
    """
    cleaned_df = clean_dataframe(df)

    stratify_col = (
        cleaned_df[config.TARGET_CLASSIFICATION]
        if config.TARGET_CLASSIFICATION in cleaned_df.columns
        else None
    )

    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    # Save to processed data folder
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(config.TRAIN_DATA_PATH, index=False)
    test_df.to_csv(config.TEST_DATA_PATH, index=False)

    logger.info(
        f"Train/Test split complete. Train shape: {train_df.shape}, Test shape: {test_df.shape}"
    )
    logger.info(f"Saved processed data to {config.PROCESSED_DATA_DIR}")
    return train_df, test_df
