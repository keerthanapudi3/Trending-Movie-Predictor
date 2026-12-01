"""
Data loading module for TMDB Trending Movies dataset.
"""
from pathlib import Path
from typing import Union
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("DataLoader")

REQUIRED_COLUMNS = [
    "id",
    "title",
    "popularity",
    "release_date",
    "original_language",
    "vote_count",
    "vote_average",
]


def load_raw_data(filepath: Union[Path, str]) -> pd.DataFrame:
    """
    Loads raw CSV data from the specified path and validates schema.

    Args:
        filepath: Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(filepath)
    if not path.exists():
        logger.error(f"Dataset file not found at: {path}")
        raise FileNotFoundError(f"File not found: {path}")

    logger.info(f"Loading raw dataset from {path}")
    df = pd.read_csv(path)
    logger.info(f"Raw data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")

    # Validate required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        error_msg = f"Dataset is missing required columns: {missing}"
        logger.error(error_msg)
        raise ValueError(error_msg)

    return df
