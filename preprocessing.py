# preprocessing.py
# Step 2: Clean, encode, and engineer features

import pandas as pd
import numpy as np
import logging
import sys
from sklearn.preprocessing import StandardScaler
from config import (
    RAW_DATA_PATH, PROCESSED_DATA_PATH, TARGET_COLUMN,
    COLUMNS_TO_DROP, CATEGORICAL_COLUMNS, LOG_PATH
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Attrition Yes/No to binary 1/0."""
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    logger.info(f"Target encoded: 1=Attrition, 0=No Attrition")
    return df


def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns with no predictive value."""
    cols_present = [c for c in COLUMNS_TO_DROP if c in df.columns]
    df = df.drop(columns=cols_present)
    logger.info(f"Dropped {len(cols_present)} non-predictive columns: {cols_present}")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    cols_present = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    df = pd.get_dummies(df, columns=cols_present, drop_first=True)
    logger.info(f"One-hot encoded {len(cols_present)} categorical columns")
    logger.info(f"Dataset now has {len(df.columns)} columns after encoding")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features that improve model performance."""

    # Income per year of experience — low ratio = potentially underpaid
    df["IncomePerYearExp"] = df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1)

    # Years without promotion — longer = more frustration risk
    df["YearsWithoutPromotion"] = df["YearsAtCompany"] - df["YearsSinceLastPromotion"]

    # Tenure ratio — proportion of career spent at current company
    df["TenureRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1)

    # Satisfaction score — composite of multiple satisfaction ratings
    satisfaction_cols = ["JobSatisfaction", "EnvironmentSatisfaction",
                         "RelationshipSatisfaction", "WorkLifeBalance"]
    available = [c for c in satisfaction_cols if c in df.columns]
    if available:
        df["CompositeSatisfactionScore"] = df[available].mean(axis=1)

    # High overtime flag — binary feature for overworked employees
    if "OverTime_Yes" in df.columns:
        df["IsHighRisk"] = (
            (df["OverTime_Yes"] == 1) &
            (df["JobSatisfaction"] <= 2)
        ).astype(int)

    logger.info(f"Engineered 5 new features: IncomePerYearExp, YearsWithoutPromotion, "
                f"TenureRatio, CompositeSatisfactionScore, IsHighRisk")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill any remaining missing values."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    logger.info("Missing values filled with column medians")
    return df


def preprocess(df: pd.DataFrame = None) -> pd.DataFrame:
    """Run full preprocessing pipeline."""
    if df is None:
        df = pd.read_csv(RAW_DATA_PATH)
        logger.info(f"Loaded raw data: {len(df):,} rows")

    logger.info("Starting preprocessing pipeline...")

    df = encode_target(df)
    df = drop_irrelevant_columns(df)
    df = engineer_features(df)
    df = encode_categoricals(df)
    df = handle_missing_values(df)

    # Save processed data
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(f"Processed data saved to: {PROCESSED_DATA_PATH}")
    logger.info(f"Final dataset shape: {df.shape}")

    return df


if __name__ == "__main__":
    df = preprocess()
    logger.info("Preprocessing complete")
    print(f"\nFeature summary:\n{df.describe().round(2)}")
