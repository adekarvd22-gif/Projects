# data_ingestion.py
# Step 1: Load and validate raw HR data

import pandas as pd
import logging
import sys
import os
from config import RAW_DATA_PATH, TARGET_COLUMN, LOG_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw CSV data and perform basic validation."""
    logger.info(f"Loading data from: {path}")

    if not os.path.exists(path):
        logger.error(f"Data file not found at {path}")
        logger.error("Please download the IBM HR Analytics dataset from Kaggle:")
        logger.error("https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset")
        logger.error("Save it as: data/hr_data.csv")
        sys.exit(1)

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows and {len(df.columns)} columns")

    # Validate target column exists
    if TARGET_COLUMN not in df.columns:
        logger.error(f"Target column '{TARGET_COLUMN}' not found in dataset")
        sys.exit(1)

    # Log class distribution
    attrition_counts = df[TARGET_COLUMN].value_counts()
    attrition_rate = (attrition_counts.get("Yes", 0) / len(df)) * 100
    logger.info(f"Attrition rate: {attrition_rate:.1f}% ({attrition_counts.get('Yes', 0)} employees)")

    # Check for missing values
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        logger.warning(f"Missing values detected:\n{missing_cols}")
    else:
        logger.info("No missing values found")

    # Log basic stats
    logger.info(f"Age range: {df['Age'].min()} - {df['Age'].max()}")
    logger.info(f"Departments: {df['Department'].unique().tolist()}")
    logger.info(f"Job Roles: {df['JobRole'].nunique()} unique roles")

    return df


def validate_schema(df: pd.DataFrame) -> bool:
    """Validate expected columns are present."""
    expected_columns = [
        "Age", "Attrition", "BusinessTravel", "DailyRate", "Department",
        "DistanceFromHome", "Education", "EducationField", "EnvironmentSatisfaction",
        "Gender", "HourlyRate", "JobInvolvement", "JobLevel", "JobRole",
        "JobSatisfaction", "MaritalStatus", "MonthlyIncome", "MonthlyRate",
        "NumCompaniesWorked", "OverTime", "PercentSalaryHike", "PerformanceRating",
        "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
        "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
        "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"
    ]
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing expected columns: {missing_cols}")
        return False
    logger.info("Schema validation passed")
    return True


if __name__ == "__main__":
    df = load_data()
    validate_schema(df)
    logger.info("Data ingestion complete")
