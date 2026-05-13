# config.py
# Central configuration for the HR Attrition Pipeline
# Edit this file to change paths, model parameters, or AWS settings

import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR = os.path.join(BASE_DIR, "logs")

RAW_DATA_PATH = os.path.join(DATA_DIR, "hr_data.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "hr_data_processed.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "attrition_predictions.csv")
FEATURE_IMPORTANCE_PATH = os.path.join(OUTPUT_DIR, "feature_importance.csv")
MODEL_PERFORMANCE_PATH = os.path.join(OUTPUT_DIR, "model_performance.csv")
LOG_PATH = os.path.join(LOG_DIR, "pipeline.log")

# ── Target & Features ──────────────────────────────────────────────────────
TARGET_COLUMN = "Attrition"

# Columns to drop (non-predictive)
COLUMNS_TO_DROP = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]

# Categorical columns to encode
CATEGORICAL_COLUMNS = [
    "BusinessTravel", "Department", "EducationField",
    "Gender", "JobRole", "MaritalStatus", "OverTime"
]

# ── Model Parameters ───────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2

RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "class_weight": "balanced"   # handles class imbalance (fewer attritions)
}

GRADIENT_BOOSTING_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "random_state": RANDOM_STATE
}

LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
    "class_weight": "balanced"
}

# ── AWS S3 Settings ────────────────────────────────────────────────────────
# Set these as environment variables or fill in directly (never hardcode secrets)
AWS_BUCKET_NAME = os.environ.get("AWS_BUCKET_NAME", "your-hr-pipeline-bucket")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
S3_OUTPUT_PREFIX = "hr-attrition/outputs/"
S3_MODEL_PREFIX = "hr-attrition/models/"

# ── Attrition Risk Thresholds ──────────────────────────────────────────────
HIGH_RISK_THRESHOLD = 0.70     # probability >= 70% → High Risk
MEDIUM_RISK_THRESHOLD = 0.40   # probability 40-70% → Medium Risk
                                # probability < 40%  → Low Risk
