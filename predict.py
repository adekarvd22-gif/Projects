# predict.py
# Step 4: Generate attrition risk predictions on processed data

import pandas as pd
import numpy as np
import logging
import sys
import joblib
from config import (
    PROCESSED_DATA_PATH, MODEL_PATH, PREDICTIONS_PATH,
    TARGET_COLUMN, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, LOG_PATH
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


def assign_risk_tier(probability: float) -> str:
    """Assign a human-readable risk tier based on attrition probability."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    elif probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium Risk"
    else:
        return "Low Risk"


def predict():
    """Load model and generate predictions with risk tiers."""

    # Load model
    logger.info(f"Loading model from: {MODEL_PATH}")
    model_bundle = joblib.load(MODEL_PATH)
    model = model_bundle["model"]
    feature_names = model_bundle["feature_names"]
    model_name = model_bundle["model_name"]
    logger.info(f"Loaded model: {model_name}")

    # Load processed data
    df = pd.read_csv(PROCESSED_DATA_PATH)
    logger.info(f"Loaded {len(df):,} employee records for prediction")

    # Separate features
    X = df[feature_names]

    # Generate predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    # Build output dataframe
    results = df.copy()
    results["Attrition_Predicted"] = predictions
    results["Attrition_Probability"] = probabilities.round(4)
    results["Risk_Tier"] = results["Attrition_Probability"].apply(assign_risk_tier)

    # Summary statistics
    risk_summary = results["Risk_Tier"].value_counts()
    logger.info(f"\nRisk Tier Distribution:")
    for tier, count in risk_summary.items():
        pct = (count / len(results)) * 100
        logger.info(f"  {tier:<15} {count:>4} employees ({pct:.1f}%)")

    # Accuracy check if ground truth exists
    if TARGET_COLUMN in results.columns:
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(results[TARGET_COLUMN], results["Attrition_Predicted"])
        logger.info(f"\nPrediction accuracy on full dataset: {acc:.4f}")

    # Save predictions
    results.to_csv(PREDICTIONS_PATH, index=False)
    logger.info(f"\nPredictions saved to: {PREDICTIONS_PATH}")

    # Show top high-risk employees
    high_risk = results[results["Risk_Tier"] == "High Risk"].sort_values(
        "Attrition_Probability", ascending=False
    )
    logger.info(f"\nTop 10 highest attrition risk employees:")
    display_cols = ["Attrition_Probability", "Risk_Tier"]
    if "JobRole" in results.columns:
        display_cols = ["JobRole"] + display_cols
    if "Department" in results.columns:
        display_cols = ["Department"] + display_cols
    logger.info(f"\n{high_risk[display_cols].head(10).to_string()}")

    return results


if __name__ == "__main__":
    predict()
    logger.info("Prediction complete")
