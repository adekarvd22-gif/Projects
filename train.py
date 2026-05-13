# train.py
# Step 3: Train multiple ML models, evaluate, and save the best one

import pandas as pd
import numpy as np
import logging
import sys
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, classification_report, confusion_matrix
)
from config import (
    PROCESSED_DATA_PATH, MODEL_PATH, FEATURE_IMPORTANCE_PATH,
    MODEL_PERFORMANCE_PATH, TARGET_COLUMN, RANDOM_STATE, TEST_SIZE,
    RANDOM_FOREST_PARAMS, GRADIENT_BOOSTING_PARAMS, LOGISTIC_REGRESSION_PARAMS,
    LOG_PATH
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


def load_processed_data():
    """Load preprocessed data and split into features and target."""
    df = pd.read_csv(PROCESSED_DATA_PATH)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    logger.info(f"Loaded processed data: {X.shape[0]:,} rows, {X.shape[1]} features")
    logger.info(f"Class balance: {y.value_counts().to_dict()}")
    return X, y


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Generate comprehensive evaluation metrics for a model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }

    logger.info(f"\n{'='*50}")
    logger.info(f"Model: {name}")
    logger.info(f"Accuracy:  {metrics['Accuracy']:.4f}")
    logger.info(f"ROC-AUC:   {metrics['ROC_AUC']:.4f}")
    logger.info(f"Precision: {metrics['Precision']:.4f}")
    logger.info(f"Recall:    {metrics['Recall']:.4f}")
    logger.info(f"F1 Score:  {metrics['F1_Score']:.4f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    return metrics


def get_feature_importance(model, feature_names: list, model_name: str) -> pd.DataFrame:
    """Extract and rank feature importances."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return pd.DataFrame()

    df_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
        "Model": model_name
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    logger.info(f"\nTop 10 features ({model_name}):")
    for _, row in df_importance.head(10).iterrows():
        logger.info(f"  {row['Feature']:<40} {row['Importance']:.4f}")

    return df_importance


def train():
    """Train all models and save the best one."""
    X, y = load_processed_data()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    # Define models
    models = {
        "Random Forest": RandomForestClassifier(**RANDOM_FOREST_PARAMS),
        "Gradient Boosting": GradientBoostingClassifier(**GRADIENT_BOOSTING_PARAMS),
        "Logistic Regression": LogisticRegression(**LOGISTIC_REGRESSION_PARAMS),
    }

    all_metrics = []
    all_importances = []
    trained_models = {}

    # Train and evaluate each model
    for name, model in models.items():
        logger.info(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
        logger.info(f"Cross-validation ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Evaluate on test set
        metrics = evaluate_model(name, model, X_test, y_test)
        metrics["CV_ROC_AUC_Mean"] = round(cv_scores.mean(), 4)
        metrics["CV_ROC_AUC_Std"] = round(cv_scores.std(), 4)
        all_metrics.append(metrics)

        # Feature importance
        importance_df = get_feature_importance(model, list(X.columns), name)
        if not importance_df.empty:
            all_importances.append(importance_df)

        trained_models[name] = model

    # Save performance report
    performance_df = pd.DataFrame(all_metrics)
    performance_df.to_csv(MODEL_PERFORMANCE_PATH, index=False)
    logger.info(f"\nModel performance saved to: {MODEL_PERFORMANCE_PATH}")

    # Save feature importances
    if all_importances:
        importance_combined = pd.concat(all_importances, ignore_index=True)
        importance_combined.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
        logger.info(f"Feature importances saved to: {FEATURE_IMPORTANCE_PATH}")

    # Select best model by ROC-AUC
    best_row = performance_df.loc[performance_df["ROC_AUC"].idxmax()]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]

    logger.info(f"\n{'='*50}")
    logger.info(f"BEST MODEL: {best_model_name}")
    logger.info(f"ROC-AUC: {best_row['ROC_AUC']:.4f}")
    logger.info(f"Accuracy: {best_row['Accuracy']:.4f}")

    # Save best model
    joblib.dump({"model": best_model, "feature_names": list(X.columns),
                 "model_name": best_model_name}, MODEL_PATH)
    logger.info(f"Best model saved to: {MODEL_PATH}")

    return best_model, list(X.columns)


if __name__ == "__main__":
    train()
    logger.info("Training complete")
