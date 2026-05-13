# pipeline.py
# Master orchestrator — runs the full HR Attrition Pipeline end-to-end

import logging
import sys
import os
import time
from datetime import datetime
from config import LOG_PATH, DATA_DIR, MODEL_DIR, OUTPUT_DIR, LOG_DIR

# Ensure all directories exist
for directory in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, LOG_DIR]:
    os.makedirs(directory, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def run_step(step_name: str, step_func, *args, **kwargs):
    """Run a pipeline step with timing and error handling."""
    logger.info(f"\n{'='*60}")
    logger.info(f"STEP: {step_name}")
    logger.info(f"{'='*60}")
    start = time.time()
    try:
        result = step_func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"✓ {step_name} completed in {elapsed:.2f}s")
        return result
    except SystemExit:
        raise
    except Exception as e:
        logger.error(f"✗ {step_name} failed: {e}")
        raise


def main():
    start_time = time.time()
    logger.info(f"\n{'#'*60}")
    logger.info(f"  HR ATTRITION PIPELINE")
    logger.info(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{'#'*60}")

    # Import steps
    from data_ingestion import load_data, validate_schema
    from preprocessing import preprocess
    from train import train
    from predict import predict

    # Step 1: Data Ingestion
    df = run_step("Data Ingestion", load_data)
    run_step("Schema Validation", validate_schema, df)

    # Step 2: Preprocessing
    df_processed = run_step("Preprocessing & Feature Engineering", preprocess, df)

    # Step 3: Model Training
    best_model, feature_names = run_step("Model Training & Evaluation", train)

    # Step 4: Predictions
    predictions = run_step("Generating Predictions", predict)

    # Step 5: S3 Upload (optional — skips gracefully if no AWS credentials)
    try:
        from upload_to_s3 import upload_all
        run_step("S3 Upload", upload_all)
    except Exception as e:
        logger.warning(f"S3 upload skipped (configure AWS credentials to enable): {e}")

    # Pipeline summary
    total_time = time.time() - start_time
    logger.info(f"\n{'#'*60}")
    logger.info(f"  PIPELINE COMPLETE")
    logger.info(f"  Total time: {total_time:.2f}s")
    logger.info(f"  Employees processed: {len(predictions):,}")
    logger.info(f"  High risk flagged: {(predictions['Risk_Tier'] == 'High Risk').sum()}")
    logger.info(f"  Outputs saved to: outputs/")
    logger.info(f"  Model saved to: models/best_model.pkl")
    logger.info(f"  Logs saved to: logs/pipeline.log")
    logger.info(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
