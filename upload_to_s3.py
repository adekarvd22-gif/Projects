# upload_to_s3.py
# Step 5: Upload pipeline outputs to AWS S3

import boto3
import logging
import sys
import os
from botocore.exceptions import ClientError, NoCredentialsError
from config import (
    PREDICTIONS_PATH, FEATURE_IMPORTANCE_PATH, MODEL_PERFORMANCE_PATH,
    MODEL_PATH, AWS_BUCKET_NAME, AWS_REGION, S3_OUTPUT_PREFIX,
    S3_MODEL_PREFIX, LOG_PATH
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


def get_s3_client():
    """Create and return an S3 client."""
    try:
        s3 = boto3.client("s3", region_name=AWS_REGION)
        # Test credentials
        s3.list_buckets()
        logger.info("AWS credentials validated successfully")
        return s3
    except NoCredentialsError:
        logger.error("AWS credentials not found.")
        logger.error("Run 'aws configure' or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY env vars")
        raise
    except ClientError as e:
        logger.error(f"AWS client error: {e}")
        raise


def upload_file(s3_client, local_path: str, s3_key: str) -> bool:
    """Upload a single file to S3."""
    if not os.path.exists(local_path):
        logger.warning(f"File not found, skipping: {local_path}")
        return False
    try:
        s3_client.upload_file(local_path, AWS_BUCKET_NAME, s3_key)
        file_size = os.path.getsize(local_path) / 1024
        logger.info(f"Uploaded: {os.path.basename(local_path)} → s3://{AWS_BUCKET_NAME}/{s3_key} ({file_size:.1f} KB)")
        return True
    except ClientError as e:
        logger.error(f"Failed to upload {local_path}: {e}")
        return False


def upload_all():
    """Upload all pipeline outputs to S3."""
    logger.info(f"Starting S3 upload to bucket: {AWS_BUCKET_NAME}")

    s3 = get_s3_client()

    # Files to upload: (local_path, s3_key)
    files_to_upload = [
        (PREDICTIONS_PATH,        f"{S3_OUTPUT_PREFIX}attrition_predictions.csv"),
        (FEATURE_IMPORTANCE_PATH, f"{S3_OUTPUT_PREFIX}feature_importance.csv"),
        (MODEL_PERFORMANCE_PATH,  f"{S3_OUTPUT_PREFIX}model_performance.csv"),
        (MODEL_PATH,              f"{S3_MODEL_PREFIX}best_model.pkl"),
    ]

    success_count = 0
    for local_path, s3_key in files_to_upload:
        if upload_file(s3, local_path, s3_key):
            success_count += 1

    logger.info(f"\nUpload complete: {success_count}/{len(files_to_upload)} files uploaded successfully")

    # Generate S3 URLs for reference
    logger.info(f"\nS3 output locations:")
    for _, s3_key in files_to_upload:
        logger.info(f"  s3://{AWS_BUCKET_NAME}/{s3_key}")

    return success_count == len(files_to_upload)


if __name__ == "__main__":
    try:
        upload_all()
    except (NoCredentialsError, Exception) as e:
        logger.warning(f"S3 upload skipped: {e}")
        logger.info("To enable S3 upload, configure AWS credentials with 'aws configure'")
