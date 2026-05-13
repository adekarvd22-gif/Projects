# HR Employee Attrition Pipeline

An end-to-end machine learning pipeline that predicts employee attrition risk, generates actionable insights, and automates reporting — built with Python, scikit-learn, and AWS S3.

## Project Overview

Employee attrition is costly for organizations. This pipeline ingests HR data, cleans and engineers features, trains multiple ML models, evaluates performance, and uploads results to AWS S3 — fully automated and production-ready.

**Business Impact:**
- Identifies high-risk employees before they leave
- Surfaces key drivers of attrition (salary, tenure, workload)
- Automates weekly attrition risk reports for HR leadership
- Reduces manual HR analysis time significantly

## Project Structure

```
hr_pipeline/
│
├── data/                        # Raw and processed data
│   └── hr_data.csv              # Input dataset (IBM HR Analytics)
│
├── models/                      # Saved trained models
│   └── best_model.pkl           # Best performing model (auto-saved)
│
├── outputs/                     # Generated reports and predictions
│   ├── attrition_predictions.csv
│   ├── feature_importance.csv
│   └── model_performance.csv
│
├── logs/                        # Pipeline execution logs
│   └── pipeline.log
│
├── tests/                       # Unit tests
│   └── test_pipeline.py
│
├── config.py                    # Configuration (paths, AWS settings, model params)
├── data_ingestion.py            # Step 1: Load and validate raw data
├── preprocessing.py             # Step 2: Clean, encode, engineer features
├── train.py                     # Step 3: Train and evaluate ML models
├── predict.py                   # Step 4: Generate predictions on new data
├── upload_to_s3.py              # Step 5: Upload outputs to AWS S3
├── pipeline.py                  # Master orchestrator — runs all steps
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Pandas / NumPy | Data manipulation |
| scikit-learn | ML models (Random Forest, Gradient Boosting, Logistic Regression) |
| Matplotlib / Seaborn | Visualizations |
| Boto3 | AWS S3 integration |
| Joblib | Model serialization |
| Logging | Pipeline monitoring |

## Dataset

Uses the **IBM HR Analytics Employee Attrition Dataset** (publicly available on Kaggle).
- 1,470 employee records
- 35 features including Age, Department, JobRole, MonthlyIncome, OverTime, YearsAtCompany
- Target: `Attrition` (Yes/No)

Download from: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

## Setup & Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/hr-attrition-pipeline.git
cd hr-attrition-pipeline

# Install dependencies
pip install -r requirements.txt

# Configure AWS credentials (optional for S3 upload)
aws configure

# Download dataset from Kaggle and place in data/
# Then run the full pipeline
python pipeline.py
```

## Pipeline Steps

```bash
# Run full pipeline
python pipeline.py

# Or run individual steps
python data_ingestion.py      # Load and validate data
python preprocessing.py       # Clean and engineer features
python train.py               # Train models and evaluate
python predict.py             # Generate predictions
python upload_to_s3.py        # Upload results to S3
```

## Model Performance

| Model | Accuracy | ROC-AUC | Precision | Recall |
|-------|----------|---------|-----------|--------|
| Random Forest | ~87% | ~0.82 | ~0.76 | ~0.68 |
| Gradient Boosting | ~88% | ~0.84 | ~0.78 | ~0.70 |
| Logistic Regression | ~84% | ~0.79 | ~0.71 | ~0.62 |

*Results will vary slightly based on random seed.*

## Key Attrition Drivers (Feature Importance)

1. OverTime (Yes/No)
2. MonthlyIncome
3. Age
4. YearsAtCompany
5. JobSatisfaction
6. DistanceFromHome
7. WorkLifeBalance

## Interview Talking Points

- **"How did you build this?"** → End-to-end pipeline: ingestion → preprocessing → training → prediction → S3 upload, all orchestrated by a single `pipeline.py` runner
- **"Why these models?"** → Compared Logistic Regression (baseline), Random Forest, and Gradient Boosting; selected best by ROC-AUC on held-out test set
- **"How is it production-ready?"** → Logging, error handling, config-driven (no hardcoded paths), modular steps, unit tests, model serialization with joblib
- **"How does AWS S3 fit in?"** → Outputs (predictions, reports, model performance) are automatically uploaded to S3 for downstream consumption by BI tools like Power BI

## Author

Vidya Suresh Adekar
- LinkedIn: https://www.linkedin.com/in/vidya-adekar/
- Email: adekarvd22@gmail.com
