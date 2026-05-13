# tests/test_pipeline.py
# Unit tests for HR Attrition Pipeline

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import (
    encode_target, drop_irrelevant_columns,
    encode_categoricals, engineer_features, handle_missing_values
)
from predict import assign_risk_tier


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Create a minimal sample dataframe for testing."""
    return pd.DataFrame({
        "Age": [35, 28, 45, 32],
        "Attrition": ["Yes", "No", "No", "Yes"],
        "BusinessTravel": ["Travel_Rarely", "Non-Travel", "Travel_Frequently", "Travel_Rarely"],
        "Department": ["Sales", "Research & Development", "HR", "Sales"],
        "DistanceFromHome": [5, 10, 2, 20],
        "EmployeeCount": [1, 1, 1, 1],
        "EmployeeNumber": [101, 102, 103, 104],
        "EducationField": ["Life Sciences", "Medical", "Technical Degree", "Marketing"],
        "EnvironmentSatisfaction": [3, 4, 2, 1],
        "Gender": ["Male", "Female", "Male", "Female"],
        "JobInvolvement": [3, 4, 2, 3],
        "JobRole": ["Sales Executive", "Research Scientist", "HR", "Sales Executive"],
        "JobSatisfaction": [4, 3, 2, 1],
        "MaritalStatus": ["Single", "Married", "Divorced", "Single"],
        "MonthlyIncome": [5000, 8000, 6000, 3000],
        "NumCompaniesWorked": [2, 1, 5, 3],
        "Over18": ["Y", "Y", "Y", "Y"],
        "OverTime": ["Yes", "No", "No", "Yes"],
        "RelationshipSatisfaction": [3, 4, 2, 1],
        "StandardHours": [80, 80, 80, 80],
        "StockOptionLevel": [0, 1, 2, 0],
        "TotalWorkingYears": [10, 5, 20, 7],
        "TrainingTimesLastYear": [2, 3, 1, 2],
        "WorkLifeBalance": [3, 4, 2, 1],
        "YearsAtCompany": [5, 3, 15, 2],
        "YearsInCurrentRole": [3, 2, 8, 1],
        "YearsSinceLastPromotion": [1, 0, 5, 2],
        "YearsWithCurrManager": [2, 2, 7, 1],
    })


# ── Tests ──────────────────────────────────────────────────────────────────

class TestEncodeTarget:
    def test_yes_becomes_1(self, sample_df):
        result = encode_target(sample_df.copy())
        assert result["Attrition"].iloc[0] == 1

    def test_no_becomes_0(self, sample_df):
        result = encode_target(sample_df.copy())
        assert result["Attrition"].iloc[1] == 0

    def test_no_nulls_after_encoding(self, sample_df):
        result = encode_target(sample_df.copy())
        assert result["Attrition"].isnull().sum() == 0


class TestDropIrrelevantColumns:
    def test_drops_employee_count(self, sample_df):
        result = drop_irrelevant_columns(sample_df.copy())
        assert "EmployeeCount" not in result.columns

    def test_drops_employee_number(self, sample_df):
        result = drop_irrelevant_columns(sample_df.copy())
        assert "EmployeeNumber" not in result.columns

    def test_keeps_important_columns(self, sample_df):
        result = drop_irrelevant_columns(sample_df.copy())
        assert "MonthlyIncome" in result.columns
        assert "Age" in result.columns


class TestEngineerFeatures:
    def test_income_per_year_exp_created(self, sample_df):
        result = engineer_features(sample_df.copy())
        assert "IncomePerYearExp" in result.columns

    def test_years_without_promotion_created(self, sample_df):
        result = engineer_features(sample_df.copy())
        assert "YearsWithoutPromotion" in result.columns

    def test_tenure_ratio_between_0_and_1(self, sample_df):
        result = engineer_features(sample_df.copy())
        assert (result["TenureRatio"] >= 0).all()
        assert (result["TenureRatio"] <= 1).all()

    def test_composite_satisfaction_score_in_range(self, sample_df):
        result = engineer_features(sample_df.copy())
        assert "CompositeSatisfactionScore" in result.columns
        assert (result["CompositeSatisfactionScore"] >= 1).all()
        assert (result["CompositeSatisfactionScore"] <= 4).all()


class TestHandleMissingValues:
    def test_no_nulls_after_fill(self, sample_df):
        sample_df.loc[0, "Age"] = np.nan
        sample_df.loc[1, "MonthlyIncome"] = np.nan
        result = handle_missing_values(sample_df.copy())
        assert result["Age"].isnull().sum() == 0
        assert result["MonthlyIncome"].isnull().sum() == 0


class TestAssignRiskTier:
    def test_high_risk_above_threshold(self):
        assert assign_risk_tier(0.75) == "High Risk"

    def test_medium_risk_in_range(self):
        assert assign_risk_tier(0.55) == "Medium Risk"

    def test_low_risk_below_threshold(self):
        assert assign_risk_tier(0.20) == "Low Risk"

    def test_boundary_high_risk(self):
        assert assign_risk_tier(0.70) == "High Risk"

    def test_boundary_medium_risk(self):
        assert assign_risk_tier(0.40) == "Medium Risk"


class TestDataIntegrity:
    def test_no_duplicate_rows(self, sample_df):
        assert sample_df.duplicated().sum() == 0

    def test_age_in_valid_range(self, sample_df):
        assert (sample_df["Age"] > 0).all()
        assert (sample_df["Age"] < 100).all()

    def test_monthly_income_positive(self, sample_df):
        assert (sample_df["MonthlyIncome"] > 0).all()
