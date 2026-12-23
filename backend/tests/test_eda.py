import json

import pandas as pd
import pytest

from fastapi.testclient import TestClient

from backend.app.main import app

from backend.app.services.eda_service import (
    analyze_numerical_columns
)

from backend.app.services.categorical_service import (
    analyze_categorical_columns
)

from backend.app.services.correlation_service import (
    analyze_correlations
)

from backend.app.services.distribution_service import (
    analyze_distributions
)

from backend.app.services.relationship_service import (
    analyze_group_relationship
)

from backend.app.services.crosstab_service import (
    analyze_crosstab
)

from backend.app.services.eda_pipeline import (
    run_eda_pipeline
)


client = TestClient(app)


@pytest.fixture
def sample_df():
    """Create a reusable sample dataset."""

    return pd.DataFrame({
        "Age": [20, 22, 24, 26, 28, 30],

        "Salary": [
            20000, 30000, 40000,
            50000, 60000, 70000
        ],

        "Department": [
            "IT", "HR", "IT",
            "HR", "Finance", "Finance"
        ],

        "City": [
            "Pune", "Mumbai", "Pune",
            "Delhi", "Mumbai", "Pune"
        ],

        "Payment": [
            "UPI", "Cash", "UPI",
            "Card", "Cash", "Card"
        ],

        "Rating": [5, 5, 5, 5, 5, 5]
    })


@pytest.fixture
def sample_csv(sample_df):
    """Convert the sample dataset into CSV bytes."""

    return sample_df.to_csv(index=False).encode("utf-8")


# Numerical analysis tests

def test_numerical_analysis(sample_df):

    result = analyze_numerical_columns(sample_df)

    assert result["Age"]["mean"] == 25
    assert result["Age"]["median"] == 25
    assert result["Age"]["minimum"] == 20
    assert result["Age"]["maximum"] == 30
    assert result["Age"]["range"] == 10


def test_constant_column(sample_df):

    result = analyze_numerical_columns(sample_df)

    assert result["Rating"]["distribution"] == "Constant"
    assert result["Rating"]["variance"] == 0


def test_numerical_column_exclusion(sample_df):

    result = analyze_numerical_columns(sample_df)

    assert "City" not in result
    assert "Department" not in result


# Categorical analysis tests

def test_categorical_analysis(sample_df):

    result = analyze_categorical_columns(sample_df)

    assert result["City"]["unique_count"] == 3
    assert result["City"]["most_frequent"] == ["Pune"]
    assert result["City"]["most_frequent_count"] == 3


def test_high_cardinality():

    df = pd.DataFrame({
        "Customer_ID": [
            f"CUST-{i}" for i in range(100)
        ]
    })

    result = analyze_categorical_columns(df)

    assert result["Customer_ID"]["high_cardinality"] is True


def test_rare_categories():

    df = pd.DataFrame({
        "City": ["Pune"] * 98 + ["Delhi"] * 2
    })

    result = analyze_categorical_columns(df)

    assert "Delhi" in result["City"]["rare_categories"]


# Correlation tests

def test_positive_correlation(sample_df):

    result = analyze_correlations(sample_df)

    correlation = result["correlations"][0]

    assert correlation["pearson"] == pytest.approx(1.0)
    assert correlation["spearman"] == pytest.approx(1.0)


def test_negative_correlation():

    df = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [5, 4, 3, 2, 1]
    })

    result = analyze_correlations(df)

    assert result["correlations"][0]["pearson"] == -1.0


def test_constant_column_correlation(sample_df):

    result = analyze_correlations(sample_df)

    assert len(result["skipped_pairs"]) == 2


def test_invalid_correlation_threshold(sample_df):

    with pytest.raises(ValueError):
        analyze_correlations(sample_df, threshold=1.5)


# Distribution tests

def test_distribution_frequency(sample_df):

    result = analyze_distributions(sample_df, bins=3)

    histogram = result["Age"]["histogram"]

    total = sum(
        item["frequency"] for item in histogram
    )

    assert total == 6


def test_distribution_percentiles(sample_df):

    result = analyze_distributions(sample_df)

    assert result["Age"]["percentiles"]["p50"] == 25


def test_invalid_bins(sample_df):

    with pytest.raises(ValueError):
        analyze_distributions(sample_df, bins=0)


# Group analysis tests

def test_group_analysis(sample_df):

    result = analyze_group_relationship(
        sample_df,
        "Department",
        "Salary"
    )

    assert result["total_groups"] == 3

    assert result["highest_average"]["categories"] == [
        "Finance"
    ]

    assert result["highest_average"]["value"] == 65000


def test_invalid_group_column(sample_df):

    with pytest.raises(ValueError):
        analyze_group_relationship(
            sample_df,
            "InvalidColumn",
            "Salary"
        )


# Cross-tabulation tests

def test_crosstab(sample_df):

    result = analyze_crosstab(
        sample_df,
        "City",
        "Payment"
    )

    assert result["valid_observations"] == 6
    assert result["first_column_categories"] == 3
    assert result["second_column_categories"] == 3

    pune = next(
        item for item in result["relationships"]
        if item["category"] == "Pune"
    )

    assert pune["dominant_categories"] == ["UPI"]
    assert pune["dominant_percentage"] == 66.67


def test_crosstab_same_column(sample_df):

    with pytest.raises(ValueError):
        analyze_crosstab(sample_df, "City", "City")


def test_crosstab_numerical_column(sample_df):

    with pytest.raises(ValueError):
        analyze_crosstab(sample_df, "City", "Salary")


# Combined EDA pipeline tests

def test_eda_pipeline(sample_df):

    result = run_eda_pipeline(sample_df)

    assert result["dataset_overview"]["total_rows"] == 6
    assert result["dataset_overview"]["total_columns"] == 6
    assert result["insight_summary"]["total_insights"] > 0


def test_empty_dataset():

    with pytest.raises(ValueError):
        run_eda_pipeline(pd.DataFrame())


def test_json_serialization(sample_df):

    result = run_eda_pipeline(sample_df)

    serialized = json.dumps(result, allow_nan=False)

    assert isinstance(serialized, str)


# API endpoint tests

def test_eda_api(sample_csv):

    response = client.post(
        "/eda/analyze",
        files={"file": ("sample.csv", sample_csv)}
    )

    assert response.status_code == 200

    data = response.json()

    assert "analysis" in data
    assert "insights" in data["analysis"]


def test_group_analysis_api(sample_csv):

    response = client.post(
        "/eda/group-analysis",

        files={
            "file": ("sample.csv", sample_csv)
        },

        data={
            "category_column": "Department",
            "numerical_column": "Salary"
        }
    )

    assert response.status_code == 200

    assert response.json()["analysis"]["total_groups"] == 3


def test_crosstab_api(sample_csv):

    response = client.post(
        "/eda/crosstab",

        files={
            "file": ("sample.csv", sample_csv)
        },

        data={
            "first_column": "City",
            "second_column": "Payment"
        }
    )

    assert response.status_code == 200

    assert response.json()["analysis"]["valid_observations"] == 6


def test_eda_invalid_file():

    response = client.post(
        "/eda/analyze",
        files={"file": ("sample.txt", b"Invalid data")}
    )

    assert response.status_code == 400


def test_eda_invalid_bins(sample_csv):

    response = client.post(
        "/eda/analyze",
        params={"bins": 0},
        files={"file": ("sample.csv", sample_csv)}
    )

    assert response.status_code == 422


def test_eda_invalid_threshold(sample_csv):

    response = client.post(
        "/eda/analyze",
        params={"correlation_threshold": 2},
        files={"file": ("sample.csv", sample_csv)}
    )

    assert response.status_code == 422