from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.correlation_insight_service import generate_correlation_insights
from backend.app.services.eda_pipeline import run_eda_pipeline
from backend.app.services.relationship_insight_service import generate_group_insights


client = TestClient(app)


@pytest.mark.parametrize("column", [["Pune", "Mumbai"], [1, 2]])
def test_single_column_summary(column):
    report = run_eda_pipeline(pd.DataFrame({"A": column}))
    correlations = report["correlation_analysis"]
    assert correlations["total_pairs_analyzed"] == 0
    assert correlations["high_correlation_count"] == 0
    assert correlations["threshold"] == 0.7


def test_zero_is_neither_positive_nor_negative():
    df = pd.DataFrame({"x": [-1, 0, 1], "y": [1, 0, 1]})
    insights = generate_correlation_insights(df, correlation_threshold=0)
    assert insights[0]["type"] == "zero_correlation"
    assert not any("negative" in item["message"] for item in insights)


def test_valid_pairs_below_threshold():
    df = pd.DataFrame({"x": [-1, 0, 1], "y": [1, 0, 1]})
    insights = generate_correlation_insights(df)
    assert insights[0]["type"] == "no_high_correlations"


def test_one_group_still_reports_exclusions():
    df = pd.DataFrame({"city": ["Pune", None], "units": [2, 3]})
    insights = generate_group_insights(df, "city", "units")
    assert "1 group in city" in insights[0]["message"]
    assert {item["type"] for item in insights} >= {
        "insufficient_groups", "excluded_observations"
    }


def test_singular_quality_messages():
    report = run_eda_pipeline(pd.DataFrame({"A": [1, 1, None]}))
    text = " ".join(item["message"] for item in report["insights"]["data_quality"])
    assert "1 missing value across 1 column." in text
    assert "1 duplicate row." in text


def test_crosstab_computed_once_with_tie_and_missing_row():
    with patch("pandas.crosstab", wraps=pd.crosstab) as compute:
        response = client.post(
            "/eda/crosstab",
            data={"first_column": "City", "second_column": "Payment"},
            files={"file": ("sales.csv", b"City,Payment\nPune,UPI\nPune,Cash\nPune,\n")},
        )
    assert response.status_code == 200
    compute.assert_called_once()
    result = response.json()["analysis"]
    assert result["excluded_observations"] == 1
    row = result["relationships"][0]
    assert set(row["dominant_categories"]) == {"Cash", "UPI"}
    assert [item["percentage"] for item in row["breakdown"]] == [50, 50]


def test_boolean_category_consistency():
    files = {"file": ("flags.csv", b"active\nTrue\nFalse\n")}
    profile = client.post("/datasets/upload", files=files).json()["profile"]
    analysis = client.post("/eda/analyze", files=files).json()["analysis"]
    assert profile["categorical_columns"] == 1
    assert analysis["dataset_overview"]["categorical_columns"] == 1


def test_pipeline_reuses_correlation_results():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    with patch("backend.app.services.correlation_insight_service.analyze_correlations") as repeat:
        report = run_eda_pipeline(df)
    repeat.assert_not_called()
    assert report["insights"]["correlation"][0]["type"] == "strong_correlation"


@pytest.mark.parametrize("route", ["/datasets/upload", "/datasets/clean", "/eda/analyze"])
def test_invalid_workbook(route):
    response = client.post(
        route, files={"file": ("broken.xlsx", b"invalid workbook")}, data={"config": "{}"}
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unable to read the uploaded dataset."
