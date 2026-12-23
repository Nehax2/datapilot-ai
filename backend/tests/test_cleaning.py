import json
from io import BytesIO

import pandas as pd
import pytest

from fastapi.testclient import TestClient

from backend.app.main import app

from backend.app.services.cleaning_service import (
    handle_missing_values,
    remove_duplicates,
    standardize_text
)

from backend.app.services.data_quality_service import (
    assess_data_quality
)

from backend.app.services.outlier_service import (
    detect_outliers_iqr
)

from backend.app.services.recommendation_service import (
    generate_recommendations
)


client = TestClient(app)


SAMPLE_CSV = (
    b"Name,Age,City\n"
    b"Rahul,22,Pune\n"
    b"Priya,24,Mumbai\n"
    b"Aman,,Pune\n"
    b"Rahul,22,Pune\n"
)


CONFIG = {
    "missing_values": [
        {
            "column": "Age",
            "strategy": "mean"
        }
    ],
    "remove_duplicates": True,
    "duplicate_strategy": "first"
}


def get_sample_data():
    return pd.read_csv(BytesIO(SAMPLE_CSV))


def test_data_quality():
    df = get_sample_data()

    result = assess_data_quality(df)

    assert result["missing_values"] == 1
    assert result["duplicate_rows"] == 1
    assert result["quality_score"] == 83.33


def test_mean_imputation():
    df = get_sample_data()

    cleaned = handle_missing_values(
        df, "Age", "mean"
    )

    assert cleaned["Age"].isnull().sum() == 0
    assert cleaned.loc[2, "Age"] == pytest.approx(68 / 3)


def test_median_imputation():
    df = get_sample_data()

    cleaned = handle_missing_values(
        df, "Age", "median"
    )

    assert cleaned.loc[2, "Age"] == 22


def test_mode_imputation():
    df = pd.DataFrame({
        "City": ["Pune", "Mumbai", "Pune", None]
    })

    cleaned = handle_missing_values(
        df, "City", "mode"
    )

    assert cleaned.loc[3, "City"] == "Pune"


def test_constant_imputation():
    df = pd.DataFrame({
        "City": ["Pune", None]
    })

    cleaned = handle_missing_values(
        df, "City", "constant", "Unknown"
    )

    assert cleaned.loc[1, "City"] == "Unknown"


def test_drop_missing_values():
    df = get_sample_data()

    cleaned = handle_missing_values(
        df, "Age", "drop"
    )

    assert len(cleaned) == 3


def test_duplicate_removal():
    df = get_sample_data()

    cleaned = remove_duplicates(df)

    assert len(cleaned) == 3
    assert cleaned.duplicated().sum() == 0


def test_text_standardization():
    df = pd.DataFrame({
        "City": [" PUNE ", "pune", "NEW   DELHI"]
    })

    cleaned = standardize_text(df, "City")

    assert cleaned["City"].tolist() == [
        "Pune",
        "Pune",
        "New Delhi"
    ]


def test_outlier_detection():
    df = pd.DataFrame({
        "Salary": [20000, 25000, 30000, 35000, 500000]
    })

    result = detect_outliers_iqr(df, "Salary")

    assert result["outlier_count"] == 1
    assert result["outlier_values"] == [500000]


def test_recommendations():
    df = get_sample_data()

    result = generate_recommendations(df)

    assert len(result) == 2
    assert result[0]["column"] == "Age"
    assert result[1]["issue"] == "Duplicate rows"


def test_original_data_preserved():
    df = get_sample_data()

    original = df.copy()

    handle_missing_values(df, "Age", "mean")
    remove_duplicates(df)

    pd.testing.assert_frame_equal(df, original)


def test_cleaning_api():
    response = client.post(
        "/datasets/clean",
        files={"file": ("sample.csv", SAMPLE_CSV)},
        data={"config": json.dumps(CONFIG)}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["operations_performed"] == 2
    assert data["quality_after"]["missing_values"] == 0
    assert data["quality_after"]["duplicate_rows"] == 0
    assert data["quality_after"]["quality_score"] == 100


def test_invalid_cleaning_config():
    response = client.post(
        "/datasets/clean",
        files={"file": ("sample.csv", SAMPLE_CSV)},
        data={"config": "invalid json"}
    )

    assert response.status_code == 422


def test_invalid_column():
    config = {
        "missing_values": [
            {
                "column": "InvalidColumn",
                "strategy": "mean"
            }
        ]
    }

    response = client.post(
        "/datasets/clean",
        files={"file": ("sample.csv", SAMPLE_CSV)},
        data={"config": json.dumps(config)}
    )

    assert response.status_code == 400


@pytest.mark.parametrize("file_format", ["csv", "xlsx"])
def test_download(file_format):
    response = client.post(
        "/datasets/clean",
        params={"output_format": file_format},
        files={"file": ("sample.csv", SAMPLE_CSV)},
        data={"config": json.dumps(CONFIG)}
    )

    assert response.status_code == 200

    assert (
        f"datapilot_cleaned.{file_format}"
        in response.headers["content-disposition"]
    )

    buffer = BytesIO(response.content)

    if file_format == "csv":
        df = pd.read_csv(buffer)
    else:
        df = pd.read_excel(buffer)

    assert len(df) == 3
    assert df.isnull().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert df.loc[2, "Age"] == 23