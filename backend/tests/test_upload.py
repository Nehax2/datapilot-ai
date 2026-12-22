from io import BytesIO

import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


SAMPLE_CSV = (
    b"Name,Age,Salary\n"
    b"Rahul,24,35000\n"
    b"Priya,26,45000\n"
    b"Aman,,40000\n"
    b"Rahul,24,35000\n"
)


def test_csv_upload():
    response = client.post(
        "/datasets/upload",
        files={"file": ("sample.csv", SAMPLE_CSV, "text/csv")}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["profile"]["total_rows"] == 4
    assert data["profile"]["total_columns"] == 3
    assert data["profile"]["missing_values"] == 1
    assert data["profile"]["duplicate_rows"] == 1


def test_excel_upload():
    df = pd.read_csv(BytesIO(SAMPLE_CSV))

    buffer = BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")

    response = client.post(
        "/datasets/upload",
        files={"file": ("sample.xlsx", buffer.getvalue())}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["profile"]["total_rows"] == 4
    assert data["profile"]["missing_values"] == 1
    assert data["profile"]["duplicate_rows"] == 1


def test_invalid_file_format():
    response = client.post(
        "/datasets/upload",
        files={"file": ("sample.xml", b"<data></data>")}
    )

    assert response.status_code == 400


def test_empty_file():
    response = client.post(
        "/datasets/upload",
        files={"file": ("empty.csv", b"")}
    )

    assert response.status_code == 400


def test_dataset_preview():
    response = client.post(
        "/datasets/upload",
        files={"file": ("sample.csv", SAMPLE_CSV)}
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["preview"]) == 4
    assert data["preview"][0]["Name"] == "Rahul"
    assert data["preview"][2]["Age"] is None


def test_statistics():
    response = client.post(
        "/datasets/upload",
        files={"file": ("sample.csv", SAMPLE_CSV)}
    )

    assert response.status_code == 200

    statistics = response.json()["statistics"]

    assert statistics["Salary"]["mean"] == 38750
    assert statistics["Salary"]["min"] == 35000
    assert statistics["Salary"]["max"] == 45000


def test_column_summary():
    response = client.post(
        "/datasets/upload",
        files={"file": ("sample.csv", SAMPLE_CSV)}
    )

    assert response.status_code == 200

    summary = response.json()["column_summary"]

    assert summary["Age"]["missing_count"] == 1
    assert summary["Age"]["missing_percentage"] == 25
    assert summary["Name"]["unique_values"] == 3


def test_large_file():
    large_file = b"a" * (10 * 1024 * 1024 + 1)

    response = client.post(
        "/datasets/upload",
        files={"file": ("large.csv", large_file)}
    )

    assert response.status_code == 413


def test_missing_file():
    response = client.post("/datasets/upload")

    assert response.status_code == 422