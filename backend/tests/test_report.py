from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)
sample = b"Team,Hours,Score\nA,2,62\nA,5,86\nA,4,77\nA,3,\nB,6,80\n"


def export(raw=sample, ext="csv", **data):
    if ext == "xlsx":
        stream = BytesIO()
        pd.read_csv(BytesIO(raw)).to_excel(stream, index=False)
        raw = stream.getvalue()
    return client.post("/visualizations/report", files={"file": ("input."+ext, raw)}, data=data)


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_filtered_pdf(ext):
    response = export(ext=ext, filters="[[0,0]]", selection='{"histogram":1}')
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "attachment" in response.headers["content-disposition"]
    assert response.headers["cache-control"] == "no-store"
    assert response.content.startswith(b"%PDF-") and response.content.rstrip().endswith(b"%%EOF")


@pytest.mark.parametrize("raw", [b"x\n1\n1\n", b"x\na\nb\n", b"x,y\n,1\n,2\n", sample])
def test_report_available_with_different_chart_groups(raw):
    assert export(raw).status_code == 200


@pytest.mark.parametrize("data", [{"selection": "null"}, {"selection": '{"scatter":0}'},
                                  {"selection": '{"bar":false}'}, {"filters": "[[0,99]]"}])
def test_report_rejects_invalid_settings(data):
    assert export(**data).status_code == 400


def test_report_paginated():
    raw = pd.DataFrame({f"column{i}": range(10) for i in range(50)}).to_csv(index=False)
    result = export(raw.encode())
    assert result.content.count(b"/Type /Page\n") >= 2
