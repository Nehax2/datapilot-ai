import json
from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)
raw = b"Student_ID,Dept,Mode,Score\n1,A,X,10\n2,A,X,20\n3,A,Y,\n4,B,Y,30\n5,,X,40\n"


def upload(choices, ext="csv"):
    data = raw
    if ext == "xlsx":
        target = BytesIO()
        pd.read_csv(BytesIO(raw)).to_excel(target, index=False)
        data = target.getvalue()
    return client.post("/visualizations/explore", files={"file": ("data."+ext, data)},
                       data={"filters": json.dumps(choices)})


def test_options():
    options = upload([]).json()["filter_options"]
    assert [o["name"] for o in options] == ["Dept", "Mode"]
    assert options[0]["values"] == ["A", "B"] and options[0]["missing"]


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_filter_combination(ext):
    report = upload([[1, 0], [2, 0]], ext).json()
    assert report["total_rows"] == 5 and report["rows"] == 2
    assert report["dashboard"]["completeness"] == 100
    assert report["recommendations"][0]["points"] == [10, 20]


def test_recalculated_metrics():
    result = upload([[1, 0]]).json()
    assert result["missing"] == 1 and result["rows"] == 3
    assert result["dashboard"]["completeness"] == pytest.approx(100*11/12)
    assert "33.33%" in result["recommendations"][-1]["insight"]


def test_select_missing():
    assert upload([[1, -1]]).json()["rows"] == 1


def test_empty_intersection():
    result = upload([[1, 1], [2, 0]])
    assert result.status_code == 400 and "No rows" in result.json()["detail"]


@pytest.mark.parametrize("bad", [[[3, 0]], [[1, 99]], [[0, 0]], [[1, 0], [1, 1]],
                                 [[-1, 0]], [[1, True]], [[2, -1]], {}])
def test_invalid_selection(bad):
    assert upload(bad).status_code == 400
