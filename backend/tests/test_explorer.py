from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.visualizations.explorer import explore

client = TestClient(app)


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_explorer_student(ext):
    raw = b"Student_ID,Department,Hours,Score\n1001,CSE,2,62\n1002,IT,5,86\n1003,CSE,4,77\n1004,IT,3,\n"
    if ext == "xlsx":
        stream = BytesIO()
        pd.read_csv(BytesIO(raw)).to_excel(stream, index=False)
        raw = stream.getvalue()
    response = client.post("/visualizations/explore", files={"file": ("demo."+ext, raw)})
    assert response.status_code == 200
    bar, hours, scores, scatter, missing = response.json()["recommendations"]
    assert bar["y"] == [2, 2]
    assert sum(hours["y"]) == 4 and sum(scores["y"]) == 3
    assert scatter["x"] == [2, 5, 4] and scatter["y"] == [62, 86, 77]
    assert missing["x"] == ["Score"] and missing["y"] == [1]


def test_scatter_limit():
    result = explore(pd.DataFrame({"a": range(1600), "b": range(1600)}))
    scatter = result["recommendations"][-1]
    assert scatter["valid"] == 1600
    assert len(scatter["x"]) == len(scatter["y"]) == 1500


def test_empty_recommendations():
    assert explore(pd.DataFrame({"A": [1, 1]}))["recommendations"] == []


def test_explorer_page():
    assert "/visualizations/explore" in client.get("/explore").text
    assert client.get("/explore/plotly.js").status_code == 200


def test_wide_explorer():
    with pytest.raises(ValueError, match="100 columns"):
        explore(pd.DataFrame([range(101)]))


def test_dot_values_preserve_repeats_and_exclude_invalid():
    frame = pd.DataFrame({"x": [3, 2, 3, None, float("inf")]})
    spec = explore(frame)["recommendations"][0]
    assert spec["points"] == [2, 3, 3]
    assert sum(spec["y"]) == len(spec["points"])


@pytest.mark.parametrize("size", [20, 21])
def test_dot_threshold(size):
    spec = explore(pd.DataFrame({"x": range(size)}))["recommendations"][0]
    assert ("points" in spec) == (size <= 20)
    assert sum(spec["y"]) == size
