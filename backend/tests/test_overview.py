import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.visualizations.explorer import explore


def test_overview_upload():
    client = TestClient(app)
    data = b"Team,Hours,Score\nA,2,50\nB,3,60\nA,4,70\nA,4,70\nA,,60\n"
    response = client.post("/visualizations/explore", files={"file": ("x.csv", data)})
    report = response.json()
    summary = report["dashboard"]
    assert summary["duplicate_rows"] == 1
    assert round(summary["completeness"], 2) == 93.33
    assert set(summary["groups"]) == {"bar", "histogram", "scatter", "missing_values"}
    for kind, indices in summary["groups"].items():
        assert all(report["recommendations"][i]["chart"] == kind for i in indices)


def test_overview_page_assets():
    client = TestClient(app)
    assert '/explore/overview.js' in client.get('/explore').text
    assert 'startOverview' in client.get('/explore/overview.js').text


def test_no_variation():
    summary = explore(pd.DataFrame({"x": [2, 2]}))["dashboard"]
    assert summary == {"groups": {}, "completeness": 100, "duplicate_rows": 1}


def test_only_missing():
    summary = explore(pd.DataFrame({"x": [None, None]}))["dashboard"]
    assert summary["completeness"] == 0
    assert summary["groups"] == {"missing_values": [0]}


def test_negative_correlation_selected_by_magnitude():
    report = explore(pd.DataFrame({"x": range(40), "y": [0, 1]*20, "z": range(40, 0, -1)}))
    first = report["dashboard"]["groups"]["scatter"][0]
    assert report["recommendations"][first]["columns"] == ["x", "z"]


def test_categories_only():
    summary = explore(pd.DataFrame({"city": ["Pune", "Delhi"]}))["dashboard"]
    assert summary["groups"] == {"bar": [0]}
