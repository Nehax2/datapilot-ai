import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.targets import target_profiles
from backend.app.visualizations.recommendations import recommend_charts


def profile(values, name="Result"):
    frame = pd.DataFrame({name: values})
    return target_profiles(frame, recommend_charts(frame)["columns"])[0]


def test_price():
    info = profile([100, 300, None, 401, float("inf")])
    assert info["tasks"] == ["regression"]
    assert (info["valid"], info["excluded"]) == (3, 2)


@pytest.mark.parametrize("values", [[0, 1], [1, 2, 3, 3]])
def test_numeric_labels_allow_override(values):
    assert profile(values)["tasks"] == ["classification", "regression"]


@pytest.mark.parametrize("values", [[True, False, True], ["A", "B", "B", "C"]])
def test_labels(values):
    info = profile(values)
    assert info["tasks"] == ["classification"]
    assert info["smallest"] == 1


@pytest.mark.parametrize("values,name", [([1, 2], "Student_ID"), ([None, None], "Empty"),
                                        (["A", "A"], "Location"),
                                        ([str(i) for i in range(30)], "Text"),
                                        (pd.date_range("2020", periods=5), "Date")])
def test_unavailable(values, name):
    info = profile(values, name)
    assert info["tasks"] == [] and info["reason"]


def test_filtered_target_profiles():
    response = TestClient(app).post("/visualizations/explore", data={"filters": "[[0,0]]"},
                                   files={"file": ("example.csv", b"City,Score\nA,1\nB,2\nA,3\nA,4\n")})
    assert response.status_code == 200
    city, score = response.json()["targets"]
    assert city["tasks"] == [] and score["valid"] == 3
