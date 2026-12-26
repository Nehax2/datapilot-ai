import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.importance import explain
from backend.app.ml.preprocessing import prepare
from backend.app.ml.training import compare, training_slot

client = TestClient(app)


def sample():
    x = np.arange(240)
    return pd.DataFrame({"Id": x, "hours": x % 37, "group": list("abc")*80,
                         "score": 2*(x % 37)+7, "constant": 1})


def request(**kwargs):
    return client.post("/ml/importance", files={"file": ("data.csv", sample().to_csv(index=False))},
                       data={"target": 3, "task": "regression", "model": "Linear regression", **kwargs})


def test_numeric():
    response = request()
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["validation_rows"] == 39
    assert [r["column"] for r in data["features"]] == ["hours", "group"]
    assert data["features"][0]["mean"] > 10
    assert data["features"][1]["mean"] == pytest.approx(0, abs=1e-8)
    assert data["reference"] == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("classes", [2, 3])
def test_categorical(classes):
    frame = sample()
    frame["group"] = np.array(list("abc"))[np.arange(len(frame)) % classes]
    frame["label"] = "label_" + frame.group
    args = (frame, 5, "classification")
    result = explain(*args, "Logistic regression")
    assert result["reference"] == compare(*args)["models"][1]["metrics"][0] == 1
    assert result["features"][0]["column"] == "group"
    assert result["features"][0]["mean"] > 30
    assert sum(r["column"] == "group" for r in result["features"]) == 1


def test_holdout_independence():
    frame = sample()
    holdout = prepare(frame, 3, "regression").y_test.index
    args = (frame, 3, "regression", "Decision tree")
    before = explain(*args)
    frame.loc[holdout, ["hours", "score"]] = 9000
    assert explain(*args) == before


def test_filtered():
    result = request(filters="[[2,0]]").json()
    assert result["validation_rows"] == 13
    assert [row["column"] for row in result["features"]] == ["hours"]


@pytest.mark.parametrize("model", ["Median baseline", "Logistic regression", "unknown"])
def test_invalid(model):
    assert request(model=model).status_code == 400


def test_busy():
    with training_slot:
        assert request().status_code == 429
