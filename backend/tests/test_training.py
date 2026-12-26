import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.preprocessing import prepare
from backend.app.ml.training import compare, training_slot

client = TestClient(app)


def sample():
    x = np.arange(150)
    return pd.DataFrame({"x": x, "group": ["A", "B", "C"]*50, "value": x*3 + 7})


def request(frame, **params):
    return client.post("/ml/train", files={"file": ("data.csv", frame.to_csv(index=False).encode())},
                       data={"target": 2, "task": "regression", **params})


def test_regression():
    result = request(sample()).json()
    assert (result["fit_rows"], result["validation_rows"], result["reserved_rows"]) == (96, 24, 30)
    baseline, linear, *others = result["models"]
    assert len(others) == 3
    assert baseline["metrics"][0] > 0
    assert linear["metrics"][0] < 1e-6


def test_holdout_never_scores_or_fits():
    frame = sample()
    reserved = prepare(frame, 2, "regression").y_test.index
    first = compare(frame, 2, "regression")
    frame.loc[reserved, "value"] = 100000
    frame.loc[reserved, "group"] = "Unseen"
    assert compare(frame, 2, "regression") == first


@pytest.mark.parametrize("classes", [2, 3])
def test_classification(classes):
    frame = sample()
    frame["result"] = np.arange(len(frame)) % classes
    result = request(frame, target=3, task="classification").json()
    assert len(result["models"]) == 5
    assert result["models"][0]["metrics"][0] == pytest.approx(1/classes)
    assert all(0 <= score <= 1 for model in result["models"] for score in model["metrics"])


def test_filters_and_missing_target():
    frame = sample().astype({"value": float})
    frame.loc[:14, "value"] = np.nan
    result = request(frame, filters="[[1,0]]").json()
    assert result["excluded_rows"] == 5
    assert result["reserved_rows"] == 9


@pytest.mark.parametrize("args", [{"target": -1}, {"task": "unknown"}, {"filters": "[[1,99]]"}])
def test_invalid_inputs(args):
    assert request(sample(), **args).status_code == 400


def test_rare_classes_in_validation():
    frame = sample()
    frame["group"] = ["A"]*148 + ["B"]*2
    assert request(frame, task="classification", target=1).status_code == 400


def test_busy():
    with training_slot:
        assert request(sample()).status_code == 429


def test_size_limit():
    with pytest.raises(ValueError, match="filter"):
        compare(pd.DataFrame({"x": range(25001)}), 0, "regression")
