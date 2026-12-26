import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.preprocessing import prepare
from backend.app.ml.training import finalize, training_slot

client = TestClient(app)


def sample():
    x = np.arange(150)
    return pd.DataFrame({"x": x, "group": ["A", "B", "C"]*50, "value": x*3+7})


def request(**params):
    return client.post("/ml/finalize", files={"file": ("data.csv", sample().to_csv(index=False))},
                       data={"target": 2, "task": "regression", "model": "Linear regression", **params})


def test_final_regression():
    response = request()
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    assert (result["training_rows"], result["test_rows"]) == (120, 30)
    assert result["selected"]["r2"] == pytest.approx(1)
    assert result["selected"]["metrics"][0] < 1e-6
    assert result["baseline"]["metrics"][0] > 0


def test_training_median_and_holdout_only():
    frame = sample()
    split = prepare(frame, 2, "regression")
    frame.loc[split.y_test.index, "value"] = 10000
    result = finalize(frame, 2, "regression", "Median baseline")
    assert result["baseline"] == result["selected"]
    assert result["selected"]["metrics"][0] == 10000-split.y_train.median()
    assert result["selected"]["r2"] is None


@pytest.mark.parametrize("classes", [2, 4])
def test_final_classes(classes):
    frame = sample()
    frame["label"] = np.arange(len(frame)) % classes
    result = finalize(frame, 3, "classification", "Random forest")
    for key in ("baseline", "selected"):
        item = result[key]
        assert item["correct"]/30 == pytest.approx(item["metrics"][0])
        assert 0 <= item["metrics"][1] <= 1


def test_filters():
    assert request(filters="[[1,0]]").json()["test_rows"] == 10


@pytest.mark.parametrize("args", [{"model": "Logistic regression"}, {"model": "unknown"},
                                  {"target": -1}, {"task": "bad"}, {"filters": "[[1,99]]"}])
def test_invalid(args):
    assert request(**args).status_code == 400


def test_busy():
    with training_slot:
        assert request().status_code == 429
