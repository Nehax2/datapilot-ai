import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml import prediction
from backend.app.ml.preprocessing import prepare
from backend.app.ml.training import finalize

client = TestClient(app)


def sample():
    x = np.arange(180)
    return pd.DataFrame({"Id": x, "hours": x % 40, "group": list("abc")*60,
                         "score": (x % 40)*3+7, "constant": 1})


def create(frame=None, **options):
    frame = sample() if frame is None else frame
    r = client.post("/ml/finalize", files={"file": ("data.csv", frame.to_csv(index=False))},
                    data={"target": 3, "task": "regression", "model": "Linear regression", **options})
    assert r.status_code == 200, r.text
    return r.json()["predictor"]


def post(key, inputs):
    return client.post("/ml/predict", data={"key": key, "inputs": json.dumps(inputs)})


def test_numeric_and_range():
    data = create()
    assert [item["name"] for item in data["fields"]] == ["hours", "group"]
    assert data["fields"][1]["choices"] == ["a", "b", "c"]
    for hours in (4, 8, 100):
        r = post(data["key"], {"hours": hours, "group": "a"})
        assert r.headers["cache-control"] == "no-store"
        assert r.json()["value"] == pytest.approx(hours*3+7)
        assert r.json()["outside"] == (["hours"] if hours == 100 else [])


@pytest.mark.parametrize("n", [2, 3])
def test_probabilities(n):
    frame = sample()
    frame["label"] = np.arange(len(frame)) % n
    data = create(frame, target=5, task="classification", model="Random forest")
    row = {f["name"]: f["default"] for f in data["fields"]}
    result = post(data["key"], row).json()
    probs = result["probabilities"]
    assert len(probs) == n
    assert sum(p["probability"] for p in probs) == pytest.approx(1)
    assert max(probs, key=lambda p: p["probability"])["label"] == result["value"]


def test_baselines():
    assert isinstance(create(model="Median baseline")["constant"], float)
    assert create(target=2, task="classification", model="Majority baseline")["constant"] in "abc"


def test_holdout_does_not_affect_fields_or_predictions():
    frame = sample()
    idx = prepare(frame, 3, "regression").y_test.index
    first = create(frame)
    assert first["target_range"] == [7, 124]
    frame.loc[idx, ["hours", "score", "group"]] = [999, 999, "unseen"]
    second = create(frame)
    assert first["fields"] == second["fields"]
    assert first["target_range"] == second["target_range"]
    row = {"hours": 20, "group": "b"}
    assert post(first["key"], row).json() == post(second["key"], row).json()


def test_filtered():
    data = create(filters="[[2,0]]")
    assert [f["name"] for f in data["fields"]] == ["hours"]
    assert post(data["key"], {"hours": 8}).status_code == 200


@pytest.mark.parametrize("row", [{}, [], {"group": "unknown", "hours": 1},
                                 {"group": "a", "hours": True}, {"group": "a", "hours": np.inf},
                                 {"group": "b", "hours": 1, "score": 5}])
def test_bad_row(row):
    assert post(create()["key"], row).status_code == 400


def test_expiry(monkeypatch):
    key = create()["key"]
    monkeypatch.setattr(prediction, "monotonic", lambda: float("inf"))
    assert post(key, {}).status_code == 410


def test_eviction():
    key = create()["key"]
    for _ in range(prediction.LIMIT):
        create()
    assert post(key, {}).status_code == 410
