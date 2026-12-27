import json
from math import fsum

import numpy as np
import pytest

from backend.app.ml.contributions import allocate
from backend.tests.test_predictions import client, create, post, sample


def explain(key, inputs):
    return client.post("/ml/predict", data={"key": key, "inputs": json.dumps(inputs), "explain": "true"})


def test_linear_contributions_and_opt_in():
    config = create()
    inputs = {"hours": 9, "group": "b"}
    plain = post(config["key"], inputs).json()
    response = explain(config["key"], inputs)
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    detail = result.pop("explanation")
    assert result == plain
    assert detail["label"] is None
    median = config["fields"][0]["default"]
    assert detail["base"] == pytest.approx(3*median+7)
    assert detail["items"][0]["effect"] == pytest.approx(3*(9-median))
    assert detail["actual"] == plain["value"]


def test_defaults_have_zero_change():
    config = create()
    inputs = {f["name"]: f["default"] for f in config["fields"]}
    info = explain(config["key"], inputs).json()["explanation"]
    assert info["items"] == []
    assert info["base"] == info["actual"]


@pytest.mark.parametrize("classes", [2, 3])
def test_class_probability_uses_fixed_label(classes):
    frame = sample()
    frame["label"] = np.arange(len(frame)) % classes
    config = create(frame, target=5, task="classification", model="Random forest")
    inputs = {f["name"]: f["default"] for f in config["fields"]}
    reference = post(config["key"], inputs).json()
    inputs.update(hours=12, group="c", score=43)
    result = explain(config["key"], inputs).json()
    info = result["explanation"]
    assert info["label"] == result["value"]
    for response, field in [(reference, "base"), (result, "actual")]:
        probability = next(p["probability"] for p in response["probabilities"] if p["label"] == info["label"])
        assert info[field] == pytest.approx(probability)
    assert info["base"] + fsum(i["effect"] for i in info["items"]) == pytest.approx(info["actual"])


@pytest.mark.parametrize("n", [1, 3, 8, 9, 99])
def test_shared_interaction_and_repeatability(n):
    def score(masks):
        return [float(m == (1 << n) - 1) for m in masks]

    base, end, effects, orders = allocate(n, score)
    assert base == 0 and end == 1
    assert fsum(effects) == pytest.approx(1)
    if n <= 8:
        assert effects == pytest.approx([1/n]*n)
        assert orders == 0
    else:
        assert orders == 16
        assert effects == allocate(n, score)[2]


def test_excluded_and_out_of_range():
    key = create(excluded="[2]", model="Decision tree (depth=4)")["key"]
    data = explain(key, {"hours": 100}).json()
    assert data["outside"] == ["hours"]
    assert [i["name"] for i in data["explanation"]["items"]] == ["hours"]
    assert explain(key, {"hours": 1, "group": "a"}).status_code == 400


def test_invalid_or_expired():
    assert explain("gone", {}).status_code == 410
    assert explain(create()["key"], {"group": "z", "hours": 3}).status_code == 400


def test_explanation_failure_keeps_prediction(monkeypatch):
    def fail(*args):
        raise ValueError("Invalid scenario")
    monkeypatch.setattr("backend.app.ml.contributions.explain_row", fail)
    data = explain(create()["key"], {"hours": 8, "group": "a"}).json()
    assert data["value"] == pytest.approx(31)
    assert data["explanation"] is None
