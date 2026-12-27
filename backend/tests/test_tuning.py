import numpy as np
import pytest

from backend.app.ml import stability, tuning
from backend.app.ml.preprocessing import prepare
from backend.app.ml.training import available_models
from backend.tests.test_predictions import client, post, sample


def request(path, model, **options):
    return client.post("/ml/"+path, files={"file": ("scores.csv", sample().to_csv(index=False))},
                       data={"target": 3, "task": "regression", "model": model, **options})


@pytest.mark.parametrize("family", ["Linear regression", "Random forest", "Gradient boosting"])
def test_regression_grid(family):
    result = tuning.tune(sample(), 3, "regression", family)
    baseline, original, *others = result["models"]
    assert baseline["name"] == "Median baseline"
    assert original["name"] == family
    assert len(others) == 3
    best = min([original, *others], key=lambda m: m["mean"][0])
    assert result["winner"] == best["name"]
    for m in others:
        assert m["name"] in available_models(False)
        assert len(m["folds"]) == 5


def test_classification_grid_and_reserved_rows(monkeypatch):
    frame = sample()
    frame["score"] = np.where(frame.hours > 13, "yes", "no")
    outer = prepare(frame, 3, "classification")
    seen = []
    original = stability.prepare_fold

    def inspect(inputs, fit, valid, task):
        assert set(inputs.index) == set(outer.y_train.index)
        assert set(fit.index).isdisjoint(valid.index)
        seen.extend(valid.index)
        return original(inputs, fit, valid, task)

    monkeypatch.setattr(stability, "prepare_fold", inspect)
    result = tuning.tune(frame, 3, "classification", "Logistic regression")
    assert sorted(seen) == sorted(outer.y_train.index)
    assert result["reserved_rows"] == len(outer.y_test)
    best = max(result["models"][1:], key=lambda m: m["mean"][0])
    assert best["name"] == result["winner"]


@pytest.mark.parametrize("name", ["Median baseline", "Logistic regression", "Decision tree (depth=500)"])
def test_invalid_search(name):
    assert request("tune", name).status_code == 400


def test_ties_keep_default(monkeypatch):
    def tied(*args):
        return {"models": [{"name": name, "mean": [1, 1]} for name in args[-1]]}

    monkeypatch.setattr(tuning, "cross_validate", tied)
    result = tuning.tune(sample(), 3, "regression", "Decision tree")
    assert result["winner"] == "Decision tree"
    assert result["validation"] is None


def test_filtered_search():
    response = request("tune", "Decision tree", filters="[[2,0]]", excluded="[2]")
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["training_rows"] == 48 and data["reserved_rows"] == 12
    assert data["target"] == "score"


def test_refit_known_variant_and_predict():
    name = "Decision tree (depth=4)"
    assert available_models(False)[name].max_depth == 4
    assert request("importance", name, excluded="[2]").json()["model"] == name
    data = request("finalize", name, excluded="[2]").json()
    assert data["selected"]["name"] == name
    assert post(data["predictor"]["key"], {"hours": 7}).status_code == 200
    assert request("finalize", "Decision tree (depth=500)").status_code == 400


def test_logistic_strength_compatibility():
    from sklearn.base import BaseEstimator
    from backend.app.ml.training import logistic_setting

    class Modern(BaseEstimator):
        def __init__(self, alpha=1, C="default"):
            self.alpha = alpha
            self.C = C

    class Legacy(BaseEstimator):
        def __init__(self, C=1):
            self.C = C

    for alpha, inverse in [(100, 0.01), (10, 0.1), (0.1, 10)]:
        assert logistic_setting(Modern(), alpha).get_params() == {"alpha": alpha, "C": "default"}
        assert logistic_setting(Legacy(), alpha).C == inverse
        params = available_models(True)[f"Logistic (alpha={alpha})"].get_params()
        if "alpha" in params:
            assert params["alpha"] == alpha
        else:
            assert params["C"] == inverse
