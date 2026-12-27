import numpy as np
import pytest

from backend.app.ml import stability
from backend.app.ml.preprocessing import prepare
from backend.tests.test_predictions import client, sample


def test_each_training_row_validated_once_and_holdout_never_used(monkeypatch):
    frame = sample()
    frame.loc[3, "score"] = np.nan
    frame.loc[5:11, "hours"] = np.nan
    outer = prepare(frame, 3, "regression")
    seen = []
    original = stability.prepare_fold

    def inspect(inputs, fit, valid, task):
        assert set(inputs.index) == set(outer.y_train.index)
        assert not set(fit.index).intersection(valid.index)
        assert set(fit.index).union(valid.index) == set(inputs.index)
        seen.extend(valid.index)
        split = original(inputs, fit, valid, task)
        pipeline = split.transformer.named_transformers_["numbers"]
        median = pipeline.named_steps["fill"].statistics_[0]
        assert median == pytest.approx(frame.loc[fit.index, "hours"].median())
        return split

    monkeypatch.setattr(stability, "prepare_fold", inspect)
    result = stability.cross_validate(frame, 3, "regression")
    assert sorted(seen) == sorted(outer.y_train.index)
    assert len(outer.y_test) == result["reserved_rows"]
    assert len(result["models"]) == 5
    for row in result["models"]:
        assert len(row["folds"]) == 5
        assert row["mean"] == pytest.approx(np.mean(row["folds"], axis=0))
        assert row["spread"] == pytest.approx(np.std(np.array(row["folds"])[:, 0]))
        assert row["wins"] == sum(a[0] < b[0] for a, b in zip(row["folds"], result["models"][0]["folds"]))


def test_stratification_and_repeatability():
    frame = sample()
    frame["score"] = ["yes", "no", "no"] * 60
    result = stability.cross_validate(frame, 3, "classification")
    assert result == stability.cross_validate(frame, 3, "classification")
    assert result["training_rows"] == sum(result["sizes"]) == 144
    assert result["reserved_rows"] == 36
    baseline = result["models"][0]["folds"]
    assert sorted(round(pair[0]*size) for pair, size in zip(baseline, result["sizes"])) == [19]*4 + [20]
    for row in result["models"]:
        assert row["wins"] == sum(a[0] > b[0] for a, b in zip(row["folds"], baseline))


def test_filters_and_exclusions(monkeypatch):
    original = stability.prepare_fold

    def inspect(inputs, *args):
        assert "group" not in inputs
        return original(inputs, *args)

    monkeypatch.setattr(stability, "prepare_fold", inspect)
    response = client.post("/ml/cross-validate", files={"file": ("x.csv", sample().to_csv(index=False))},
                           data={"task": "regression", "target": 3, "excluded": "[2]", "filters": "[[2,0]]"})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["target"] == "score"
    assert response.json()["training_rows"] == 48


def test_rare_class():
    frame = sample()
    frame["score"] = ["yes"]*5 + ["no"]*175
    with pytest.raises(ValueError, match="every class"):
        stability.cross_validate(frame, 3, "classification")


def test_small_training_set():
    with pytest.raises(ValueError, match="10 training"):
        stability.cross_validate(sample().iloc[:11], 3, "regression")
