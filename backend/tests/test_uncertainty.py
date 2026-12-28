import numpy as np
import pytest

from backend.app.ml import uncertainty
from backend.app.ml.preprocessing import prepare
from backend.app.ml.training import finalize
from backend.tests.test_predictions import create, sample


def noisy():
    frame = sample()
    frame["score"] += np.arange(len(frame)) % 7
    return frame


def test_interval_optional_and_predictor_unchanged():
    frame = noisy()
    original = create(frame)
    estimated = create(frame, estimate="true")
    assert "interval" not in original
    assert estimated["fields"] == original["fields"]
    assert estimated["interval"]["rows"] == 144
    assert estimated["interval"]["radius"] > 0


def test_holdout_never_enters_folds(monkeypatch):
    frame = noisy()
    outer = prepare(frame, 3, "regression")
    seen = []
    prepare_fold = uncertainty.prepare_fold

    def inspect(inputs, fit, valid, task):
        assert set(inputs.index) == set(outer.y_train.index)
        assert set(fit.index).isdisjoint(valid.index)
        seen.extend(valid.index)
        return prepare_fold(inputs, fit, valid, task)

    monkeypatch.setattr(uncertainty, "prepare_fold", inspect)
    result = create(frame, estimate=True)
    assert sorted(seen) == sorted(outer.y_train.index)
    frame.loc[outer.y_test.index, "score"] = 9999
    assert create(frame, estimate=True)["interval"] == result["interval"]


def test_rank_matches_independent_residual_calculation():
    from sklearn.model_selection import KFold
    from sklearn.linear_model import LinearRegression
    frame = noisy()
    split = prepare(frame, 3, "regression")
    train = split.y_train
    errors = []
    for fit, valid in KFold(5, shuffle=True, random_state=42).split(train):
        fold = uncertainty.prepare_fold(frame.loc[train.index], train.iloc[fit], train.iloc[valid], "regression")
        estimate = LinearRegression().fit(fold.train, fold.y_train).predict(fold.test)
        errors.extend(abs(fold.y_test.to_numpy()-estimate))
    radius = create(frame, estimate=True)["interval"]["radius"]
    assert radius == pytest.approx(sorted(errors)[129])


def test_small_or_perfect_data():
    assert "unavailable" in create(noisy().iloc[:45], estimate=True)["interval"]
    assert "unavailable" in create(sample(), estimate=True)["interval"]


@pytest.mark.parametrize("model", ["Decision tree (depth=4)", "Ridge (alpha=10)"])
def test_tuned_regression(model):
    data = create(noisy(), model=model, estimate=True, excluded="[2]")
    assert data["interval"]["radius"] > 0
    assert data["interval"]["percentile"] == 90


def test_skip_constant_and_classifier():
    assert "interval" not in create(model="Median baseline", estimate=True)
    assert "interval" not in create(target=2, task="classification", model="Decision tree", estimate=True)


def test_failure_keeps_final_metrics(monkeypatch):
    def fail(*args):
        raise ValueError("fold failed")
    monkeypatch.setattr(uncertainty, "prepare_fold", fail)
    result = finalize(noisy(), 3, "regression", "Linear regression", estimate=True)
    assert "unavailable" in result["predictor"]["interval"]
    assert result["selected"]["metrics"][0] > 0
