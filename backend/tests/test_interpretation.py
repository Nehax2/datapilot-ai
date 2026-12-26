import pytest

from backend.app.ml.interpretation import interpret
from backend.tests.test_final import request


def scores(metrics, reference, *, counts=None, r2=.354, same=False):
    model = {"name": "Model", "metrics": metrics, "r2": r2}
    baseline = {"name": "Baseline", "metrics": reference}
    if counts:
        model["correct"], baseline["correct"] = counts
    return interpret({"task": "classification" if counts else "regression", "test_rows": 400,
                      "selected": baseline if same else model, "baseline": baseline})


def test_student():
    d = scores([7.868, 9.9572], [9.8984, 12.386])
    assert "20.51%" in d["summary"] and d["primary_win"]
    assert "35.4%" in d["detail"] and "both" in d["headline"]


def test_floors():
    d = scores([.3425, .3244], [.345, .171], counts=(137, 138))
    assert d["mixed"] and not d["primary_win"]
    assert "1 fewer" in d["summary"] and "15.34 percentage points higher" in d["summary"]
    assert "confusion matrix" in d["action"]


def test_reverse_tradeoff():
    d = scores([.6, .3], [.5, .4], counts=(240, 200))
    assert d["mixed"] and d["primary_win"] and "40 more" in d["summary"]


def test_tied_accuracy():
    d = scores([.5, .42], [.5, .4], counts=(200, 200))
    assert "same number" in d["summary"] and "macro F1" in d["headline"]


def test_negative_r2():
    d = scores([243240, 279860], [242650, 279110], r2=-.007)
    assert "test mean" in d["detail"] and "baseline leads" in d["headline"]


def test_undefined_r2():
    d = scores([0, 0], [0, 0], r2=None)
    assert "unavailable" in d["detail"] and "match" in d["headline"]


def test_large_errors():
    d = scores([1, 4], [2, 3])
    assert d["mixed"] and "large errors" in d["detail"]


@pytest.mark.parametrize("counts", [None, (200, 200)])
def test_constant_predictors(counts):
    d = scores([.5, .4], [.5, .4], counts=counts, same=True)
    assert "constant" in d["headline"] and not d["primary_win"]


def test_real_final_response():
    result = request().json()
    assert result["interpretation"]["primary_win"]
    assert "30 test rows" in result["interpretation"]["summary"]
