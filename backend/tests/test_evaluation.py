import numpy as np
import pytest

from backend.app.ml.evaluation import diagnostics


def test_orientation_and_labels():
    d = diagnostics(True, list("abaa"), list("abaa"), list("aabb"), list("abbb"))
    assert d["matrix"] == [[1, 1], [0, 2]]
    assert d["labels"] == ["a", "b"]
    assert d["precision"] == pytest.approx([1, 2/3])
    assert d["recall"] == [.5, 1]
    assert d["f1"] == pytest.approx([2/3, .8])
    assert d["support"] == [2, 2]
    assert d["large_gap"]


def test_unpredicted_class():
    d = diagnostics(True, list("abc"), list("aaa"), list("abc"), list("aaa"))
    assert d["precision"] == pytest.approx([1/3, 0, 0])
    assert d["recall"] == [1, 0, 0]
    assert not d["large_gap"]


def test_regression_details():
    d = diagnostics(False, [1, 2], [2, 3], [1, 3], [3, 1])
    assert d["fit"] == 1 and d["large_gap"] and d["r2"] == -3
    assert sorted(zip(d["actual"], d["predicted"])) == [(1, 3), (3, 1)]


def test_constant_validation():
    assert diagnostics(False, [1, 2], [1, 2], [2, 2], [1, 1])["r2"] is None


def test_display_cap_and_score():
    x = np.arange(1000)
    d = diagnostics(False, x, x, x, x+1)
    assert len(d["actual"]) == 600
    assert np.all(np.subtract(d["predicted"], d["actual"]) == 1)
    assert d["r2"] == pytest.approx(1 - 1/x.var())


@pytest.mark.parametrize("errors,flag", [(9, False), (10, True)])
def test_accuracy_gap(errors, flag):
    fit = ["a", "b"]*50
    assert diagnostics(True, fit, fit, ["a"]*100, ["b"]*errors+["a"]*(100-errors))["large_gap"] is flag
