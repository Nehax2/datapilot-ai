import json

import pandas as pd

from backend.app.visualizations.explorer import explore


def distribution(values):
    result = explore(pd.DataFrame({"Study_Hours": values}))
    json.dumps(result, allow_nan=False)
    return next(r for r in result["recommendations"] if r["chart"] == "histogram")


def test_whiskers_and_finite_values():
    spec = distribution([1, 2, 3, 4, 100, None, float("inf")])
    assert spec["valid"] == 5
    assert spec["box"] == dict(minimum=1, maximum=100, q1=2, median=3, q3=4,
                               lower=1, upper=4, outlier_count=1, outliers=[100])


def test_zero_iqr():
    assert distribution([-5, 0, 0, 0, 0, 0, 7])["box"]["outliers"] == [-5, 7]


def test_boundary_included():
    assert distribution([-3, 0, 1, 2, 5])["box"]["outlier_count"] == 0


def test_bounded_markers():
    box = distribution([0] * 1000 + list(range(1, 201)))["box"]
    assert box["outlier_count"] == 200
    assert len(box["outliers"]) == 100
    assert box["outliers"][::99] == [1, 200]


def test_tiny_sample():
    spec = distribution([2, 1, 3])
    assert "box" not in spec and spec["points"] == [1, 2, 3]
