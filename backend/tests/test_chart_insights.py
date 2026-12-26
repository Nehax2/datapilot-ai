import pandas as pd

from backend.app.visualizations.explorer import explore


def insight(kind, **data):
    charts = explore(pd.DataFrame(data))["recommendations"]
    return next(chart["insight"] for chart in charts if chart["chart"] == kind)


def test_category_tie_uses_valid_rows():
    result = insight("bar", mode=["A", "B", None])
    assert "tie" in result and "50.00%" in result


def test_missing_uses_all_rows():
    result = insight("missing_values", A=[None, None, 2, 3], B=[1, 2, None, 4])
    assert "A has" in result and "50.00%" in result


def test_small_distribution():
    assert "Only 3" in insight("histogram", hours=[1, 2, 3])


def test_outlier_direction_and_share():
    result = insight("histogram", hours=[1] * 39 + [100, None])
    assert "right" in result and "unusually high" in result and "2.50%" in result


def test_small_scatter():
    assert "Only 3" in insight("scatter", a=[1, 2, 3], b=[3, 2, 1])


def test_scatter_full_pair_count():
    text = insight("scatter", hours=range(1600), score=range(1600, 0, -1))
    assert "lower" in text and "1,600" in text and "causation" in text


def test_zero_linear_correlation():
    x = list(range(-20, 21))
    assert "little linear" in insight("scatter", x=x, y=[v*v for v in x])
