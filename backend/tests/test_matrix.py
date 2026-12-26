import pandas as pd
import pytest

from backend.app.visualizations.explorer import explore


def scatter(df):
    return next(c for c in explore(df)["recommendations"] if c["chart"] == "scatter")


def test_full_correlation_before_sampling():
    df = pd.DataFrame({"a": range(2000), "b": [i*i for i in range(2000)]})
    spec = scatter(df)
    assert len(spec["x"]) == 1500
    assert spec["pearson"] == round(df.a.corr(df.b), 6)
    assert spec["spearman"] == 1


def test_negative_with_missing_and_ties():
    df = pd.DataFrame({"a": [1, 1, 3, 8, None], "b": [5, 5, 4, 1, 3]})
    spec = scatter(df)
    assert spec["valid"] == 4
    assert spec["spearman"] == pytest.approx(-1)
    assert -1 < spec["pearson"] < 0


def test_identifier_excluded():
    df = pd.DataFrame({"ID": [10, 11, 12], "a": [4, 5, 6], "b": [1, 0, 1]})
    spec = scatter(df)
    assert spec["columns"] == ["a", "b"]
    assert spec["pearson"] == 0
