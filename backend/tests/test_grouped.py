import pandas as pd
import pytest

from backend.app.visualizations.chart_insights import scatter_insight
from backend.app.visualizations.explorer import explore


def relationship(frame):
    return next(s for s in explore(frame)["recommendations"] if s["chart"] == "scatter")


@pytest.mark.parametrize("reverse", [True, False])
def test_grouped_full_data(reverse):
    frame = pd.DataFrame({"Floors": [2, 1]*1000, "Price": range(2000)})
    frame.loc[0, "Price"] = None
    spec = relationship(frame.iloc[:, ::-1] if reverse else frame)
    boxes = spec["grouped"]
    assert boxes["key"] == "Floors" and boxes["measure"] == "Price"
    assert [g["level"] for g in boxes["groups"]] == ["1", "2"]
    assert [g["count"] for g in boxes["groups"]] == [1000, 999]
    assert boxes["groups"][0]["median"] == 1000
    assert len(spec["x"]) == 1500 and spec["valid"] == 1999


@pytest.mark.parametrize("x", [range(40), [1]*37+[2]*3, [1, 2]*10])
def test_scatter_fallback(x):
    assert "grouped" not in relationship(pd.DataFrame({"A": x, "B": range(len(x))}))


@pytest.mark.parametrize("r,word", [(0.121, "weak positive"), (-0.2, "weak negative"),
                                    (0.002, "little linear")])
def test_cautious_wording(r, word):
    assert word in scatter_insight(dict(valid=249, pearson=r, columns=["Floors", "Price"]))
