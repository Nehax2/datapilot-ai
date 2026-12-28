import numpy as np
import pandas as pd
import pytest

from backend.app.services.questions import ask
from backend.tests.test_questions import client


def sample():
    x = np.arange(100)
    return pd.DataFrame({"Student_ID": x, "Hours": x, "Score": 100-x,
                         "Branch": ["A","B"]*50, "Noise": x%3})


def test_overview_and_charts():
    frame = sample()
    a = ask(frame, "What stands out?")
    assert a["context"] == ""
    pair = next(f for f in a["insights"] if f["kind"] == "Relationships")
    assert pair["title"] == "Hours and Score"
    assert "-1.0000" in pair["evidence"] and "100 complete" in pair["evidence"]
    for item in a["insights"]:
        if item["question"]:
            assert ask(frame, item["question"])["chart"]


def test_missing_and_duplicates():
    f = sample()
    f.loc[:4, ["Score", "Noise"]] = np.nan
    f.loc[99] = f.loc[98]
    f["Hours"] = f["Hours"].astype(float)
    f.loc[60,"Hours"] = np.inf
    a = ask(f, "Check data quality")["insights"]
    assert a[0]["title"] == "10 missing cells across 5 rows"
    assert "1 of 100" in a[1]["evidence"]
    assert "1 infinite" in a[-1]["evidence"]


def test_unusual():
    f = sample()
    f.loc[0, "Hours"] = 900
    a = ask(f, "Are there any outliers?")["insights"]
    assert len(a) == 1 and "1 flagged" in a[0]["title"]
    assert "1.00%" in a[0]["evidence"]
    assert ask(f, a[0]["question"])["chart"]["kind"] == "histogram"


def test_small_and_constant():
    f = sample().head(10)
    assert "Too little" in ask(f, "relationships")["insights"][0]["title"]
    assert "No eligible" in ask(f, "outliers")["insights"][0]["title"]
    f["Score"] = 5
    assert "Score" in ask(f, "data quality")["insights"][0]["evidence"]


def test_column_focus_and_limits():
    f = sample()
    a = ask(f, "What is related to Score?")["insights"]
    assert len(a) == 2 and all("Score" in item["title"] for item in a)
    for name in ("Branch", "Student_ID", "unknown"):
        with pytest.raises(ValueError):
            ask(f, "What is related to " + name + "?")
    wide = pd.DataFrame({str(i): range(100) for i in range(12)})
    with pytest.raises(ValueError):
        ask(wide, "What is related to 9?")
    assert len(ask(wide, "strongest relationships")["insights"]) == 3


def test_sparse_pairs_and_zero_iqr():
    f = sample()
    f.loc[:80, "Score"] = np.nan
    assert "Too little" in ask(f,"relationships with score")["insights"][0]["title"]
    sparse = pd.DataFrame({"Value":[0]*99+[1000]})
    assert "No eligible" in ask(sparse,"outliers")["insights"][0]["title"]


@pytest.mark.parametrize("endpoint", ["explore", "ask"])
def test_filter(endpoint):
    f = sample()
    f.loc[f.Branch=="B","Score"] = np.nan
    r = client.post("/visualizations/"+endpoint, files={"file":("data.csv",f.to_csv(index=False))},
                    data={"filters":"[[3,0]]", "question":"key insights"})
    assert r.status_code == 200, r.text
    findings = r.json()["insights"]
    assert "50 complete" in str(findings)
    assert "missing cells across" not in str(findings)
