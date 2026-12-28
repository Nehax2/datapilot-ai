import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.questions import ask

client = TestClient(app)


@pytest.fixture
def frame():
    return pd.DataFrame({"Department": ["IT", "CSE", "IT", "CSE", None],
                         "Score": [10, 30, 20, None, 40],
                         "Attendance_Percent": [74, 75, 80, 50, None]})


def test_rank(frame):
    result = ask(frame, "Which department has the highest average score?")
    assert result["rows"] == [["CSE", "30", "1"], ["IT", "15", "2"]]
    assert result["answer"] == "CSE · 30"
    assert ask(frame, "Which Department has the lowest median Score?")["rows"][0][0] == "IT"


def test_rows(frame):
    result = ask(frame, "Show me students with attendance below 75%")
    assert result["matched"] == 2
    assert result["rows"] == [["IT", "10", "74"], ["CSE", "—", "50"]]
    assert ask(frame, "how many rows where score>=20")["answer"] == "3 rows"
    assert ask(frame, "Show rows where Score is missing")["matched"] == 1
    assert ask(frame, "How many students have score above 100?")["answer"] == "0 rows"


@pytest.mark.parametrize("metric,expected", [
    ("average", "25"), ("sum", "100"), ("median", "25"), ("maximum", "40"), ("min", "10")
])
def test_summary(frame, metric, expected):
    assert ask(frame, f"What is the {metric} of Score?")["answer"].endswith("· " + expected)


def test_groups(frame):
    assert ask(frame, "average score by department")["rows"][0][0] == "CSE"
    assert ask(frame, "average score where department is it")["answer"].endswith("· 15")
    assert ask(frame, "Which columns have missing values?")["answer"] == "3 missing cells"
    assert ask(frame, "Show rows where Score > 500")["rows"] == []


def test_ties_and_limit():
    frame = pd.DataFrame({"City": list(range(25)), "Price": [1]*25})
    answer = ask(frame, "Which city has the highest average price?")
    assert "25 groups tied" in answer["answer"]
    assert len(answer["rows"]) == len(ask(frame, "show rows")["rows"]) == 20


@pytest.mark.parametrize("q", ["", "foo"*90, "mean department", "sum invalid", "delete score",
                               "show rows where score < 30 or 1=1", "average score by ",
                               "average score where department above 3", "median score; import os"])
def test_invalid(frame, q):
    with pytest.raises(ValueError):
        ask(frame, q)


def test_ambiguous(frame):
    frame["Attendance_Status"] = "OK"
    with pytest.raises(ValueError, match="Several"):
        ask(frame, "average attendance")
    assert ask(frame, "average attendance percent")["matched"] == 5


def test_nonfinite():
    frame = pd.DataFrame({"Price": [float("inf"), 10, 20]})
    assert ask(frame, "mean price")["answer"].endswith("15")


def test_endpoint_and_dashboard_filter():
    csv = "City,Price\n" + "A,10\nB,20\n"*25
    def request(question, filters):
        return client.post("/visualizations/ask", files={"file": ("data.csv", csv)},
                           data={"question": question, "filters": filters})
    r = request("average price", "[[0,1]]")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert r.json()["scope"] == 25 and r.json()["answer"] == "Average Price · 20"
    assert request("average price", "[[4,0]]").status_code == 400
    assert request("guess tomorrow", "[]").status_code == 400


def test_group_counts(frame):
    data = ask(frame, "How many students are in each department?")
    assert dict(data["rows"]) == {"IT": "2", "CSE": "2"}
    assert dict(ask(frame, "count rows by department where score > 15")["rows"]) == {"CSE": "1", "IT": "1"}
    with pytest.raises(ValueError):
        ask(frame, "show rows where department is IT and score above 5")


def test_large_sum():
    frame = pd.DataFrame({"Sales": [2**62, 2**62]})
    assert ask(frame, "sum of Sales")["answer"].endswith(str(2**63))
