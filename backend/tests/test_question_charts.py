import json
import pandas as pd
import pytest

from backend.app.services.questions import ask
from backend.tests.test_questions import client


@pytest.fixture
def data():
    return pd.DataFrame({"Department": ["IT","CSE","CSE","Civil","IT","IT"],
                         "Attendance_Percent": [71,70,80,79,None,50],
                         "Score": [50,90,82,None,49,51]})


def test_bars(data):
    result = ask(data, "Show a bar chart of average score by department.")
    assert result["chart"] == {"kind":"bar", "x":["CSE","IT"], "y":[86,50],
                               "xLabel":"Department", "yLabel":"Average Score"}
    result = ask(data, "Plot count rows by Department")
    assert result["chart"]["y"] == [3,2,1]


def test_rank_and_followup(data):
    a = ask(data, "Which department has the lowest average score where attendance below 75%?")
    assert "Visualize this" in a["followups"]
    b = ask(data, "Visualize this.", a["context"])
    assert b["chart"]["y"] == [50.5,90]
    assert b["rows"] == a["rows"] and b["matched"] == 3
    assert b["focus"] == "Department = IT"
    c = ask(data, "show those rows", b["context"])
    assert c["matched"] == 2
    with pytest.raises(ValueError):
        ask(data, "Visualize this", c["context"])


def test_histogram(data):
    a = ask(data, "Plot the distribution of scores.")
    assert sum(a["chart"]["y"]) == 5
    assert len(a["chart"]["edges"]) == len(a["rows"])+1
    data["Score"] = 100
    assert ask(data, "Show a histogram of score")["chart"]["y"] == [6]


def test_scatter(data):
    a = ask(data, "Show the relationship between attendance and score.")
    assert a["chart"]["x"] == [71,70,80,50]
    assert a["chart"]["y"] == [50,90,82,51]
    assert ask(data, "scatter plot of attendance vs score where department is IT")["chart"]["y"] == [50,51]
    data["Score"] = 42
    assert "undefined" in ask(data, "attendance vs score")["note"]


def test_sampling():
    data = pd.DataFrame({"X": range(1800), "Y": range(1800)})
    a = ask(data, "Plot x vs y")
    assert len(a["chart"]["x"]) == 1500
    assert a["chart"]["x"] == a["chart"]["y"]
    assert a["chart"] == ask(data, "Plot x vs y")["chart"]
    assert "1,800" in a["note"]


@pytest.mark.parametrize("q", ["visualize this", "score vs score", "histogram of department",
                               "plot score vs unknown", "bar chart of average score",
                               "scatter plot of score vs attendance where score above 99"])
def test_errors(data,q):
    with pytest.raises(ValueError):
        ask(data,q)


def test_missing(data):
    result = ask(data, "bar chart of missing values")
    assert result["chart"]["y"] == [1,1]


def test_endpoint():
    csv = "Department,Score\n" + "A,20\nB,30\n"*25
    response = client.post("/visualizations/ask", files={"file": ("data.csv",csv)},
                           data={"question":"plot the distribution of scores", "filters":json.dumps([[0,0]])})
    assert response.status_code == 200
    assert sum(response.json()["chart"]["y"]) == 25
