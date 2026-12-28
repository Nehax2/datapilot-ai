import pandas as pd
import pytest

from backend.app.services.questions import ask
from backend.tests.test_questions import client


@pytest.fixture
def frame():
    return pd.DataFrame({"Department": ["CSE", "IT", "Civil", "Civil", "Civil", "CSE"],
                         "Score": [90, 50, 10, 20, None, 70],
                         "Attendance_Percent": [60, 70, 90, 95, 94, 55],
                         "Mode": ["a", "a", "a", "b", "b", "b"]})


FIRST = "Which department has the highest average score?"


def test_conversation(frame):
    first = ask(frame, FIRST)
    assert first["focus"] == "Department = CSE"
    second = ask(frame, "What about the lowest?", first["context"])
    assert second["focus"] == "Department = Civil"
    third = ask(frame, "How many students are in that department?", second["context"])
    assert third["matched"] == 3 and "2 had a usable Score" in third["note"]
    assert third["condition"] == "Department = Civil"
    rows = ask(frame, "Show those rows", third["context"])
    assert [r[0] for r in rows["rows"]] == ["Civil"] * 3
    assert ask(frame, "How many rows are there?", third["context"])["answer"] == "6 rows"


def test_metric_and_group_changes(frame):
    a = ask(frame, "average score by department")
    b = ask(frame, "What about the median?", a["context"])
    assert b["headers"][1] == "Median Score"
    c = ask(frame, "And the lowest?", b["context"])
    assert c["answer"] == "Civil · 15"
    d = ask(frame, "Break it down by mode", c["context"])
    assert d["headers"] == ["Mode", "Median Score", "Rows"]


def test_condition_retained(frame):
    first = ask(frame, FIRST.rstrip("?") + " where attendance above 65")
    assert ask(frame, "show those rows", first["context"])["matched"] == 1
    low = ask(frame, "lowest", first["context"])
    assert ask(frame, "how many in that group", low["context"])["matched"] == 3
    a = ask(frame, "show students with attendance below 75%")
    b = ask(frame, "how many of them?", a["context"])
    assert b["matched"] == 3
    assert dict(ask(frame, "by department", b["context"])["rows"]) == {"CSE": "2", "IT": "1"}
    assert ask(frame, "mean score", b["context"])["matched"] == 6


def test_ties(frame):
    frame["Score"] = 1
    a = ask(frame, FIRST)
    assert "focus" not in a and "Show those rows" not in a["followups"]
    with pytest.raises(ValueError, match="tied"):
        ask(frame, "show those rows", a["context"])


@pytest.mark.parametrize("q,previous", [
    ("what about the lowest?", ""), ("show those rows", "average score"),
    ("how many in that mode?", FIRST.lower()), ("by mode", "x"*513),
    ("what about the median?", "delete this"), ("lowest", "average score")])
def test_no_guessing(frame, q, previous):
    with pytest.raises(ValueError):
        ask(frame, q, previous)


def test_not_display_label(frame):
    frame["Department"] = ["x"*180 + str(i) for i in range(len(frame))]
    assert ask(frame, "show those rows", ask(frame, FIRST)["context"])["matched"] == 1


def test_endpoint(frame):
    def send(question, previous=""):
        return client.post("/visualizations/ask", files={"file": ("a.csv", frame.to_csv(index=False))},
                           data={"question": question, "previous": previous})
    a = send(FIRST).json()
    b = send("what about the lowest?", a["context"])
    assert b.status_code == 200 and b.json()["focus"] == "Department = Civil"
    assert send("what about the lowest?").status_code == 400
    assert send("show those rows", "x"*513).status_code == 422
