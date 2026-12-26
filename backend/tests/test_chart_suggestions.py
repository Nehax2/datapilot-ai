from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.visualizations.recommendations import recommend_charts

client = TestClient(app)
students = pd.DataFrame({
    "Student_ID": [1001, 1002, 1003, 1004],
    "Department": ["CSE", "IT", "CSE", "IT"],
    "Hours": [2, 5, 4, 3],
    "Score": [62, 86, 77, None],
})


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_student_upload(ext):
    buf = BytesIO()
    if ext == "csv":
        students.to_csv(buf, index=False)
    else:
        students.to_excel(buf, index=False)
    res = client.post("/visualizations/recommend", files={"file": ("students."+ext, buf.getvalue())})
    assert res.status_code == 200
    result = res.json()
    assert result["columns"][0]["role"] == "possible_identifier"
    assert [r["chart"] for r in result["recommendations"]] == [
        "bar", "histogram", "histogram", "scatter", "missing_values"
    ]
    assert result["recommendations"][3]["columns"] == ["Hours", "Score"]


def test_sales():
    df = pd.DataFrame({"OrderID": [11, 12, 13], "Product": ["A","B","A"], "Units": [2,3,2]})
    original = df.copy()
    assert [r["columns"] for r in recommend_charts(df)["recommendations"]] == [["Product"], ["Units"]]
    pd.testing.assert_frame_equal(original, df)


def test_sparse_pairs():
    df = pd.DataFrame({"A":[1, 2, 3, None], "B":[None, 4, 5, 6]})
    assert all(r["chart"] != "scatter" for r in recommend_charts(df)["recommendations"])


def test_constant_and_empty():
    df = pd.DataFrame({"A":[1,1], "B":[None,None]})
    assert [r["role"] for r in recommend_charts(df)["columns"]] == ["constant","empty"]


def test_wide_table():
    result = recommend_charts(pd.DataFrame({str(i):[1,2,3] for i in range(10)}))
    assert result["pair_search_limited"]
    assert sum(r["chart"] == "scatter" for r in result["recommendations"]) == 28


def test_invalid_extension():
    res = client.post("/visualizations/recommend", files={"file": ("a.xml", b"<a/>")})
    assert res.status_code == 400
