import numpy as np
import pandas as pd
import pytest

from backend.app.ml.preprocessing import prepare
from backend.app.ml.quality import diagnose
from backend.tests.test_preprocessing import client


def data():
    x = np.arange(200)
    return pd.DataFrame({"hours": x, "score": np.random.default_rng(41).normal(size=len(x))})


def check(frame, task="regression"):
    split = prepare(frame, 1, task)
    return {i["code"] for i in diagnose(frame, split)["issues"]}


def test_clean():
    assert not check(data())


def test_target_copy_and_proxy():
    f = data()
    assert check(f.assign(copy=f.score, scaled=-3*f.score)) == {"copy", "leakage"}


def test_pair():
    f = data()
    assert check(f.assign(inverse=300-f.hours)) == {"correlation"}


def test_extensive_missing():
    f = data()
    f.loc[:120, "hours"] = np.nan
    assert check(f) == {"missing"}


def test_duplicates():
    f = data()
    assert check(pd.concat([f,f],ignore_index=True)) == {"duplicates"}


def test_small():
    assert check(data().head(40)) == {"size"}


@pytest.mark.parametrize("ratio,warning", [(160, True), (150, False)])
def test_balance(ratio, warning):
    f = data()
    f["score"] = ["pass"]*ratio + ["fail"]*(200-ratio)
    assert ("imbalance" in check(f, "classification")) == warning


def test_class_proxy():
    f = data()
    f["score"] = ["A", "B"]*100
    f["answer"] = [1, 0]*100
    assert check(f, "classification") == {"leakage"}


def test_holdout_changes():
    f = data()
    a = prepare(f, 1, "regression")
    before = diagnose(f, a)
    f.loc[a.y_test.index, "hours"] = np.nan
    f.loc[a.y_test.index, "score"] = 1e9
    assert diagnose(f, prepare(f, 1, "regression")) == before


def test_preview():
    f = data().assign(Student_ID=range(200), group=["a", "b"]*100)
    r = client.post("/ml/preprocess", files={"file": ("sample.csv", f.to_csv(index=False))},
                    data={"target": 1, "task": "regression", "filters": "[[3,0]]"})
    assert r.status_code == 200, r.text
    q = r.json()["quality"]
    assert q["rows"] == 80
    assert [i["code"] for i in q["issues"]] == ["size","identifier"]
