import pytest
from backend.tests.test_predictions import client, create, post


def batch(key, csv, name="rows.csv"):
    return client.post("/ml/predict/batch", data={"key": key}, files={"file": (name, csv)})


def test_order_and_warnings():
    key = create()["key"]
    r = batch(key, '\ufeffId,group,hours,Prediction\r\n"1,2",a,8,old\r\n2,b,100,old\n3,c,0,old')
    assert r.status_code == 200, r.text
    assert r.headers["cache-control"] == "no-store"
    data = r.json()
    assert data["header"][4] == "DataPilot Prediction"
    assert data["ok"] == 2 and data["warning"] == 1
    assert data["rows"][0][0] == ["1,2", "a", "8", "old"]
    assert data["rows"][0][1][0] == pytest.approx(post(key, {"hours": 8, "group": "a"}).json()["value"])
    assert "hours" in data["rows"][1][1][2]
    assert "target" in data["rows"][1][1][2]


def test_skipped_rows():
    data = batch(create()["key"], "hours,group\n,a\nxyz,b\n2,z\ninf,a\n3,a\nnan,a").json()
    assert data["skipped"] == 5
    assert data["rows"][4][1][0] == pytest.approx(16)
    assert data["rows"][0][1][:2] == ["", "Skipped"]


def test_classifier():
    p = create(target=2, task="classification", model="Random forest")
    fields = p["fields"]
    csv = ",".join(f["name"] for f in fields)+"\n"+",".join(str(f["default"]) for f in fields)
    data = batch(p["key"], csv).json()
    row = data["rows"][0][1]
    single = post(p["key"], {f["name"]: f["default"] for f in fields}).json()
    assert row[0] == single["value"]
    assert row[3:] == pytest.approx([c["probability"] for c in single["probabilities"]])
    assert sum(row[3:]) == pytest.approx(1)


@pytest.mark.parametrize("text", ["hours,group", "hours\n1", "hours,hours,group\n1,2,a",
                                   'hours,group\n"1,a', "hours,group\n1,a,b", b"\xff",
                                   "hours,group\n"+"1,a\n"*5001])
def test_bad_csv(text):
    assert batch(create()["key"], text).status_code == 400


def test_limits():
    assert batch("expired", "a").status_code == 410
    assert batch("expired", "a", "x.xlsx").status_code == 400
    assert batch("expired", b"x"*2097153).status_code == 413


def test_chunks():
    data = batch(create()["key"], "hours,group\n"+"3,b\n"*5000).json()
    assert data["ok"] == 5000
    assert data["rows"][-1][1][0] == pytest.approx(16)


def test_extreme_value_does_not_break_tree_batch():
    key = create(model="Decision tree")["key"]
    data = batch(key, "hours,group\n1e80,a\n2,c").json()
    assert data["skipped"] == 1
    assert data["rows"][1][1][1] == "OK"


def test_prediction_boundaries_across_platforms(monkeypatch):
    from backend.app.ml.prediction import get_predictor, outside_target

    key = create()["key"]
    model = get_predictor(key)[2]
    # Simulate roundoff just beyond both bounds and a real excursion.
    import numpy as np
    values = [6.999999999999787, 124.0000000000002, 124.01]
    monkeypatch.setattr(model, "predict", lambda x: np.array(values[:x.shape[0]]))
    rows = batch(key, "hours,group\n0,c\n39,a\n39,b").json()["rows"]
    assert [scores[1] for _, scores in rows] == ["OK", "OK", "Warning"]
    single = post(key, {"hours": 0, "group": "c"}).json()
    assert single["outside_target"] is False
    assert single["value"] == values[0]
    assert outside_target(-1e-9, [0, 1])
    assert outside_target(3e-18, [0, 2e-18])
