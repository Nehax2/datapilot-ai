from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.importance import explain
from backend.app.ml.preprocessing import prepare
from backend.app.ml.training import compare, finalize
from backend.tests.test_predictions import sample

client = TestClient(app)


def snapshot(target, task, model, importance=False):
    frame = sample()
    data = compare(frame, target, task)
    final = finalize(frame, target, task, model)
    final.pop("predictor")
    for m in data["models"]:
        if m["name"] != model:
            m.pop("detail")
    if importance:
        data["importance"] = explain(frame, target, task, model)
    return dict(data, filename="example.csv", filters=["Group = A"], columns=len(frame.columns),
                total=300, rows=len(frame), prep=prepare(frame, target, task).summary,
                final=final)


@pytest.fixture(scope="module")
def regression():
    return snapshot(3, "regression", "Linear regression", True)


def check(data):
    result = client.post("/ml/report", json=data)
    assert result.status_code == 200, result.text[:200]
    assert result.headers["content-type"] == "application/pdf"
    assert result.headers["cache-control"] == "no-store"
    assert "DataPilot-ML-report.pdf" in result.headers["content-disposition"]
    assert result.content.startswith(b"%PDF-")
    assert result.content.count(b"/Type /Page") >= 2
    assert result.content.rstrip().endswith(b"%%EOF")


def test_regression_report_without_refitting(regression, monkeypatch):
    import backend.app.ml.training as training
    monkeypatch.setattr(training, "prepare", lambda *args: pytest.fail("unexpected refit"))
    check(regression)


def test_no_importance(regression):
    check(dict(regression, importance=None))


@pytest.mark.parametrize("model", ["Majority baseline", "Random forest"])
def test_class_report(model):
    check(snapshot(2, "classification", model, model == "Random forest"))


@pytest.mark.parametrize("section,field,value", [
    ("importance", "model", "Random forest"), ("final", "target", "different"),
    ("prep", "test_rows", 0), ("final", "training_rows", 0),
    ("importance", "validation_rows", 5)])
def test_reject_mismatched_snapshots(regression, section, field, value):
    data = deepcopy(regression)
    data[section][field] = value
    assert client.post("/ml/report", json=data).status_code == 400


def test_reject_incomplete():
    assert client.post("/ml/report", json={}).status_code == 400
