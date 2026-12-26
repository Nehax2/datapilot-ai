from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.preprocessing import prepare

client = TestClient(app)


def sample():
    return pd.DataFrame({"Id": range(100), "feature": np.arange(100, dtype=float),
                         "group": ["a", "b"]*50, "price": np.arange(100)*3.2})


def test_holdout_isolation():
    frame = sample()
    first = prepare(frame, 3, "regression")
    idx = first.y_test.index
    frame.loc[idx, "feature"] = 100000
    frame.loc[idx, "group"] = "new"
    second = prepare(frame, 3, "regression")
    assert second.summary["unseen"] == 20
    assert first.y_train.index.intersection(idx).empty
    np.testing.assert_allclose(first.train.toarray(), second.train.toarray())
    np.testing.assert_allclose(second.test.toarray()[:, 1:], 0)
    assert second.summary["output_features"] == 3


def test_missing_labels_and_inputs():
    frame = sample()
    frame.loc[:9, "price"] = np.nan
    frame.loc[10:19, "feature"] = np.nan
    frame.loc[20:29, "group"] = None
    result = prepare(frame, 3, "regression")
    s = result.summary
    assert s["excluded_rows"] == 10
    assert s["training_imputed"] + s["test_imputed"] == 20
    assert result.train.shape == (72, 3)
    pipeline = result.transformer.named_transformers_["numbers"]
    assert pipeline["fill"].statistics_[0] == frame.loc[result.y_train.index, "feature"].median()
    assert np.isfinite(result.train.toarray()).all()
    assert abs(result.train.toarray()[:, 0].mean()) < 1e-9


def test_exclusions():
    frame = sample().assign(copy=sample().price, fixed=1, empty=np.nan)
    s = prepare(frame, 3, "regression").summary
    assert {x["column"] for x in s["skipped"]} == {"Id", "copy", "fixed", "empty"}
    assert s["numeric"] == ["feature"] and s["categorical"] == ["group"]


def test_stratification():
    result = prepare(sample(), 2, "classification")
    assert result.y_test.value_counts().to_dict() == {"a": 10, "b": 10}
    assert result.y_train.value_counts().to_dict() == {"a": 40, "b": 40}


@pytest.mark.parametrize("target,task", [(-1, "regression"), (4, "regression"),
                                         (0, "regression"), (3, "classification"),
                                         (2, "regression"), (2, "other")])
def test_reject_invalid_target(target, task):
    with pytest.raises(ValueError):
        prepare(sample(), target, task)


def test_rare_class():
    frame = sample()
    frame.loc[0, "group"] = "rare"
    with pytest.raises(ValueError, match="stratified"):
        prepare(frame, 2, "classification")


def test_no_predictors():
    with pytest.raises(ValueError, match="predictors"):
        prepare(sample()[["Id", "price"]], 1, "regression")


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_filtered_upload(ext):
    frame = sample()
    buf = BytesIO()
    if ext == "xlsx":
        frame.to_excel(buf, index=False)
    else:
        frame.to_csv(buf, index=False)
    result = client.post("/ml/preprocess", files={"file": ("test."+ext, buf.getvalue())},
                         data={"filters": "[[2,0]]", "target": 3, "task": "regression"})
    assert result.status_code == 200
    assert result.json()["training_rows"] == 40
    assert result.json()["test_rows"] == 10
    assert result.json()["categorical"] == []
