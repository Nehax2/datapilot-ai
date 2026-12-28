import json
import subprocess
import sys
from io import BytesIO
from zipfile import ZipFile

import pytest

from backend.app.ml import prediction
from backend.tests.test_predictions import client, create, post


def download(key):
    return client.post("/ml/export", data={"key": key})


@pytest.mark.parametrize("target,task,model", [
    (3, "regression", "Linear regression"),
    (3, "regression", "Decision tree (depth=4)"),
    (2, "classification", "Random forest"),
])
def test_offline_export(tmp_path, target, task, model):
    config = create(target=target, task=task, model=model)
    key = config["key"]
    response = download(key)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-type"] == "application/zip"
    assert "DataPilot-model.zip" in response.headers["content-disposition"]
    with ZipFile(BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"model.pkl", "metadata.json", "README.txt",
                                         "input.json", "predict.py", "inference.py", "requirements.txt"}
        assert all(key.encode() not in archive.read(n) for n in archive.namelist())
        archive.extractall(tmp_path)
    meta = json.loads((tmp_path / "metadata.json").read_bytes())
    assert meta["fields"] == config["fields"]
    assert meta["task"] == task and meta["model"] == model
    assert meta["training_rows"] == 144
    row = json.loads((tmp_path / "input.json").read_bytes())
    row["hours"] = 100
    (tmp_path / "row.json").write_text(json.dumps(row))
    expected = post(key, row).json()
    prediction._expire(key)
    result = subprocess.run([sys.executable, "predict.py", "--trusted", "row.json"],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    actual = json.loads(result.stdout)
    assert actual["outside"] == ["hours"]
    if task == "classification":
        assert actual == expected
    else:
        assert actual["value"] == pytest.approx(expected["value"])
        assert actual["outside_target"] == expected["outside_target"]


def test_expired_and_unknown():
    key = create()["key"]
    prediction._expire(key)
    for token in (key, "unknown"):
        response = download(token)
        assert response.status_code == 410
        assert response.headers["cache-control"] == "no-store"


def test_trust_and_schema(tmp_path):
    with ZipFile(BytesIO(download(create()["key"]).content)) as archive:
        archive.extractall(tmp_path)
    (tmp_path / "model.pkl").unlink()
    (tmp_path / "input.json").write_text('{"hours":5,"group":"invalid"}')
    for args, message in [([], "Pickle can execute code"), (["--trusted"], "training category")]:
        result = subprocess.run([sys.executable, "predict.py", *args], cwd=tmp_path,
                                capture_output=True, text=True)
        assert result.returncode and message in result.stderr
