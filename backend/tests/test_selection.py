import pytest

from backend.tests.test_batch import batch
from backend.tests.test_predictions import client, post, sample


def request(route, **options):
    data = {"target": 3, "task": "regression", "model": "Linear regression", **options}
    return client.post("/ml/" + route, data=data,
                       files={"file": ("scores.csv", sample().to_csv(index=False))})


@pytest.mark.parametrize("excluded", ["bad", "null", "{}", "[true]", "[1.0]", "[1,1]",
                                      "[-1]", "[5]", "[3]", "[0,1,2,4]", "[1,2]"])
def test_invalid_or_unusable_selection(excluded):
    assert request("preprocess", excluded=excluded).status_code == 400


def test_default_and_filter_before_exclusion():
    default = request("preprocess").json()
    assert default["manual_exclusions"] == []
    assert default["categorical"] == ["group"]
    result = request("preprocess", filters="[[2,0]]", excluded="[2]").json()
    assert result["target"] == "score"
    assert result["manual_exclusions"] == ["group"]
    assert result["training_rows"] == 48
    assert result["numeric"] == ["hours"]
    assert result["categorical"] == []


def test_all_model_operations_use_selection():
    opts = {"excluded": "[2]"}
    train = request("train", **opts).json()
    assert train["target"] == "score" and train["features"] == 1
    importance = request("importance", **opts).json()
    assert [f["column"] for f in importance["features"]] == ["hours"]
    predictor = request("finalize", **opts).json()["predictor"]
    assert [f["name"] for f in predictor["fields"]] == ["hours"]
    key = predictor["key"]
    value = post(key, {"hours": 8}).json()["value"]
    assert batch(key, "hours\n8").json()["rows"][0][1][0] == pytest.approx(value)


def test_quality_rechecks_remaining_inputs():
    frame = sample()
    frame["minutes"] = frame.hours * 60
    frame["sparse"] = frame.hours.where(frame.hours < 10)
    def findings(excluded):
        result = client.post("/ml/preprocess", data={"target": 3, "task": "regression",
                             "excluded": excluded}, files={"file": ("a.csv", frame.to_csv(index=False))})
        return {issue["title"] for issue in result.json()["quality"]["issues"]}

    expected = {"Closely related predictors", "Frequent missing inputs"}
    assert expected <= findings("[]")
    assert not expected & findings("[5,6]")
