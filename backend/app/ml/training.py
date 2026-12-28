"""Temporary model comparison on a validation split inside the training set."""
import math
from threading import BoundedSemaphore

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocessing import prepare
from .evaluation import diagnostics
from .prediction import register
from .interpretation import interpret

training_slot = BoundedSemaphore(1)


def candidates(classify):
    tree = DecisionTreeClassifier if classify else DecisionTreeRegressor
    forest = RandomForestClassifier if classify else RandomForestRegressor
    boost = GradientBoostingClassifier if classify else GradientBoostingRegressor
    if classify:
        yield "Majority baseline", DummyClassifier(strategy="most_frequent")
        yield "Logistic regression", LogisticRegression(max_iter=1000, random_state=42)
    else:
        yield "Median baseline", DummyRegressor(strategy="median")
        yield "Linear regression", LinearRegression()
    yield "Decision tree", tree(max_depth=8, min_samples_leaf=3, random_state=42)
    yield "Random forest", forest(n_estimators=60, max_depth=12, min_samples_leaf=2,
                                  random_state=42, n_jobs=1)
    yield "Gradient boosting", boost(n_estimators=50, max_depth=2, random_state=42)


def logistic_setting(model, alpha):
    """Prefer alpha when available, using equivalent inverse strength on older releases."""
    params = {"alpha": alpha} if "alpha" in model.get_params() else {"C": 1 / alpha}
    return clone(model).set_params(**params)


def configurations(classify):
    """Only server-defined settings are accepted, including at final refit."""
    for name, model in candidates(classify):
        if name == "Linear regression":
            for alpha in (0.1, 1, 10):
                yield name, f"Ridge (alpha={alpha})", Ridge(alpha=alpha, solver="lsqr")
        elif name == "Logistic regression":
            for alpha in (100, 10, 0.1):
                yield name, f"Logistic (alpha={alpha})", logistic_setting(model, alpha)
        elif name in ("Decision tree", "Random forest", "Gradient boosting"):
            depths = {"Decision tree": (2, 4, 6), "Random forest": (3, 6, 9),
                      "Gradient boosting": (1, 3, 4)}
            for depth in depths[name]:
                yield name, f"{name} (depth={depth})", clone(model).set_params(max_depth=depth)


def available_models(classify):
    models = dict(candidates(classify))
    models.update((name, model) for _, name, model in configurations(classify))
    return models


def check_size(frame):
    if len(frame) > 25000 or frame.size > 500000:
        raise ValueError("For local training, filter to at most 25,000 rows and 500,000 cells.")


def _outer_split(frame, target, task):
    check_size(frame)
    return prepare(frame, target, task)


def validation_split(frame, target, task):
    outer = _outer_split(frame, target, task)
    # Refit every transformation on the inner fitting rows. Never score the final test set here.
    inner = prepare(frame.loc[outer.y_train.index], target, task)
    return outer, inner


def compare(frame, target, task):
    outer, inner = validation_split(frame, target, task)
    classify = task == "classification"
    results = [_score(name, model, inner, classify) for name, model in candidates(classify)]
    return {"target": outer.summary["target"], "task": task, "models": results,
            "fit_rows": len(inner.y_train), "validation_rows": len(inner.y_test),
            "reserved_rows": len(outer.y_test), "excluded_rows": outer.summary["excluded_rows"],
            "features": inner.summary["output_features"]}


def _score(name, model, split, classify):
    model.fit(split.train, split.y_train)
    predicted = model.predict(split.test)
    actual = split.y_test
    metrics = score_metrics(actual, predicted, classify)
    detail = diagnostics(classify, split.y_train, model.predict(split.train), actual, predicted)
    return {"name": name, "metrics": metrics, "detail": detail}


def score_metrics(actual, predicted, classify):
    if classify:
        metrics = [accuracy_score(actual, predicted),
                   f1_score(actual, predicted, average="macro", zero_division=0)]
    else:
        metrics = [mean_absolute_error(actual, predicted),
                   root_mean_squared_error(actual, predicted)]
    if not all(math.isfinite(v) for v in metrics):
        raise ValueError("Rescale extreme numeric values before training.")
    return list(map(float, metrics))


def finalize(frame, target, task, selection, estimate=False):
    """Refit a fixed choice and the reference baseline on the entire outer training set."""
    classify = task == "classification"
    choices = available_models(classify)
    if selection not in choices:
        raise ValueError("Choose a model available for this prediction task.")
    split = _outer_split(frame, target, task)
    reference = next(iter(choices))

    def test_result(name):
        result = _score(name, choices[name], split, classify)
        detail = result.pop("detail")
        if classify:
            result["correct"] = sum(row[i] for i, row in enumerate(detail["matrix"]))
        else:
            result["r2"] = detail["r2"]
        return result

    interval = None
    if estimate and not classify and selection != reference:
        from .uncertainty import error_range
        interval = error_range(frame, split.y_train, choices[selection])

    baseline = test_result(reference)
    selected = baseline if selection == reference else test_result(selection)
    final = {
        "target": split.summary["target"], "task": task,
        "training_rows": len(split.y_train), "test_rows": len(split.y_test),
        "features": split.summary["output_features"], "baseline": baseline,
        "selected": selected,
        "predictor": register(frame, split, choices[selection], selection == reference, selection),
    }
    if interval is not None:
        final["predictor"]["interval"] = interval
    final["interpretation"] = interpret(final)
    return final
