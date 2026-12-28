"""Short-lived fitted predictors for the local, single-worker app."""
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock, Timer
from time import monotonic

import numpy as np

from .inference import outside_target, predict_row, validate_row

LIMIT = 4
LIFETIME = 1800
_lock = Lock()
_models = {}


def _expire(key):
    with _lock:
        _models.pop(key, None)


@dataclass(frozen=True)
class Predictor:
    fields: list
    transformer: object
    model: object
    bounds: list | None
    target: str
    task: str
    name: str
    training_rows: int


def register(frame, split, model, baseline, model_name):
    if baseline:
        value = model.predict(split.train[:1])[0]
        return {"constant": str(value) if hasattr(model, "classes_") else float(value)}
    fields = []
    columns = split.summary
    if columns["numeric"]:
        medians = split.transformer.named_transformers_["numbers"]["fill"].statistics_
        for name, median in zip(columns["numeric"], medians):
            values = frame.loc[split.y_train.index, name].astype(float)
            values = values[np.isfinite(values)]
            fields.append({"name": name, "kind": "number", "default": float(median),
                           "min": float(values.min()), "max": float(values.max())})
    if columns["categorical"]:
        pipe = split.transformer.named_transformers_["labels"]
        for name, default, choices in zip(columns["categorical"], pipe["fill"].statistics_,
                                          pipe["encode"].categories_):
            fields.append({"name": name, "kind": "category", "default": str(default),
                           "choices": list(map(str, choices))})
    bounds = None
    if columns["task"] == "regression":
        bounds = [float(split.y_train.min()), float(split.y_train.max())]
    predictor = Predictor(fields, split.transformer, model, bounds, columns["target"],
                          columns["task"], model_name, len(split.y_train))
    key = token_urlsafe(32)
    timer = Timer(LIFETIME, _expire, args=(key,))
    timer.daemon = True
    with _lock:
        while len(_models) >= LIMIT:
            _models.pop(next(iter(_models)))[-1].cancel()
        _models[key] = (monotonic()+LIFETIME, predictor, timer)
        timer.start()
    config = {"key": key, "fields": fields}
    if bounds:
        config["target_range"] = bounds
    return config


def get_record(key):
    with _lock:
        record = _models.get(key)
    if record is None or record[0] <= monotonic():
        raise LookupError("Model unavailable. The session expired or the server restarted.")
    return record[1]


def get_predictor(key):
    p = get_record(key)
    return p.fields, p.transformer, p.model, p.bounds


def predict(key, inputs, *, explain=False):
    fields, transformer, model, bounds = get_predictor(key)
    row, warnings = validate_row(fields, inputs)
    with np.errstate(over="raise", invalid="raise"):
        result = predict_row(transformer, model, bounds, row, warnings)
        if explain:
            from .contributions import explain_row
            try:
                result["explanation"] = explain_row(fields, transformer, model, row, result)
            except (ArithmeticError, ValueError):
                result["explanation"] = None
        return result
