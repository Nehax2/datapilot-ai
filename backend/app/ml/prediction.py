"""Short-lived fitted predictors for the local, single-worker app."""
from math import isfinite
from secrets import token_urlsafe
from threading import Lock, Timer
from time import monotonic

import numpy as np
import pandas as pd

LIMIT = 4
LIFETIME = 1800
_lock = Lock()
_models = {}


def _expire(key):
    with _lock:
        _models.pop(key, None)


def register(frame, split, model, baseline):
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
    key = token_urlsafe(32)
    timer = Timer(LIFETIME, _expire, args=(key,))
    timer.daemon = True
    with _lock:
        while len(_models) >= LIMIT:
            _models.pop(next(iter(_models)))[-1].cancel()
        _models[key] = (monotonic()+LIFETIME, fields, split.transformer, model, timer)
        timer.start()
    config = {"key": key, "fields": fields}
    if columns["task"] == "regression":
        config["target_range"] = [float(split.y_train.min()), float(split.y_train.max())]
    return config


def predict(key, inputs):
    with _lock:
        record = _models.get(key)
    if record is None or record[0] <= monotonic():
        raise LookupError("Model unavailable. The session expired or the server restarted.")
    _, fields, transformer, model, _timer = record
    if not isinstance(inputs, dict) or set(inputs) != {f["name"] for f in fields}:
        raise ValueError("Provide exactly the inputs shown for this model.")
    warnings = []
    row = {}
    for field in fields:
        name = field["name"]
        value = inputs[name]
        if field["kind"] == "number":
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"Enter a finite number for {name}.")
            if not field["min"] <= value <= field["max"]:
                warnings.append(name)
            value = float(value)
        elif value not in field["choices"]:
            raise ValueError(f"Choose a training category for {name}.")
        row[name] = value

    with np.errstate(over="raise", invalid="raise"):
        x = transformer.transform(pd.DataFrame([row]))
        value = model.predict(x)[0]
        if hasattr(model, "classes_"):
            probabilities = model.predict_proba(x)[0]
            if not np.isfinite(probabilities).all():
                raise ValueError("Check the input ranges.")
            return {"value": str(value), "outside": warnings,
                    "probabilities": [{"label": str(c), "probability": float(p)}
                                      for c, p in zip(model.classes_, probabilities)]}
        if not isfinite(value):
            raise ValueError("Check the input ranges.")
        return {"value": float(value), "outside": warnings}
