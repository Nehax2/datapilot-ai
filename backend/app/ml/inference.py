"""Input checks and single-row inference shared by DataPilot and offline exports."""
from math import isfinite

import numpy as np
import pandas as pd


def validate_row(fields, inputs):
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

    return row, warnings


def outside_target(value, bounds):
    """Ignore numerical noise near a training boundary without rounding scores."""
    low, high = bounds
    tolerance = 1e-12 * max(abs(low), abs(high))
    return bool(value < low - tolerance or value > high + tolerance)


def predict_row(transformer, model, bounds, row, warnings):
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
    return {"value": float(value), "outside": warnings,
            "outside_target": outside_target(value, bounds)}
