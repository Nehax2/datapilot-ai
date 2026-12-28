"""Empirical error ranges from out-of-fold predictions on training rows only."""
from math import ceil, isfinite

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold

from .preprocessing import prepare_fold


def error_range(frame, train, estimator):
    """Pool absolute residuals. This is a descriptive estimate, not a coverage guarantee."""
    if len(train) < 50:
        return {"unavailable": "At least 50 training rows are needed for this estimate."}
    inputs = frame.loc[train.index].copy()
    inputs.columns = inputs.columns.map(str)
    errors = []
    try:
        with np.errstate(over="raise", invalid="raise"):
            for fit, valid in KFold(5, shuffle=True, random_state=42).split(inputs):
                fold = prepare_fold(inputs, train.iloc[fit], train.iloc[valid], "regression")
                model = clone(estimator).fit(fold.train, fold.y_train)
                predicted = model.predict(fold.test)
                errors.extend(np.abs(fold.y_test.to_numpy() - predicted).tolist())
    except (ValueError, ArithmeticError):
        return {"unavailable": "At least one fold could not be scored reliably."}
    if not all(map(isfinite, errors)):
        return {"unavailable": "Some prediction errors were outside the numeric range."}
    errors.sort()
    radius = errors[ceil(0.9 * len(errors)) - 1]
    if radius <= 1e-12 * max(1.0, float(train.abs().median())):
        return {"unavailable": "Most fold errors were near zero. A reliable interval width could not be estimated."}
    return {"radius": radius, "rows": len(errors), "percentile": 90, "folds": 5}
