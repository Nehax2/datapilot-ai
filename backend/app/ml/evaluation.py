"""Summarize fitting and validation performance. Never consume the final holdout."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                             precision_recall_fscore_support, r2_score)


def diagnostics(classify, fit_y, fit_pred, actual, predicted):
    score = accuracy_score if classify else mean_absolute_error
    fit = float(score(fit_y, fit_pred))
    validation = float(score(actual, predicted))
    if not np.isfinite([fit, validation]).all():
        raise ValueError("Rescale extreme numeric values before evaluation.")
    # Screening heuristics, not significance tests.
    gap = fit - validation if classify else validation - fit
    warning = gap >= 0.10 - 1e-12 if classify else gap > 0.25 * fit and gap > 1e-10
    detail = {"fit": fit, "large_gap": bool(warning)}
    if classify:
        labels = np.unique(fit_y)
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=labels, average=None, zero_division=0)
        detail.update(labels=labels.tolist(),
                      matrix=confusion_matrix(actual, predicted, labels=labels).tolist(),
                      precision=precision.tolist(), recall=recall.tolist(),
                      f1=f1.tolist(), support=support.tolist())
    else:
        r2 = r2_score(actual, predicted, force_finite=False) if np.unique(actual).size > 1 else None
        idx = np.random.default_rng(42).choice(len(actual), min(600, len(actual)), replace=False)
        detail.update(r2=float(r2) if r2 is not None and np.isfinite(r2) else None,
                      actual=np.asarray(actual, dtype=float)[idx].tolist(),
                      predicted=np.asarray(predicted, dtype=float)[idx].tolist())
    return detail
