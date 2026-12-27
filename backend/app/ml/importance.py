"""Measure validation performance changes after shuffling one original predictor."""
import numpy as np
from sklearn.metrics import accuracy_score, mean_absolute_error

from .training import available_models, validation_split

REPEATS = 5


def explain(frame, target, task, selection):
    classify = task == "classification"
    options = available_models(classify)
    if selection not in options or selection == next(iter(options)):
        raise ValueError("Select a trained model. The baseline ignores all predictors.")
    _, split = validation_split(frame, target, task)
    model = options[selection]
    model.fit(split.train, split.y_train)
    actual = split.y_test
    metric = accuracy_score if classify else mean_absolute_error
    original = model.predict(split.test)
    reference = float(metric(actual, original))
    errors = int(np.count_nonzero(actual != original)) if classify else 0
    # Pair permutations across columns and models to reduce comparison noise.
    rng = np.random.default_rng(42)
    orders = [rng.permutation(len(actual)) for _ in range(REPEATS)]
    rows = []
    for column in split.test_features:
        # Shuffle before encoding so all dummy variables for a category move together.
        values = split.test_features[column].to_numpy()
        shuffled = split.test_features.copy()
        changes = []
        for order in orders:
            shuffled[column] = values[order]
            predicted = model.predict(split.transformer.transform(shuffled))
            score = float(metric(actual, predicted))
            if classify:
                # Use exact counts so cancelling gains and losses give zero.
                changes.append(int(np.count_nonzero(actual != predicted)) - errors)
            else:
                changes.append(score - reference)
        with np.errstate(over="raise", invalid="raise"):
            scale = 100 / len(actual) if classify else 1
            mean, spread = float(np.mean(changes)*scale), float(np.std(changes)*scale)
        if not np.isfinite([mean, spread]).all():
            raise ValueError("Rescale extreme values before measuring importance.")
        rows.append({"column": column, "mean": mean, "spread": spread})
    return {"model": selection, "target": split.summary["target"], "task": task,
            "validation_rows": len(actual), "repeats": REPEATS, "reference": reference,
            "features": sorted(rows, key=lambda r: -r["mean"])}
