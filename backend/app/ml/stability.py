"""Compare models on the same validation folds, leaving the final holdout aside."""
from statistics import mean, pstdev

from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold

from .preprocessing import prepare_fold, split_target
from .training import candidates, check_size, score_metrics


FOLDS = 5


def cross_validate(frame, target, task, options=None):
    check_size(frame)
    frame, train, reserved = split_target(frame, target, task)
    classify = task == "classification"
    if len(train) < 2 * FOLDS:
        raise ValueError("Five folds need at least 10 training rows. Include more examples.")
    if classify and train.value_counts().min() < FOLDS:
        raise ValueError("Five folds need at least 5 training rows in every class.")
    splitter = (StratifiedKFold if classify else KFold)(FOLDS, shuffle=True, random_state=42)
    inputs = frame.loc[train.index]
    scores = {}
    sizes = []
    for fold, (fit, valid) in enumerate(splitter.split(inputs, train), 1):
        try:
            split = prepare_fold(inputs, train.iloc[fit], train.iloc[valid], task)
        except ValueError as exc:
            raise ValueError(f"Fold {fold} could not be prepared. {exc}") from exc
        sizes.append(len(valid))
        models = candidates(classify) if options is None else options.items()
        for name, template in models:
            model = clone(template)
            model.fit(split.train, split.y_train)
            predicted = model.predict(split.test)
            metrics = score_metrics(split.y_test, predicted, classify)
            scores.setdefault(name, []).append(metrics)

    baseline = next(iter(scores.values()))
    models = []
    for name, values in scores.items():
        primary, secondary = zip(*values)
        wins = sum(a[0] > b[0] if classify else a[0] < b[0] for a, b in zip(values, baseline))
        models.append({"name": name, "folds": values, "wins": wins,
                       "mean": [mean(primary), mean(secondary)], "spread": pstdev(primary)})
    return {"target": train.name, "task": task, "training_rows": len(train),
            "reserved_rows": len(reserved), "sizes": sizes, "models": models}
