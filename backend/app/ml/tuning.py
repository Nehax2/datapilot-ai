"""Bounded configuration search using the stability panel's training folds."""
from .preprocessing import prepare, split_target
from .stability import cross_validate
from .training import candidates, configurations, _score


def tune(frame, target, task, family):
    classify = task == "classification"
    defaults = dict(candidates(classify))
    reference = next(iter(defaults))
    variants = {name: model for group, name, model in configurations(classify) if group == family}
    if not variants:
        raise ValueError("Select one of the four original trained models to tune.")
    current = defaults[family]
    settings = {"Linear regression": "Ordinary least squares", "Logistic regression": "alpha=1"}
    setting = settings.get(family, f"depth={getattr(current, 'max_depth', '')}")
    options = {reference: defaults[reference], family: current, **variants}
    result = cross_validate(frame, target, task, options)
    trials = result["models"][1:]
    # Default is first, so exact ties preserve it.
    winner = (max if classify else min)(trials, key=lambda m: m["mean"][0])
    result.update(family=family, setting=setting, winner=winner["name"], validation=None)
    if winner is not trials[0]:
        _, train, _ = split_target(frame, target, task)
        inner = prepare(frame.loc[train.index], target, task)
        name = winner["name"]
        result["validation"] = _score(name, variants[name], inner, classify)
    return result
