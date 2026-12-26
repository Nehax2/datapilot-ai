"""Explain existing holdout scores without fitting, ranking or selecting models."""
from math import isclose


def _change(value, reference):
    if isclose(value, reference, rel_tol=1e-12):
        return 0
    return 1 if value > reference else -1


def _number(value):
    if 0.0001 <= abs(value) < 1e12:
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    return f"{value:,.4g}"


def _points(delta):
    amount = abs(delta) * 100
    if amount < .01:
        return "less than 0.01 percentage points"
    return f"{amount:.2f} percentage points"


def interpret(final):
    cls = final["task"] == "classification"
    model, base = final["selected"], final["baseline"]
    size = final["test_rows"]
    first, second = model["metrics"]
    ref, secondary = base["metrics"]
    same = model["name"] == base["name"]
    a, b = _change(first, ref), _change(second, secondary)
    direction = 1 if cls else -1
    mixed = a*b < 0
    if same:
        headline = "A constant prediction"
    elif mixed:
        headline = "The two metrics favor different predictors"
    elif not a and not b:
        headline = "Both metrics match the baseline"
    else:
        winner = "The model" if (a or b)*direction > 0 else "The baseline"
        score = ("accuracy" if cls else "MAE") if a else ("macro F1" if cls else "RMSE")
        headline = winner + (" leads on both metrics" if a and b else " leads on "+score)

    if cls:
        count = model["correct"]
        diff = count-base["correct"]
        if same:
            summary = f"Predicting the most common training class got {count:,} of {size:,} test rows right."
            detail = "Every other class is missed. Accuracy alone can hide this."
            action = "Check how costly it is to miss each class before using a constant prediction."
        else:
            comparison = (f"{abs(diff):,} {'more' if diff > 0 else 'fewer'} than the baseline"
                          if diff else "the same number as the baseline")
            summary = f"The model got {count:,} of {size:,} test rows right, {comparison}."
            if b:
                summary += f" Macro F1 was {_points(second-secondary)} {'higher' if b > 0 else 'lower'}."
            else:
                summary += " Macro F1 matched the baseline."
            detail = "Macro F1 gives each class equal weight when combining precision and recall."
            if mixed:
                action = "Decide whether total correct predictions or performance across classes matters more. Review the validation confusion matrix for costly mistakes."
            elif a <= 0:
                action = "Inspect the validation confusion matrix for commonly confused classes. Check label quality and look for more informative inputs."
            else:
                action = "Review validation recall for each class. Check whether the missed cases are acceptable for your use."
    else:
        if same:
            summary = f"Using the training median for every row gave an average absolute error of {_number(first)} on {size:,} test rows."
            detail = "The prediction stays the same when inputs change."
            action = "Compare this error with the largest error you can accept. Review validation residuals for a trained model if you need more precise estimates."
        else:
            summary = f"On {size:,} test rows, the average absolute error was {_number(first)}."
            if a:
                amount = _number(abs(first-ref))
                if ref and first <= ref:
                    pct = (ref-first)/ref*100
                    amount += f" ({pct:.2f}%)" if pct >= .01 else ""
                summary += f" That was {amount} {'lower' if a < 0 else 'higher'} than the baseline."
            else:
                summary += " The baseline had the same average absolute error."
            r2 = model["r2"]
            if mixed:
                detail = "RMSE gives large errors more weight, so the choice depends on the cost of a large miss."
                action = "Inspect the largest validation residuals and decide which error measure fits the intended use."
            elif r2 is None:
                detail = "R² is unavailable because the test target has no variation."
                action = "Collect more varied outcomes before drawing conclusions about accuracy."
            elif r2 <= 0:
                detail = "Predicting the test mean would have equal or lower squared error. The test mean is a reference only."
                action = "Review the validation residuals and check whether the inputs contain useful information about the target."
            else:
                detail = f"Squared error was {_number(r2*100)}% lower than using the test mean. Individual errors can still be large."
                action = ("Check whether this average error is acceptable. Review the largest prediction errors on the validation plot."
                          if a < 0 else "Review the validation residuals and look for predictors available when a prediction is needed.")
    return {"headline": headline, "summary": summary, "detail": detail, "action": action,
            "mixed": mixed, "primary_win": not same and a*direction > 0}
