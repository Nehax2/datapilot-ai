"""Advisory checks on raw outer training rows, before imputation."""
from itertools import combinations

import numpy as np


def diagnose(frame, split, removed=()):
    info = split.summary
    y = split.y_train
    n = len(y)
    raw = frame.loc[y.index].copy()
    raw.columns = raw.columns.map(str)
    raw = raw.replace([np.inf, -np.inf], np.nan)
    classification = info["task"] == "classification"
    issues = []

    def flag(code, title, evidence, impact, action, level="Review"):
        issues.append(dict(code=code, title=title, evidence=evidence,
                           impact=impact, action=action, level=level))

    def examples(items):
        return ", ".join(items[:5]) + (f" and {len(items)-5} more" if len(items) > 5 else "")

    skipped = {s["column"]: s["reason"] for s in info["skipped"]}
    ids = [k for k, reason in skipped.items() if reason == "possible identifier"]
    copies = [k for k, reason in skipped.items() if reason == "matches training target"]
    if copies:
        flag("copy", "Target copies already excluded", examples(copies),
             "These inputs matched the target on every training row. Using them could inflate scores.",
             "Keep them excluded and check for other columns derived from the outcome.", "Excluded")

    numeric = raw[info["numeric"]].astype(float)
    suspects = []
    if classification:
        counts = y.value_counts()
        if counts.max() >= 4*counts.min():
            flag("imbalance", "Uneven class sizes",
                 f"Largest class has {counts.max():,} rows, smallest has {counts.min():,}.",
                 "Accuracy can hide poor performance on smaller classes.",
                 "Compare macro F1 and recall for each class on validation rows.")
        for key in info["categorical"] + info["numeric"]:
            values = raw[key].dropna()
            if len(values) < max(30, .9*n) or not 2 <= values.nunique() <= 20:
                continue
            labels = y.loc[values.index]
            if (labels.nunique() == len(counts) and values.value_counts().min() >= 3
                    and labels.groupby(values).nunique().max() == 1):
                suspects.append(key)
    columns = list(numeric)
    if not classification:
        numeric[info["target"]] = y
    matrix = numeric.corr(min_periods=30)
    if not classification:
        matches = matrix[info["target"]]
        suspects = [f"{k} (r = {matches[k]:.4f})" for k in columns
                    if abs(matches[k]) >= .995 and numeric[k].count() >= .9*n]
    if suspects:
        flag("leakage", "Check for target leakage", examples(suspects),
             ("Each observed input value mapped to a single class." if classification else
              "These inputs have a nearly perfect linear relationship with the target.") +
             " This can be legitimate or a sign that the answer is already in the inputs.",
             "Check when each value becomes available. Remove any outcome-derived inputs before training.", "Priority")

    if n < 100 or (classification and counts.min() < 10):
        flag("size", "Limited training examples",
             f"{n:,} training rows." + (f" Smallest class has {counts.min():,} rows." if classification else ""),
             "A few rows can change the measured performance substantially.",
             "Collect more independent examples, especially for underrepresented groups.")

    missing = raw.drop(columns=[info["target"], *removed]).isna().mean().sort_values(ascending=False)
    gaps = [f"{key} ({rate:.1%})" for key, rate in missing.items() if rate >= .3]
    if gaps:
        flag("missing", "Frequent missing inputs", examples(gaps),
             "Filling many missing values can hide patterns. Entirely empty columns are excluded.",
             "Check how the gaps occurred and whether these fields will be available for new rows.")

    duplicates = int(raw.duplicated().sum())
    if duplicates:
        flag("duplicates", "Repeated records", f"{duplicates:,} extra copies of identical rows, including the target.",
             "Repeated records can give some observations too much influence.",
             "Verify whether these are separate events. Remove accidental copies before splitting.")

    if ids:
        flag("identifier", "Possible identifiers already excluded", examples(ids),
             "IDs can let a model memorize individual records.",
             "If several rows describe the same person or object, keep that group in one split.", "Excluded")

    if len(columns) > 1 and n >= 30:
        pairs = [(abs(matrix.at[a, b]), a, b) for a, b in combinations(columns, 2)
                 if abs(matrix.at[a, b]) >= .95]
        if pairs:
            evidence = [f"{a} and {b} (r = {matrix.at[a, b]:.3f})" for _, a, b in sorted(pairs, reverse=True)]
            flag("correlation", "Closely related predictors", examples(evidence),
                 "Similar inputs can make individual coefficients or feature importance hard to interpret.",
                 "Check for duplicate measurements or unit conversions before deciding whether to keep both.")
    issues.sort(key=lambda item: {"Priority": 0, "Review": 1, "Excluded": 2}[item["level"]])
    return {"rows": n, "issues": issues}
