"""Describe supervised prediction tasks without fitting a model."""
import numpy as np


def target_profiles(frame, columns):
    profiles = []
    excluded = {
        "empty": "No usable values",
        "constant": "Only one value",
        "possible_identifier": "Possible identifier",
        "datetime": "Date or time",
        "high_cardinality": "Too many text labels",
    }
    for (_, series), column in zip(frame.items(), columns):
        role = column["role"]
        item = {"name": column["name"], "tasks": []}
        profiles.append(item)
        if role in excluded:
            item["reason"] = excluded[role]
            continue
        values = series.dropna()
        numeric = role == "numeric"
        if numeric:
            values = values[np.isfinite(values)]
        n, unique = len(values), values.nunique()
        if unique < 2:
            item["reason"] = "Fewer than two usable values"
            continue
        # Small integer codes can describe either labels or quantities.
        integral = numeric and bool((values % 1 == 0).all())
        if not numeric or unique == 2 or (integral and unique <= 10 and unique < n):
            item["tasks"].append("classification")
        if numeric:
            item["tasks"].append("regression")
        item.update(valid=n, distinct=int(unique), excluded=len(frame)-n)
        if "classification" in item["tasks"]:
            counts = values.value_counts()
            item["smallest"] = int(counts[counts > 0].min())
        if not numeric:
            item["reason"] = "The target contains category labels."
        elif unique == 2:
            item["reason"] = "Two values suggest a binary label."
        elif len(item["tasks"]) == 2:
            item["reason"] = "Repeated whole numbers may be class labels. Choose regression for a quantity."
        else:
            item["reason"] = "The target looks like a numeric measurement."
    return profiles
