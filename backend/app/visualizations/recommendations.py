"""Explainable chart suggestions. Work on a bounded set of pairs."""
import re
from itertools import combinations

import numpy as np
import pandas as pd
from pandas.api import types


def looks_like_id(name):
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name)).lower()
    return bool(set(re.findall("[a-z0-9]+", words)) & {"id", "uuid", "identifier"})


def recommend_charts(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("The dataset is empty.")
    if not pd.Index(df.columns.map(str)).is_unique:
        raise ValueError("Use distinct column names.")

    columns, suggestions, numeric = [], [], {}
    for key, series in df.items():
        name = str(key)
        is_number = types.is_numeric_dtype(series) and not types.is_bool_dtype(series)
        values = series.replace([np.inf, -np.inf], np.nan) if is_number else series
        unique = int(values.nunique())
        if not unique:
            role = "empty"
        elif looks_like_id(name):
            role = "possible_identifier"
        elif unique == 1:
            role = "constant"
        elif types.is_datetime64_any_dtype(series):
            role = "datetime"
        elif is_number:
            role = "numeric"
            numeric[name] = values
            suggestions.append({
                "chart": "histogram", "columns": [name],
                "reason": f"Show how the values of {name} are distributed."
            })
        elif unique <= 20:
            role = "categorical"
            suggestions.append({
                "chart": "bar", "columns": [name],
                "reason": f"Compare counts across {unique} categories in {name}."
            })
        else:
            role = "high_cardinality"
        columns.append({"name": name, "role": role, "unique": unique,
                        "missing": int(series.isna().sum())})

    # Limit the pair search to 28 comparisons even for very wide files.
    for left, right in combinations(list(numeric)[:8], 2):
        a, b = numeric[left], numeric[right]
        paired = a.notna() & b.notna()
        size = int(paired.sum())
        if size >= 3 and a[paired].nunique() > 1 and b[paired].nunique() > 1:
            suggestions.append({
                "chart": "scatter", "columns": [left, right],
                "reason": f"Explore the relationship using {size} complete pairs."
            })

    missing = [col["name"] for col in columns if col["missing"]]
    if missing:
        suggestions.append({"chart": "missing_values", "columns": missing,
                            "reason": "Show the number of missing entries by column."})
    return {"columns": columns, "recommendations": suggestions,
            "pair_search_limited": len(numeric) > 8}
