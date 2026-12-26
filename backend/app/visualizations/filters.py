"""Stateless category filters using stable positions from the original upload."""
import json

import pandas as pd

from .recommendations import recommend_charts


def filter_options(frame, columns):
    options = []
    for i, column in enumerate(columns):
        if column["role"] != "categorical":
            continue
        values = frame.iloc[:, i].dropna().unique()
        options.append({"column": i, "name": column["name"],
                        "values": list(map(str, values)), "missing": bool(column["missing"])})
    return options


def filter_rows(frame, raw):
    # Each selection is [column index, distinct value index]. -1 selects nulls.
    if len(raw) > 4096 or len(frame.columns) > 100:
        raise ValueError("Filter request is too large.")
    try:
        choices = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid filter request.") from error
    if not isinstance(choices, list) or len(choices) > len(frame.columns):
        raise ValueError("Expected one selection per filtered column.")
    mask = pd.Series(True, index=frame.index)
    seen = set()
    for pair in choices:
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(item) is not int for item in pair)):
            raise ValueError("Invalid filter selection.")
        col, index = pair
        if col in seen or not 0 <= col < len(frame.columns):
            raise ValueError("Invalid or repeated filter column.")
        seen.add(col)
        series = frame.iloc[:, col]
        if recommend_charts(series.to_frame())["columns"][0]["role"] != "categorical":
            raise ValueError("Choose a categorical filter column.")
        values = series.dropna().unique()
        if index == -1 and series.isna().any():
            mask &= series.isna()
        elif 0 <= index < len(values):
            mask &= series.eq(values[index]).fillna(False)
        else:
            raise ValueError("Unknown category.")
    if not mask.any():
        raise ValueError("No rows match that combination. Your previous filters are still active.")
    return frame.loc[mask]
