import numpy as np
import pandas as pd

from backend.app.services.eda_service import safe_number


def analyze_group_relationship(
    df: pd.DataFrame,
    category_column: str,
    numerical_column: str
) -> dict:
    """Analyze numerical values across different categories."""

    if category_column not in df.columns:
        raise ValueError(
            f"Column '{category_column}' does not exist."
        )

    if numerical_column not in df.columns:
        raise ValueError(
            f"Column '{numerical_column}' does not exist."
        )

    if category_column == numerical_column:
        raise ValueError(
            "Select two different columns."
        )

    category_series = df[category_column]
    numerical_series = df[numerical_column]

    if (
        pd.api.types.is_numeric_dtype(category_series)
        and not pd.api.types.is_bool_dtype(category_series)
    ):
        raise ValueError(
            "The category column must be categorical."
        )

    if (
        not pd.api.types.is_numeric_dtype(numerical_series)
        or pd.api.types.is_bool_dtype(numerical_series)
    ):
        raise ValueError(
            "The numerical column must contain numbers."
        )

    data = df[
        [category_column, numerical_column]
    ].copy()

    data[numerical_column] = data[numerical_column].replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna()

    if data.empty:
        raise ValueError(
            "No valid observations available for analysis."
        )

    grouped = data.groupby(
        category_column,
        observed=True
    )[numerical_column].agg([
        "count",
        "mean",
        "median",
        "sum",
        "min",
        "max",
        "std"
    ])

    grouped = grouped.sort_values(
        by="mean",
        ascending=False
    )

    group_statistics = []

    for category, row in grouped.head(50).iterrows():

        group_statistics.append({
            "category": str(category),
            "count": int(row["count"]),
            "mean": safe_number(row["mean"]),
            "median": safe_number(row["median"]),
            "total": safe_number(row["sum"]),
            "minimum": safe_number(row["min"]),
            "maximum": safe_number(row["max"]),
            "standard_deviation": safe_number(row["std"])
        })

    highest_mean = grouped["mean"].max()
    lowest_mean = grouped["mean"].min()
    highest_total = grouped["sum"].max()

    highest_average_groups = grouped[
        grouped["mean"] == highest_mean
    ].index

    lowest_average_groups = grouped[
        grouped["mean"] == lowest_mean
    ].index

    highest_total_groups = grouped[
        grouped["sum"] == highest_total
    ].index

    return {
        "category_column": category_column,
        "numerical_column": numerical_column,

        "total_groups": len(grouped),
        "valid_observations": len(data),
        "excluded_observations": len(df) - len(data),

        "highest_average": {
            "categories": [
                str(value)
                for value in highest_average_groups[:50]
            ],
            "value": safe_number(highest_mean)
        },

        "lowest_average": {
            "categories": [
                str(value)
                for value in lowest_average_groups[:50]
            ],
            "value": safe_number(lowest_mean)
        },

        "highest_total": {
            "categories": [
                str(value)
                for value in highest_total_groups[:50]
            ],
            "value": safe_number(highest_total)
        },

        "group_statistics": group_statistics,
        "results_truncated": len(grouped) > 50
    }