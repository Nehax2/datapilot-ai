from itertools import combinations

import numpy as np
import pandas as pd


def classify_correlation(value: float) -> str:
    """Classify correlation strength."""

    absolute_value = abs(value)

    if absolute_value >= 0.8:
        return "Very strong"

    elif absolute_value >= 0.6:
        return "Strong"

    elif absolute_value >= 0.4:
        return "Moderate"

    elif absolute_value >= 0.2:
        return "Weak"

    else:
        return "Very weak"


def analyze_correlations(
    df: pd.DataFrame,
    threshold: float = 0.7
) -> dict:
    """Calculate Pearson and Spearman correlations."""

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Correlation threshold must be between 0 and 1."
        )

    numerical_df = df.select_dtypes(
        include="number"
    )

    numerical_df = numerical_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if len(numerical_df.columns) < 2:
        return {
            "message": "At least two numerical columns are required.",
            "numerical_columns": list(map(str, numerical_df.columns)),
            "threshold": threshold,
            "total_pairs_analyzed": 0,
            "high_correlation_count": 0,
            "correlations": [],
            "high_correlations": [],
            "skipped_pairs": []
        }

    correlations = []
    high_correlations = []
    skipped_pairs = []

    for col1, col2 in combinations(numerical_df.columns, 2):

        pair = numerical_df[[col1, col2]].dropna()

        if len(pair) < 3:
            skipped_pairs.append({
                "column_1": str(col1),
                "column_2": str(col2),
                "reason": "Insufficient paired observations"
            })
            continue

        if (
            pair[col1].nunique() <= 1
            or pair[col2].nunique() <= 1
        ):
            skipped_pairs.append({
                "column_1": str(col1),
                "column_2": str(col2),
                "reason": "Constant column detected"
            })
            continue

        pearson = float(
            pair[col1].corr(pair[col2])
        )

        ranked_pair = pair.rank(method="average")

        spearman = float(
            ranked_pair[col1].corr(ranked_pair[col2])
        )

        if not (
            np.isfinite(pearson)
            and np.isfinite(spearman)
        ):
            skipped_pairs.append({
                "column_1": str(col1),
                "column_2": str(col2),
                "reason": "Undefined correlation"
            })
            continue

        result = {
            "column_1": str(col1),
            "column_2": str(col2),
            "sample_size": len(pair),

            "pearson": round(pearson, 4),
            "spearman": round(spearman, 4),

            "pearson_strength": classify_correlation(
                pearson
            ),

            "spearman_strength": classify_correlation(
                spearman
            ),

            "pearson_direction": (
                "Positive" if pearson > 0
                else "Negative" if pearson < 0
                else "None"
            ),

            "spearman_direction": (
                "Positive" if spearman > 0
                else "Negative" if spearman < 0
                else "None"
            )
        }

        correlations.append(result)

        if (
            abs(pearson) >= threshold
            or abs(spearman) >= threshold
        ):
            high_correlations.append(result)

    return {
        "numerical_columns": [
            str(col) for col in numerical_df.columns
        ],
        "threshold": threshold,
        "total_pairs_analyzed": len(correlations),
        "high_correlation_count": len(high_correlations),
        "correlations": correlations,
        "high_correlations": high_correlations,
        "skipped_pairs": skipped_pairs
    }
