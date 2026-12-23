import pandas as pd

from backend.app.services.correlation_service import (
    analyze_correlations
)


def generate_correlation_insights(
    df: pd.DataFrame,
    correlation_threshold: float = 0.7,
    redundancy_threshold: float = 0.95,
    *,
    result: dict | None = None
) -> list:
    """Generate insights from numerical feature relationships."""

    if not (
        0 <= correlation_threshold <= redundancy_threshold <= 1
    ):
        raise ValueError(
            "Thresholds must satisfy "
            "0 <= correlation_threshold <= "
            "redundancy_threshold <= 1."
        )

    insights = []

    results = result if result is not None else analyze_correlations(
        df,
        threshold=correlation_threshold
    )

    correlations = results.get("correlations", [])

    if not correlations:

        insights.append({
            "type": "insufficient_correlation_data",
            "severity": "info",
            "message": (
                "No suitable numerical feature pairs "
                "were available for correlation analysis."
            )
        })

        return insights

    if not results["high_correlations"]:
        return [{
            "type": "no_high_correlations",
            "severity": "info",
            "message": "No pair met the selected correlation threshold."
        }]

    for relationship in results["high_correlations"]:

        col1 = relationship["column_1"]
        col2 = relationship["column_2"]

        pearson = relationship["pearson"]
        spearman = relationship["spearman"]

        sample_size = relationship["sample_size"]

        # Strong linear relationship
        if pearson != 0 and abs(pearson) >= correlation_threshold:

            direction = (
                "positive" if pearson > 0 else "negative"
            )

            strength = relationship[
                "pearson_strength"
            ].lower()

            insights.append({
                "type": "strong_correlation" if abs(pearson) >= 0.6 else "linear_correlation",
                "columns": [col1, col2],
                "severity": "info",
                "pearson": pearson,
                "sample_size": sample_size,
                "message": (
                    f"{col1} and {col2} exhibit a "
                    f"{strength} {direction} linear "
                    f"correlation of {pearson:.4f}."
                )
            })

        # Potential feature redundancy
        if pearson != 0 and abs(pearson) >= redundancy_threshold:

            insights.append({
                "type": "potential_feature_redundancy",
                "columns": [col1, col2],
                "severity": "warning",
                "pearson": pearson,
                "message": (
                    f"{col1} and {col2} may contain "
                    f"redundant information. If both are "
                    f"predictors, review them for potential "
                    f"multicollinearity before model training."
                )
            })

        # Possible nonlinear monotonic relationship
        difference = abs(spearman) - abs(pearson)

        if (
            abs(spearman) >= correlation_threshold
            and difference >= 0.15
        ):

            insights.append({
                "type": "possible_nonlinear_relationship",
                "columns": [col1, col2],
                "severity": "info",
                "pearson": pearson,
                "spearman": spearman,
                "message": (
                    f"{col1} and {col2} show a stronger "
                    f"rank correlation than linear correlation. "
                    f"Investigate possible nonlinearity "
                    f"or influential observations."
                )
            })

        elif abs(pearson) < correlation_threshold or pearson == 0:
            insights.append({
                "type": "rank_correlation" if spearman else "zero_correlation",
                "columns": [col1, col2],
                "severity": "info",
                "sample_size": sample_size,
                "message": (
                    f"{col1} and {col2} have a Pearson correlation of "
                    f"{pearson:.4f} and a Spearman correlation of {spearman:.4f}."
                )
            })

        # Small sample size warning
        if (
            sample_size < 30
            and max(abs(pearson), abs(spearman))
            >= correlation_threshold
        ):

            insights.append({
                "type": "small_sample_warning",
                "columns": [col1, col2],
                "severity": "warning",
                "sample_size": sample_size,
                "message": (
                    f"The correlation between {col1} "
                    f"and {col2} is based on only "
                    f"{sample_size} observations. "
                    f"Interpret the result cautiously."
                )
            })

    return insights
