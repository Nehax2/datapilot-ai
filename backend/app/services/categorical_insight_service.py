import pandas as pd

from backend.app.services.categorical_service import (
    analyze_categorical_columns
)


def generate_categorical_insights(
    df: pd.DataFrame,
    *,
    result: dict | None = None
) -> list:
    """Generate human-readable categorical insights."""

    insights = []

    results = result if result is not None else analyze_categorical_columns(df)

    for column, stats in results.items():

        # Handle completely empty columns
        if stats.get("status") == "No valid categorical values":

            insights.append({
                "type": "empty_categorical_column",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} contains no valid "
                    f"categorical observations."
                )
            })

            continue

        unique_count = stats["unique_count"]
        valid_count = stats["valid_count"]

        most_frequent = stats["most_frequent"]
        most_frequent_count = stats["most_frequent_count"]

        rare_categories = stats["rare_categories"]
        rare_count = stats["rare_category_count"]

        high_cardinality = stats["high_cardinality"]

        # Detect constant categorical columns
        if unique_count == 1:

            insights.append({
                "type": "constant_category",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} contains only one distinct "
                    f"category and has no observed variation."
                )
            })

            continue

        # Detect high cardinality
        if high_cardinality:

            insights.append({
                "type": "high_cardinality",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} contains {unique_count:,} "
                    f"unique categories. Consider its encoding "
                    f"strategy before machine learning."
                )
            })

        # Identify potential identifier columns
        uniqueness_ratio = unique_count / valid_count

        if uniqueness_ratio >= 0.95 and valid_count >= 20:

            insights.append({
                "type": "potential_identifier",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} has a uniqueness ratio of "
                    f"{uniqueness_ratio * 100:.2f}% and may "
                    f"represent an identifier. Review its "
                    f"usefulness before model training."
                )
            })

            continue

        # Calculate dominant category percentage
        dominant_percentage = (
            most_frequent_count / valid_count
        ) * 100

        # Detect a single most frequent category
        if len(most_frequent) == 1:

            insights.append({
                "type": "dominant_category",
                "column": column,
                "severity": "info",
                "message": (
                    f"{most_frequent[0]} is the most frequent "
                    f"category in {column}, accounting for "
                    f"{dominant_percentage:.2f}% of valid "
                    f"observations."
                )
            })

        # Handle tied categories
        else:

            category_names = ", ".join(most_frequent[:5])

            insights.append({
                "type": "multiple_modes",
                "column": column,
                "severity": "info",
                "message": (
                    f"Categories tied for the highest frequency "
                    f"in {column} include {category_names}. "
                    f"Count per category: {most_frequent_count}."
                )
            })

        # Detect category imbalance
        if dominant_percentage >= 80:

            insights.append({
                "type": "category_imbalance",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} is highly imbalanced. "
                    f"One category accounts for "
                    f"{dominant_percentage:.2f}% of valid "
                    f"observations."
                )
            })

        # Detect rare categories
        if rare_count > 0:

            category_names = ", ".join(rare_categories[:5])

            label = "category" if rare_count == 1 else "categories"

            insights.append({
                "type": "rare_categories",
                "column": column,
                "severity": "info",
                "message": (
                    f"{column} contains {rare_count} rare "
                    f"{label} with frequencies below 5%. "
                    f"Examples: {category_names}."
                )
            })

    return insights
