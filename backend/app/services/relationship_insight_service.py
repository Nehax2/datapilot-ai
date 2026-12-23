import pandas as pd

from backend.app.services.relationship_service import (
    analyze_group_relationship
)

from backend.app.services.crosstab_service import (
    analyze_crosstab
)


def generate_group_insights(
    df: pd.DataFrame,
    category_column: str,
    numerical_column: str,
    *,
    result: dict | None = None
) -> list:
    """Generate insights from grouped numerical analysis."""

    insights = []

    result = result if result is not None else analyze_group_relationship(
        df,
        category_column,
        numerical_column
    )

    total_groups = result["total_groups"]

    valid_count = result["valid_observations"]

    excluded_count = result["excluded_observations"]

    highest = result["highest_average"]

    lowest = result["lowest_average"]

    highest_total = result["highest_total"]

    insights.append({
        "type": "group_overview",
        "severity": "info",
        "message": (
            f"Analyzed {valid_count:,} valid observation{'' if valid_count == 1 else 's'} "
            f"across {total_groups} group{'' if total_groups == 1 else 's'} in {category_column}."
        )
    })

    if excluded_count > 0:

        insights.append({
            "type": "excluded_observations",
            "severity": "warning",
            "message": (
                f"Observations excluded due to missing "
                f"or invalid values: {excluded_count:,}."
            )
        })

    if total_groups < 2:

        insights.append({
            "type": "insufficient_groups",
            "severity": "warning",
            "message": (
                "At least two groups are required "
                "for a meaningful comparison."
            )
        })

        return insights

    highest_names = ", ".join(highest["categories"])

    lowest_names = ", ".join(lowest["categories"])

    total_names = ", ".join(
        highest_total["categories"]
    )

    if highest["value"] == lowest["value"]:

        insights.append({
            "type": "equal_group_averages",
            "severity": "info",
            "message": (
                f"All groups have the same reported average "
                f"{numerical_column} of {highest['value']:,}."
            )
        })

    else:

        insights.append({
            "type": "highest_average",
            "severity": "info",
            "categories": highest["categories"],
            "value": highest["value"],
            "message": (
                f"The highest average {numerical_column} "
                f"is {highest['value']:,}, recorded for "
                f"{highest_names}."
            )
        })

        insights.append({
            "type": "lowest_average",
            "severity": "info",
            "categories": lowest["categories"],
            "value": lowest["value"],
            "message": (
                f"The lowest average {numerical_column} "
                f"is {lowest['value']:,}, recorded for "
                f"{lowest_names}."
            )
        })

        difference = round(
            highest["value"] - lowest["value"],
            2
        )

        insights.append({
            "type": "average_difference",
            "severity": "info",
            "value": difference,
            "message": (
                f"The difference between the highest "
                f"and lowest group averages is {difference:,}."
            )
        })

    insights.append({
        "type": "highest_total",
        "severity": "info",
        "categories": highest_total["categories"],
        "value": highest_total["value"],
        "message": (
            f"The highest total {numerical_column} "
            f"is {highest_total['value']:,}, recorded for "
            f"{total_names}."
        )
    })

    return insights


def generate_crosstab_insights(
    df: pd.DataFrame,
    first_column: str,
    second_column: str,
    *,
    result: dict | None = None
) -> list:
    """Generate insights from categorical relationships."""

    insights = []

    result = result if result is not None else analyze_crosstab(
        df,
        first_column,
        second_column
    )

    valid_count = result["valid_observations"]

    excluded_count = result["excluded_observations"]

    insights.append({
        "type": "crosstab_overview",
        "severity": "info",
        "message": (
            f"Analyzed the relationship between "
            f"{first_column} and {second_column} "
            f"using {valid_count:,} valid observation{'' if valid_count == 1 else 's'}."
        )
    })

    for relationship in result["relationships"]:

        category = relationship["category"]

        dominant = relationship["dominant_categories"]

        percentage = relationship["dominant_percentage"]

        count = relationship["dominant_count"]

        total = relationship["total_count"]

        dominant_names = ", ".join(dominant)

        if len(dominant) == 1:

            message = (
                f"For {first_column} = {category}, "
                f"the most frequent {second_column} "
                f"is {dominant_names}, accounting for "
                f"{percentage:.2f}% of observations "
                f"({count} out of {total})."
            )

        else:

            message = (
                f"For {first_column} = {category}, "
                f"{dominant_names} are tied for the "
                f"highest frequency, each accounting "
                f"for {percentage:.2f}% of observations."
            )

        insights.append({
            "type": "category_relationship",
            "severity": "info",
            "category": category,
            "dominant_categories": dominant,
            "percentage": percentage,
            "sample_size": total,
            "message": message
        })

    if excluded_count > 0:

        insights.append({
            "type": "excluded_observations",
            "severity": "warning",
            "message": (
                f"Observations excluded due to "
                f"missing values: {excluded_count:,}."
            )
        })

    return insights
