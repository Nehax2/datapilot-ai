import pandas as pd

from backend.app.services.eda_service import (
    analyze_numerical_columns
)

from backend.app.services.data_quality_service import (
    assess_data_quality
)


def generate_quality_insights(df: pd.DataFrame, *, result: dict | None = None) -> list:
    """Generate observations about dataset quality."""

    insights = []

    quality = result if result is not None else assess_data_quality(df)

    total_rows = quality["total_rows"]
    total_columns = quality["total_columns"]

    missing_values = quality["missing_values"]
    duplicate_rows = quality["duplicate_rows"]

    completeness = quality["completeness_percentage"]
    quality_score = quality["quality_score"]

    insights.append({
        "type": "dataset_overview",
        "severity": "info",
        "message": (
            f"The dataset contains {total_rows:,} row{'' if total_rows == 1 else 's'} "
            f"and {total_columns:,} column{'' if total_columns == 1 else 's'}."
        )
    })

    if missing_values > 0:

        affected_columns = int(
            df.isnull().any().sum()
        )

        insights.append({
            "type": "missing_values",
            "severity": "warning",
            "message": (
                f"The dataset contains {missing_values:,} "
                f"missing value{'' if missing_values == 1 else 's'} across {affected_columns} "
                f"column{'' if affected_columns == 1 else 's'}. Data completeness is "
                f"{completeness}%."
            )
        })

    else:

        insights.append({
            "type": "missing_values",
            "severity": "success",
            "message": "No missing values were detected."
        })

    if duplicate_rows > 0:

        insights.append({
            "type": "duplicates",
            "severity": "warning",
            "message": (
                f"The dataset contains {duplicate_rows:,} "
                f"duplicate row{'' if duplicate_rows == 1 else 's'}. Review duplicates before analysis."
            )
        })

    else:

        insights.append({
            "type": "duplicates",
            "severity": "success",
            "message": "No duplicate rows were detected."
        })

    insights.append({
        "type": "quality_score",
        "severity": "info",
        "message": (
            f"The dataset quality score is "
            f"{quality_score}/100 based on completeness "
            f"and row uniqueness."
        )
    })

    return insights


def generate_numerical_insights(df: pd.DataFrame, *, result: dict | None = None) -> list:
    """Generate observations about numerical features."""

    insights = []

    numerical_results = result if result is not None else analyze_numerical_columns(df)

    for column, stats in numerical_results.items():

        if stats.get("status") == "No valid numerical values":

            insights.append({
                "type": "empty_numerical_column",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} contains no valid "
                    f"numerical observations."
                )
            })

            continue

        distribution = stats["distribution"]

        mean = stats["mean"]
        median = stats["median"]

        negative_count = stats["negative_count"]
        zero_count = stats["zero_count"]

        if distribution == "Constant":

            insights.append({
                "type": "constant_feature",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} contains a single distinct "
                    f"value and has no observed variation."
                )
            })

            continue

        if distribution in [
            "Highly right-skewed",
            "Highly left-skewed"
        ]:

            insights.append({
                "type": "high_skewness",
                "column": column,
                "severity": "warning",
                "message": (
                    f"{column} is {distribution.lower()}, "
                    f"with a mean of {mean} and a median "
                    f"of {median}. Extreme values may be "
                    f"influencing the average."
                )
            })

        elif distribution in [
            "Moderately right-skewed",
            "Moderately left-skewed"
        ]:

            insights.append({
                "type": "moderate_skewness",
                "column": column,
                "severity": "info",
                "message": (
                    f"{column} is {distribution.lower()}."
                )
            })

        if negative_count > 0:

            insights.append({
                "type": "negative_values",
                "column": column,
                "severity": "info",
                "message": (
                    f"{column} contains {negative_count} "
                    f"negative value{'' if negative_count == 1 else 's'}."
                )
            })

        if zero_count > 0:

            insights.append({
                "type": "zero_values",
                "column": column,
                "severity": "info",
                "message": (
                    f"{column} contains {zero_count} "
                    f"zero value{'' if zero_count == 1 else 's'}."
                )
            })

    return insights
