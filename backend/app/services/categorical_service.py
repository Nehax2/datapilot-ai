import pandas as pd


def analyze_categorical_columns(
    df: pd.DataFrame,
    rare_threshold: float = 5.0,
    high_cardinality_threshold: int = 50
) -> dict:
    """Analyze categorical columns and their frequency distributions."""

    if not 0 <= rare_threshold <= 100:
        raise ValueError(
            "Rare threshold must be between 0 and 100."
        )

    if high_cardinality_threshold < 1:
        raise ValueError(
            "High cardinality threshold must be positive."
        )

    results = {}

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns

    for column in categorical_columns:

        series = df[column]

        valid_data = series.dropna()

        missing_count = int(series.isnull().sum())

        if valid_data.empty:
            results[str(column)] = {
                "status": "No valid categorical values",
                "missing_count": missing_count,
                "unique_count": 0
            }
            continue

        counts = valid_data.value_counts()

        counts = counts[counts > 0]

        percentages = (
            counts / len(valid_data)
        ) * 100

        unique_count = int(valid_data.nunique())

        highest_count = int(counts.max())
        lowest_count = int(counts.min())

        most_frequent = [
            str(value)
            for value in counts[counts == highest_count].index
        ]

        least_frequent = [
            str(value)
            for value in counts[counts == lowest_count].index
        ]

        frequency_distribution = []

        for category, count in counts.head(20).items():

            frequency_distribution.append({
                "category": str(category),
                "count": int(count),
                "percentage": round(
                    float(count / len(valid_data) * 100),
                    2
                )
            })

        rare_categories = [
            str(category)
            for category, percentage in percentages.items()
            if percentage < rare_threshold
        ]

        high_cardinality = (
            unique_count > high_cardinality_threshold
        )

        results[str(column)] = {
            "total_count": int(len(series)),
            "valid_count": int(len(valid_data)),
            "missing_count": missing_count,
            "unique_count": unique_count,
            "most_frequent": most_frequent[:20],
            "most_frequent_count": highest_count,
            "least_frequent": least_frequent[:20],
            "least_frequent_count": lowest_count,
            "rare_categories": rare_categories[:20],
            "rare_category_count": len(rare_categories),
            "high_cardinality": high_cardinality,
            "frequency_distribution": frequency_distribution,
            "distribution_truncated": unique_count > 20
        }

    return results