import pandas as pd


def analyze_crosstab(
    df: pd.DataFrame,
    first_column: str,
    second_column: str
) -> dict:
    """Analyze relationships between two categorical columns."""

    if first_column not in df.columns:
        raise ValueError(
            f"Column '{first_column}' does not exist."
        )

    if second_column not in df.columns:
        raise ValueError(
            f"Column '{second_column}' does not exist."
        )

    if first_column == second_column:
        raise ValueError(
            "Select two different categorical columns."
        )

    for column in [first_column, second_column]:

        series = df[column]

        if (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        ):
            raise ValueError(
                f"Column '{column}' must be categorical."
            )

    data = df[
        [first_column, second_column]
    ].dropna().copy()

    if data.empty:
        raise ValueError(
            "No valid observations available."
        )

    # Limit high-cardinality combinations
    if (
        data[first_column].nunique() > 50
        or data[second_column].nunique() > 50
    ):
        raise ValueError(
            "Select columns with 50 or fewer unique categories."
        )

    # Calculate frequency table
    frequency_table = pd.crosstab(
        data[first_column],
        data[second_column]
    )

    relationships = []

    for category in frequency_table.index:

        row = frequency_table.loc[category]

        total = int(row.sum())

        highest_count = int(row.max())

        dominant_categories = [
            str(value)
            for value in row[row == highest_count].index
        ]

        category_breakdown = []

        for subcategory in frequency_table.columns:

            category_breakdown.append({
                "category": str(subcategory),

                "count": int(
                    frequency_table.loc[category, subcategory]
                ),

                "percentage": round(int(row[subcategory]) / total * 100, 2)
            })

        relationships.append({
            "category": str(category),
            "total_count": total,
            "dominant_categories": dominant_categories,
            "dominant_count": highest_count,
            "dominant_percentage": round(
                highest_count / total * 100,
                2
            ),
            "breakdown": category_breakdown
        })

    return {
        "first_column": first_column,
        "second_column": second_column,

        "total_observations": len(df),
        "valid_observations": len(data),
        "excluded_observations": len(df) - len(data),

        "first_column_categories": int(
            data[first_column].nunique()
        ),

        "second_column_categories": int(
            data[second_column].nunique()
        ),

        "relationships": relationships
    }
