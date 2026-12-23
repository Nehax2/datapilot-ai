import pandas as pd


def generate_recommendations(df: pd.DataFrame) -> list:
    """Recommend cleaning strategies without modifying the dataset."""

    recommendations = []

    for column in df.columns:

        missing_count = int(df[column].isnull().sum())

        if missing_count == 0:
            continue

        missing_percentage = (
            missing_count / len(df)
        ) * 100

        if missing_percentage == 100:
            strategy = "review_removal"
            reason = "The column contains no observed values."

        elif missing_percentage > 50:
            strategy = "manual_review"
            reason = "More than half the values are missing."

        elif pd.api.types.is_bool_dtype(df[column]):
            strategy = "manual_review"
            reason = "Boolean values require context before replacement."

        elif pd.api.types.is_numeric_dtype(df[column]):

            skewness = df[column].skew()

            if pd.isna(skewness):
                strategy = "manual_review"
                reason = "Insufficient information to assess skewness."

            elif abs(skewness) > 0.5:
                strategy = "median"
                reason = "The numerical distribution is skewed."

            else:
                strategy = "mean"
                reason = "The numerical distribution has low skewness."

        elif pd.api.types.is_datetime64_any_dtype(df[column]):
            strategy = "manual_review"
            reason = "Date values require contextual interpretation."

        else:
            modes = df[column].mode()

            if len(modes) == 1:
                strategy = "mode"
                reason = "A single most frequent category exists."

            else:
                strategy = "manual_review"
                reason = "No single dominant category exists."

        recommendations.append({
            "column": str(column),
            "issue": "Missing values",
            "missing_count": missing_count,
            "missing_percentage": round(missing_percentage, 2),
            "recommended_strategy": strategy,
            "reason": reason
        })

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:

        recommendations.append({
            "column": None,
            "issue": "Duplicate rows",
            "duplicate_count": duplicate_count,
            "recommended_strategy": "review_duplicates",
            "reason": "Repeated rows may affect analysis."
        })

    return recommendations