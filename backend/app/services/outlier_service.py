import numpy as np
import pandas as pd


def detect_outliers_iqr(
    df: pd.DataFrame,
    column: str
) -> dict:
    """Detect potential outliers using the IQR method."""

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    series = df[column]

    if (
        not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    ):
        raise ValueError(
            "Outlier detection requires a numerical column."
        )

    valid_data = series.dropna()

    if len(valid_data) < 4:
        raise ValueError(
            "At least four non-missing values are required."
        )

    if not np.isfinite(valid_data).all():
        raise ValueError(
            "The column contains infinite values."
        )

    q1 = float(valid_data.quantile(0.25))
    q3 = float(valid_data.quantile(0.75))

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (
        (valid_data < lower_bound)
        | (valid_data > upper_bound)
    )

    outliers = valid_data[outlier_mask]

    outlier_count = len(outliers)

    outlier_percentage = (
        outlier_count / len(valid_data)
    ) * 100

    return {
        "column": column,
        "method": "IQR",
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "lower_bound": round(lower_bound, 2),
        "upper_bound": round(upper_bound, 2),
        "outlier_count": outlier_count,
        "outlier_percentage": round(outlier_percentage, 2),
        "outlier_values": outliers.tolist(),
        "outlier_indices": outliers.index.tolist()
    }
def detect_all_outliers(df: pd.DataFrame) -> dict:
    """Detect outliers across all numerical columns."""

    results = {}

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numerical_columns:

        try:
            result = detect_outliers_iqr(df, column)

            results[str(column)] = result

        except ValueError as error:
            results[str(column)] = {
                "status": "skipped",
                "reason": str(error)
            }

    return results