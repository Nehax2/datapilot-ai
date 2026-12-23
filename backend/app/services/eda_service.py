import math

import numpy as np
import pandas as pd


def safe_number(value):
    """Convert numerical values into JSON-compatible numbers."""

    if pd.isna(value) or not math.isfinite(float(value)):
        return None

    return round(float(value), 2)


def analyze_numerical_columns(df: pd.DataFrame) -> dict:
    """Generate detailed numerical analysis."""

    results = {}

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numerical_columns:

        series = df[column]

        valid_data = series.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if valid_data.empty:
            results[str(column)] = {
                "status": "No valid numerical values"
            }
            continue

        q1 = valid_data.quantile(0.25)
        q3 = valid_data.quantile(0.75)

        skewness = valid_data.skew()
        kurtosis = valid_data.kurt()

        if valid_data.nunique() == 1:
            distribution = "Constant"

        elif pd.isna(skewness):
            distribution = "Insufficient data"

        elif skewness > 1:
            distribution = "Highly right-skewed"

        elif skewness > 0.5:
            distribution = "Moderately right-skewed"

        elif skewness < -1:
            distribution = "Highly left-skewed"

        elif skewness < -0.5:
            distribution = "Moderately left-skewed"

        else:
            distribution = "Approximately symmetric"

        results[str(column)] = {
            "count": int(valid_data.count()),
            "mean": safe_number(valid_data.mean()),
            "median": safe_number(valid_data.median()),
            "standard_deviation": safe_number(valid_data.std()),
            "variance": safe_number(valid_data.var()),
            "minimum": safe_number(valid_data.min()),
            "maximum": safe_number(valid_data.max()),
            "range": safe_number(
                float(valid_data.max()) - float(valid_data.min())
            ),
            "first_quartile": safe_number(q1),
            "third_quartile": safe_number(q3),
            "iqr": safe_number(q3 - q1),
            "skewness": safe_number(skewness),
            "kurtosis": safe_number(kurtosis),
            "zero_count": int((valid_data == 0).sum()),
            "negative_count": int((valid_data < 0).sum()),
            "missing_count": int(series.isnull().sum()),
            "distribution": distribution
        }

    return results