import numpy as np
import pandas as pd

from backend.app.services.eda_service import safe_number


def analyze_distributions(
    df: pd.DataFrame,
    bins: int = 10
) -> dict:
    """Generate numerical distributions and histogram data."""

    if isinstance(bins, bool) or not isinstance(bins, int):
        raise ValueError("Bins must be an integer.")

    if bins < 2 or bins > 100:
        raise ValueError("Bins must be between 2 and 100.")

    results = {}

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numerical_columns:

        series = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if series.empty:
            results[str(column)] = {
                "status": "No valid numerical values"
            }
            continue

        values = series.to_numpy(dtype=float)

        levels = [5, 10, 25, 50, 75, 90, 95, 99]
        percentiles = {
            f"p{level}": safe_number(value)
            for level, value in zip(levels, np.percentile(values, levels))
        }

        if series.nunique() == 1:

            results[str(column)] = {
                "status": "Constant column",
                "value": float(values[0]),
                "count": len(values),
                "percentiles": percentiles
            }

            continue

        frequencies, bin_edges = np.histogram(
            values,
            bins=bins
        )

        cumulative_frequencies = np.cumsum(frequencies)

        histogram = []

        for i in range(len(frequencies)):

            frequency = int(frequencies[i])

            percentage = (
                frequency / len(values)
            ) * 100

            histogram.append({
                "lower_bound": float(bin_edges[i]),
                "upper_bound": float(bin_edges[i + 1]),
                "upper_inclusive": i == len(frequencies) - 1,
                "frequency": frequency,
                "percentage": round(percentage, 2),
                "cumulative_frequency": int(
                    cumulative_frequencies[i]
                )
            })

        maximum_frequency = int(frequencies.max())

        most_populated_bins = [
            item for item in histogram
            if item["frequency"] == maximum_frequency
        ]

        results[str(column)] = {
            "status": "Analyzed",
            "total_observations": len(values),
            "number_of_bins": bins,
            "minimum": safe_number(values.min()),
            "maximum": safe_number(values.max()),
            "percentiles": percentiles,
            "histogram": histogram,
            "most_populated_bins": most_populated_bins
        }

    return results
