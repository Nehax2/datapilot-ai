"""Prepare bounded series for Plotly from the same rules as the recommender."""
import numpy as np
import pandas as pd

from .chart_insights import count_insight, distribution_insight, scatter_insight
from .recommendations import recommend_charts


def box_summary(values: np.ndarray) -> dict:
    """Use all finite observations for Tukey whiskers. Bound only the display."""
    q1, median, q3 = map(float, np.percentile(values, [25, 50, 75]))
    margin = 1.5 * (q3 - q1)
    outside = (values < q1 - margin) | (values > q3 + margin)
    inside = values[~outside]
    flagged = np.sort(values[outside])
    size = len(flagged)
    if size > 100:
        flagged = flagged[np.linspace(0, size - 1, 100, dtype=int)]
    return {
        "minimum": float(values.min()), "maximum": float(values.max()),
        "q1": q1, "median": median, "q3": q3,
        "lower": float(inside.min()), "upper": float(inside.max()),
        "outlier_count": size, "outliers": flagged.tolist(),
    }


def grouped_boxes(pair):
    """Compare a few numeric levels against a more varied measurement."""
    if len(pair) < 30:
        return None
    for key, measure in (pair.columns, pair.columns[::-1]):
        if not (2 <= pair[key].nunique() <= 10 < pair[measure].nunique()):
            continue
        groups = []
        for level, values in pair.groupby(key, sort=True)[measure]:
            if len(values) < 4:
                return None
            q1, median, q3 = np.percentile(values.to_numpy(dtype=float), [25, 50, 75])
            groups.append(dict(level=str(level), count=len(values), minimum=float(values.min()),
                               q1=float(q1), median=float(median), q3=float(q3),
                               maximum=float(values.max())))
        return dict(key=key, measure=measure, groups=groups)
    return None


def explore(frame: pd.DataFrame) -> dict:
    if len(frame.columns) > 100:
        raise ValueError("Choose up to 100 columns for the interactive explorer.")
    report = recommend_charts(frame)
    columns = {str(k): frame[k] for k in frame}
    missing = {c["name"]: c["missing"] for c in report["columns"]}
    for spec in report["recommendations"]:
        keys = spec["columns"]
        series = columns[keys[0]]
        kind = spec["chart"]
        if kind == "bar":
            counts = series.value_counts()
            counts = counts[counts > 0]
            spec.update(x=list(map(str, counts.index)), y=counts.astype(int).tolist(),
                        valid=int(counts.sum()))
        elif kind == "missing_values":
            spec.update(x=keys, y=[missing[k] for k in keys])
        elif kind == "histogram":
            values = series.to_numpy(dtype=float, na_value=np.nan)
            values = values[np.isfinite(values)]
            if len(values) >= 4:
                spec["box"] = box_summary(values)
            spec["insight"] = distribution_insight(values, spec.get("box"))
            # Individual observations are easier to read for very small samples.
            if len(values) <= 20:
                spec["points"] = sorted(values.tolist())
            bins = min(30, max(2, int(np.ceil(np.sqrt(len(values))))))
            counts, edges = np.histogram(values, bins=bins)
            spec.update(edges=edges.tolist(), y=counts.tolist(), valid=len(values))
        elif kind == "scatter":
            pair = pd.DataFrame({k: columns[k] for k in keys})
            pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
            valid = len(pair)
            # Use all complete pairs, even when rendering only a sample.
            x, y = pair.iloc[:, 0], pair.iloc[:, 1]
            for method, value in (
                ("pearson", x.corr(y)),
                ("spearman", x.rank().corr(y.rank())),
            ):
                spec[method] = round(float(value), 6) if np.isfinite(value) else None
            grouped = grouped_boxes(pair)
            if grouped:
                spec["grouped"] = grouped
            if valid > 1500:
                pair = pair.sample(1500, random_state=42)
            spec.update(x=pair.iloc[:, 0].astype(float).tolist(),
                        y=pair.iloc[:, 1].astype(float).tolist(), valid=valid)
            spec["insight"] = scatter_insight(spec)
        if kind in {"bar", "missing_values"}:
            spec["insight"] = count_insight(spec, len(frame))
    total = sum(missing.values())
    return {**report, "rows": len(frame), "missing": total,
            "dashboard": dashboard_summary(frame, report["recommendations"], total)}


def dashboard_summary(frame, recommendations, missing):
    """Group existing chart indices so no observations are sent twice."""
    groups = {}
    for kind in ("bar", "histogram", "scatter", "missing_values"):
        indices = [i for i, item in enumerate(recommendations) if item["chart"] == kind]
        if kind == "scatter":
            def priority(i):
                pair = recommendations[i]
                r = pair["pearson"]
                return (r is not None, pair["valid"] >= 30,
                        abs(r) if r is not None else 0, pair["valid"])
            indices.sort(key=priority, reverse=True)
        if indices:
            groups[kind] = indices
    return {
        "completeness": 100 * (frame.size - missing) / frame.size,
        "duplicate_rows": int(frame.duplicated().sum()),
        "groups": groups,
    }
