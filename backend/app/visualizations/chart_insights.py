"""Descriptive summaries calculated before any display sampling."""
import numpy as np


def distribution_insight(values, box):
    if box is None:
        return (f"Only {len(values)} values are available, ranging from "
                f"{values.min():.8g} to {values.max():.8g}. More data would help show the shape.")
    text = (f"The middle 50% spans {box['q1']:.8g} to {box['q3']:.8g}. "
            f"The median is {box['median']:.8g}.")
    # Scale first to avoid overflow in the third moment.
    if len(values) >= 30:
        scaled = values / max(abs(box["minimum"]), abs(box["maximum"]), 1e-300)
        std = scaled.std()
        if std > 0:
            skew = np.mean(((scaled - scaled.mean()) / std) ** 3)
            if abs(skew) >= 0.5:
                side = "right" if skew > 0 else "left"
                text += f" The distribution is skewed to the {side}."
    n = box["outlier_count"]
    if n:
        side = ("high" if min(box["outliers"]) > box["upper"] else
                "low" if max(box["outliers"]) < box["lower"] else "high or low")
        verb = "value is" if n == 1 else "values are"
        text += f" {n:,} {verb} unusually {side} ({n/len(values):.2%} of valid rows)."
    return text


def count_insight(spec, rows):
    missing = spec["chart"] == "missing_values"
    peak = max(spec["y"])
    leaders = [x for x, y in zip(spec["x"], spec["y"]) if y == peak]
    if missing:
        leaders = [x.replace("_", " ") for x in leaders]
    names = " and ".join(leaders) if len(leaders) <= 2 else f"{len(leaders)} " + (
        "columns" if missing else "categories")
    tied = len(leaders) > 1
    if missing:
        verb = "tie for the most missing entries" if tied else "has the most missing entries"
        return f"{names} {verb} ({peak:,} of {rows:,} rows{ ' each' if tied else ''}, {peak/rows:.2%})."
    verb = "tie for first" if tied else "is the most frequent category"
    total = spec["valid"]
    return f"{names} {verb} ({peak:,} of {total:,} valid rows{' each' if tied else ''}, {peak/total:.2%})."


def scatter_insight(spec):
    n = spec["valid"]
    if n < 30:
        return f"Only {n} complete pairs are available. The apparent pattern may be sensitive to individual points."
    r = spec["pearson"]
    if r is None:
        return "A linear correlation could not be calculated for this pair."
    if abs(r) < 0.1:
        return "There is little linear association in these rows. A curved pattern is still possible."
    x, y = (key.replace("_", " ") for key in spec["columns"])
    if abs(r) < 0.3:
        sign = "positive" if r > 0 else "negative"
        return (f"{x} and {y} show a weak {sign} linear association "
                f"(Pearson r = {r:.3f} across {n:,} complete pairs). This does not establish causation.")
    direction = "higher" if r > 0 else "lower"
    return (f"Higher values of {x} tend to occur with {direction} values of {y} "
            f"across {n:,} complete pairs. This does not establish causation.")
