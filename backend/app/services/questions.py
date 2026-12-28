"""Limited English dataset questions. Only explicit pandas operations are allowed."""
import math
import re

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

LIMIT = 20
METRICS = {"average": "mean", "mean": "mean", "median": "median",
           "total": "sum", "sum": "sum", "minimum": "min", "min": "min",
           "maximum": "max", "max": "max", "highest": "max", "lowest": "min"}
METRIC = "(" + "|".join(METRICS) + ")"
NOUN = r"(?:rows|records|students|houses|homes|entries|customers|people|employees)"
HELP = "Try a suggested question, or use a column name with average, median, sum, minimum or maximum."


def normalize(text):
    return " ".join(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(text)).replace("_", " ").casefold().split())


def column(frame, text):
    key = normalize(text)
    exact = [c for c in frame if str(c).casefold() == text] or [c for c in frame if normalize(c) == key]
    matches = exact or [c for c in frame if normalize(c).startswith(key + " ")]
    if len(matches) > 1:
        raise ValueError(f"Several columns match “{text}”. Use a more specific column name.")
    if not matches:
        raise ValueError(f"Could not match “{text}” to a column. Check the column list.")
    return matches[0]


def numeric(series):
    if not is_numeric_dtype(series) or is_bool_dtype(series):
        raise ValueError(f"Choose a numeric column. {series.name} contains non-numeric values.")
    return series.replace([math.inf, -math.inf], float("nan"))


def display(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        if 0 < abs(value) < 0.001 or abs(value) >= 1e12:
            return format(value, ".6g")
        return format(value, ",.4f").rstrip("0").rstrip(".")
    text = str(value)
    return text if len(text) <= 150 else text[:149] + "…"


def condition(frame, clause):
    match = re.fullmatch(
        r"(.+?) (?:is )?(below|under|less than|above|over|greater than|more than|at least|at most|equals|is|>=|<=|>|<|=) (.+)", clause)
    if not match:
        raise ValueError("Use one condition, such as Score above 70 or Department is CSE.")
    name, op, value = match.groups()
    name = column(frame, name)
    series = frame[name]
    ops = {"below": "lt", "under": "lt", "less than": "lt", "<": "lt",
           "above": "gt", "over": "gt", "greater than": "gt", "more than": "gt", ">": "gt",
           "at least": "ge", ">=": "ge", "at most": "le", "<=": "le"}
    if re.search(r" (?:and|or|where) ", value) and not (value.startswith('"') and value.endswith('"')):
        raise ValueError("Use one condition at a time. Put multi-word categories in double quotes.")
    if value == "missing" and op == "is":
        mask = series.isna()
    elif is_numeric_dtype(series) and not is_bool_dtype(series):
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)%?", value):
            raise ValueError(f"Use a number for {name} and only one condition.")
        number = float(value.rstrip("%"))
        series = numeric(series)
        if value.endswith("%") and not re.search(r"percent|pct|%", str(name), re.I):
            raise ValueError("Enter the threshold as a number in the column’s original units.")
        if value.endswith("%") and series.abs().max() <= 1 and abs(number) > 1:
            raise ValueError("This column may use fractions. Enter a raw threshold such as 0.75.")
        mask = getattr(series, ops.get(op, "eq"))(number)
    else:
        if op in ops:
            raise ValueError(f"Use 'is' to match a category in {name}.")
        mask = series.astype("string").str.strip().str.casefold().eq(value.strip('"'))
    return frame.loc[mask.fillna(False)], f"{name} {op} {value}"


def ask(frame, question):
    if not question.strip() or len(question) > 240:
        raise ValueError("Enter a question of up to 240 characters.")
    q = " ".join(question.casefold().split()).rstrip("?.")
    q = re.sub(r"^(?:please )?(?:what is |what's |show me |show |give me |find )?(?:the )?", "", q)
    q = re.sub(r"\s*(>=|<=|=|<|>)\s*", r" \1 ", q)
    q = re.sub(r"^(" + NOUN + r") with ", r"\1 where ", q)
    q = re.sub(r"^(how many " + NOUN + r") (?:have|with) ", r"\1 where ", q)
    q = re.sub(r"^(how many " + NOUN + r") are (?:there )?where ", r"\1 where ", q)
    query, _, clause = q.partition(" where ")
    result = {"scope": len(frame), "condition": "", "headers": [], "rows": []}
    if clause:
        frame, result["condition"] = condition(frame, clause)
    result["matched"] = len(frame)

    def no_matches():
        return dict(result, answer="No matching rows.", note="Try a different value or reset the filters.")

    count = r"(?:how many |count (?:of )?|number of )" + NOUN
    grouped_count = re.fullmatch(count + r"(?: are there| are)? (?:by|per|in each|for each) (.+)", query)
    if grouped_count:
        key = column(frame, grouped_count.group(1))
        if frame.empty:
            return no_matches()
        counts = frame[key].dropna().value_counts()
        if counts.empty:
            raise ValueError(f"No values available for {key}.")
        rows = [[display(k), str(v)] for k, v in counts.head(LIMIT).items()]
        return dict(result, answer=f"Rows by {key}", headers=[str(key), "Rows"], rows=rows,
                    note=f"Showing {len(rows)} of {len(counts):,} groups. Missing group values are excluded.")

    if re.fullmatch(count + r"(?: are there)?(?: in (?:the |this )?dataset)?", query):
        return dict(result, answer=f"{len(frame):,} rows", note="Each matching record counts once.")

    if re.fullmatch(NOUN, query):
        if frame.empty:
            return no_matches()
        rows = [[display(v) for v in row] for row in frame.head(LIMIT).itertuples(index=False, name=None)]
        return dict(result, answer=f"{len(frame):,} matching rows", headers=list(map(str, frame.columns)),
                    rows=rows, note=f"Showing the first {len(rows)} in file order. A dash marks a missing value.")

    if query in ("missing values", "missing values by column", "which columns have missing values"):
        counts = frame.isna().sum().sort_values(ascending=False)
        rows = [[str(k), str(v)] for k, v in counts.items() if v]
        return dict(result, answer=f"{counts.sum():,} missing cells", headers=["Column", "Missing"],
                    rows=rows, note="Only columns with missing values appear below.")

    ranked = re.fullmatch(r"which (.+?) has (?:the )?(highest|lowest) " + METRIC + r" (?:of )?(.+)", query)
    group = None
    ascending = False
    if ranked:
        group, order, metric, field = ranked.groups()
        ascending = order == "lowest"
    else:
        measure, sep, grouping = query.partition(" by ")
        if sep:
            group = grouping
        match = re.fullmatch(METRIC + r" (?:of )?(.+)", measure)
        if not match:
            raise ValueError(HELP)
        metric, field = match.groups()

    name = column(frame, field)
    values = numeric(frame[name])
    method = METRICS[metric]
    if method == "sum" and pd.api.types.is_integer_dtype(values):
        # Python integers avoid fixed-width overflow when summing large columns.
        values = values.astype(object)
    label = f"{metric.capitalize()} {name}"
    if frame.empty:
        return no_matches()
    if group is None:
        valid = values.dropna()
        if valid.empty:
            raise ValueError(f"No usable numeric values in {name}.")
        score = getattr(valid, method)()
        if not math.isfinite(score):
            raise ValueError("The result exceeds the supported numeric range.")
        return dict(result, answer=f"{label} · {display(score)}",
                    note=f"Used {len(valid):,} numeric values. Missing and infinite values are excluded.")

    key = column(frame, group)
    valid = values.notna() & frame[key].notna()
    if not valid.any():
        raise ValueError("No complete pairs for those columns.")
    grouped = values[valid].groupby(frame.loc[valid, key], sort=False, observed=True)
    scores = getattr(grouped, method)().sort_values(ascending=ascending, kind="stable")
    if not scores.map(math.isfinite).all():
        raise ValueError("A group result exceeds the supported numeric range.")
    sizes = grouped.size()
    rows = [[display(k), display(v), str(sizes.loc[k])] for k, v in scores.head(LIMIT).items()]
    ties = int(scores.eq(scores.iloc[0]).sum())
    best = rows[0][0] if ties == 1 else f"{ties} groups tied"
    title = f"{best} · {rows[0][1]}" if ranked else f"{label} by {key}"
    note = f"Showing {len(rows)} of {len(scores):,} groups, " + ("lowest" if ascending else "highest")
    note += f" first. Used {valid.sum():,} rows with both values present."
    return dict(result, answer=title, headers=[str(key), label, "Rows"], rows=rows, note=note)
