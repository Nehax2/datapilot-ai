"""Limited English dataset questions. Only explicit pandas operations are allowed."""
import math
import re

import numpy as np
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


def clean(question):
    if not question.strip() or len(question) > 240:
        raise ValueError("Enter a question of up to 240 characters.")
    q = " ".join(question.casefold().split()).rstrip("?.")
    q = re.sub(r"^(?:please )?(?:what is |what's |show me |show |give me |find )?(?:the )?", "", q)
    q = re.sub(r"\s*(>=|<=|=|<|>)\s*", r" \1 ", q)
    q = re.sub(r"^(" + NOUN + r") with ", r"\1 where ", q)
    q = re.sub(r"^(how many " + NOUN + r") (?:have|with) ", r"\1 where ", q)
    q = re.sub(r"^(how many " + NOUN + r") are (?:there )?where ", r"\1 where ", q)
    return q


RANK = re.compile(r"which (.+?) has (?:the )?(highest|lowest) " + METRIC + r" (?:of )?(.+)")
COUNT = r"(?:how many |count (?:of )?|number of )" + NOUN
GROUP_COUNT = re.compile(COUNT + r"(?: are there| are)? (?:by|per|in each|for each) (.+)")


def measure_parts(query):
    rank = RANK.fullmatch(query)
    if rank:
        group, order, metric, field = rank.groups()
        return metric, field, group, order
    measure, sep, group = query.partition(" by ")
    match = re.fullmatch(METRIC + r" (?:of )?(.+)", measure)
    if match:
        return match[1], match[2], group if sep else None, ""
    return None


def resolve(frame, q, previous):
    """Return a complete query and an optional action on its winning group."""
    short = re.sub(r"^(?:(?:what|how) about |and |now )(?:the )?", "", q)
    if re.fullmatch(COUNT + r"(?: are there)?", q):
        return q, ""
    direction = re.fullmatch(r"(highest|lowest)(?: one)?", short)
    metric_change = re.fullmatch(METRIC + r"(?: instead)?", short)
    regroup = re.fullmatch(r"(?:group (?:it |them )?|break (?:it |them )?down )?by (.+)", short)
    count = re.fullmatch(r"how many(?: " + NOUN + r")?(?: are there| are)? (?:in |from |of )?(?:that (.+)|there|them|those rows)", short)
    rows = re.fullmatch(r"(?:those|these) (?:rows|records|students|houses)|them|(?:rows|students|records|houses) (?:in|from) that (.+)", short)
    if not (direction or metric_change or regroup or count or rows):
        return q, ""
    if not previous or len(previous) > 512:
        raise ValueError("Ask a complete question first, then try a follow-up.")
    query, sep, clause = previous.partition(" where ")
    suffix = sep + clause
    parts = measure_parts(query)
    if count or rows:
        action = "count" if count else "rows"
        reference = (count or rows).group(1)
        if parts and parts[3]:
            group = parts[2]
            if reference and reference != "group" and column(frame, reference) != column(frame, group):
                raise ValueError("That reference does not match the last group. Name the column explicitly.")
            return previous, action
        if reference or not clause:
            raise ValueError("First rank groups or ask for rows with a condition.")
        return ("count rows" if count else "rows") + suffix, ""
    if regroup and (GROUP_COUNT.fullmatch(query) or re.fullmatch(COUNT + r"(?: are there)?", query)):
        return "count rows by " + regroup[1] + suffix, ""
    if not parts:
        raise ValueError("First ask for a measure such as average score by department.")
    metric, field, group, order = parts
    if direction:
        if not group:
            raise ValueError("Specify a group first, for example average score by department.")
        order = direction[1]
    elif regroup:
        group = regroup[1]
    else:
        metric = metric_change[1]
    if order:
        return f"which {group} has the {order} {metric} {field}" + suffix, ""
    return f"{metric} {field}" + (f" by {group}" if group else "") + suffix, ""


VISUALIZE = re.compile(r"(?:visuali[sz]e|plot|chart|graph) (?:this|that|it|these results)")
CHART_HELP = "Ask for a grouped comparison, a distribution, or a relationship between two numeric columns."


def chart_column(frame, field):
    # Prefer the literal column name before trying a simple plural like “scores”.
    if field.endswith("s") and not any(normalize(c) == normalize(field) or
                                       normalize(c).startswith(normalize(field) + " ") for c in frame):
        field = field[:-1]
    return column(frame, field)


def numeric_plot(frame, query, result):
    hist = re.fullmatch(r"(?:distribution|histogram) (?:of |for )?(.+)", query)
    scatter = re.fullmatch(r"(?:relationship between |scatter ?plot (?:of |for |between )?)(.+?) (?:and|vs\.?|versus|against) (.+)", query)
    if not hist and not scatter:
        return None
    if hist:
        key = chart_column(frame, hist[1])
        values = numeric(frame[key]).dropna().to_numpy(dtype=float)
        if not len(values):
            raise ValueError(f"No usable values in {key} for a histogram.")
        bins = 1 if values.min() == values.max() else min(30, math.ceil(math.sqrt(len(values))))
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                counts, edges = np.histogram(values, bins=bins)
                if not (np.diff(edges) > 0).all():
                    raise ValueError
        except (ArithmeticError, ValueError, IndexError) as exc:
            raise ValueError("These values are too large or too close together to bin reliably.") from exc
        rows = [[display(edges[i]), display(edges[i+1]), str(n)] for i, n in enumerate(counts)]
        return dict(result, answer=f"Distribution of {key}",
                    note=f"{len(values):,} finite values in {bins} bins. Only the last bin includes its upper edge.",
                    headers=["From", "To", "Rows"], rows=rows,
                    chart={"kind": "histogram", "xLabel": str(key), "yLabel": "Rows",
                           "edges": edges.tolist(), "y": counts.tolist()})

    x, y = (chart_column(frame, field) for field in scatter.groups())
    if x == y:
        raise ValueError("Choose two different numeric columns.")
    pairs = pd.concat([numeric(frame[x]), numeric(frame[y])], axis=1).dropna().astype(float)
    n = len(pairs)
    if n < 2:
        raise ValueError("A scatter plot needs at least two complete numeric pairs.")
    with np.errstate(all="ignore"):
        r = pairs[x].corr(pairs[y]) if pairs[x].nunique() > 1 and pairs[y].nunique() > 1 else None
    corr = display(float(r)) if r is not None and math.isfinite(r) else "undefined"
    shown = pairs.sample(1500, random_state=42) if n > 1500 else pairs
    return dict(result, answer=f"{x} vs {y}",
                note=f"Showing {len(shown):,} of {n:,} complete pairs. Pearson r across all pairs is {corr}. Correlation does not establish causation.",
                chart={"kind": "scatter", "xLabel": str(x), "yLabel": str(y),
                       "x": shown[x].tolist(), "y": shown[y].tolist()})


def ask(frame, question, previous=""):
    from .ask_insights import insights, topic_for

    original = clean(question)
    topic = topic_for(original)
    related = re.fullmatch(r"(?:related to|correlated with|relationships? (?:with|for)) (.+)", original)
    if topic or related:
        from backend.app.visualizations.explorer import explore

        report = explore(frame)
        focus = None
        if related:
            focus = str(column(frame, related[1]))
            eligible = [c["name"] for c in report["columns"] if c["role"] == "numeric"][:8]
            if focus not in eligible:
                raise ValueError("Choose one of the first eight varying numeric columns, excluding likely IDs.")
            topic = "Relationships"
        title = topic if focus is None else f"Relationships with {focus}"
        return dict(answer=title, note="Based on the current dashboard selection.", scope=len(frame),
                    matched=len(frame), condition="", headers=[], rows=[], context="", topic=title,
                    followups=[], followup=False, insights=insights(frame, report, topic, focus))

    repeat = bool(VISUALIZE.fullmatch(original))
    # A drill-down shares its parent ranking for follow-ups, but is not itself a ranking.
    drill = previous.startswith("@group ")
    previous = previous.removeprefix("@group ")
    if repeat and (not previous or drill):
        raise ValueError("Start with a chartable result. " + CHART_HELP)
    request = previous if repeat else original
    request = re.sub(r"^(?:plot|draw|create|make|visuali[sz]e|graph) (?:me )?(?:the )?", "", request)
    request = re.sub(r"^an? (?=(?:bar chart|bar graph|histogram|scatter))", "", request)
    bar = re.match(r"^bar (?:chart|graph) (?:of |for |showing )?", request)
    if bar:
        request = request[bar.end():]
    if re.fullmatch(r".+? (?:vs\.?|versus|against) .+", request) and not request.startswith(("scatter", "relationship")):
        request = "scatter plot " + request
    q, action = resolve(frame, request, previous)
    context = ("@group " if action else "") + q
    if len(context) > 512:
        raise ValueError("Start a shorter question.")
    answer = execute(frame, q, action)
    bars = answer.pop("_bars", None)
    if bars and (repeat or bar or request != original):
        answer["chart"] = {"kind": "bar", "x": [row[0] for row in answer["rows"]],
                           "y": bars, "xLabel": answer["headers"][0], "yLabel": answer["headers"][1]}
    if (repeat or bar or request != original) and (not answer.get("chart") or (bar and not bars)):
        raise ValueError(CHART_HELP)
    query, _, clause = q.partition(" where ")
    parts = measure_parts(query)
    suggestions = []
    if parts:
        metric, field, group, order = parts
        if group:
            suggestions.append("What about the lowest?" if order != "lowest" else "What about the highest?")
        suggestions.append("What about the median?" if metric != "median" else "What about the average?")
    if answer.get("focus"):
        suggestions.extend(["How many rows are in that group?", "Show those rows"])
    elif clause and not (parts and parts[3]):
        suggestions.extend(["How many of them?", "Show those rows"])
    if bars and "chart" not in answer:
        suggestions.append("Visualize this")
    return dict(answer, context=context, topic=q, followups=suggestions,
                followup=bool(repeat or action or q != request))


def execute(frame, q, action):
    query, _, clause = q.partition(" where ")
    result = {"scope": len(frame), "condition": "", "headers": [], "rows": []}
    if clause:
        frame, result["condition"] = condition(frame, clause)
    result["matched"] = len(frame)

    def no_matches():
        return dict(result, answer="No matching rows.", note="Try a different value or reset the filters.")

    plot = numeric_plot(frame, query, result)
    if plot is not None:
        return plot

    grouped_count = GROUP_COUNT.fullmatch(query)
    if grouped_count:
        key = column(frame, grouped_count.group(1))
        if frame.empty:
            return no_matches()
        counts = frame[key].dropna().value_counts()
        if counts.empty:
            raise ValueError(f"No values available for {key}.")
        rows = [[display(k), str(v)] for k, v in counts.head(LIMIT).items()]
        return dict(result, answer=f"Rows by {key}", _bars=counts.head(LIMIT).astype(int).tolist(), headers=[str(key), "Rows"], rows=rows,
                    note=f"Showing {len(rows)} of {len(counts):,} groups. Missing group values are excluded.")

    if re.fullmatch(COUNT + r"(?: are there)?(?: in (?:the |this )?dataset)?", query):
        return dict(result, answer=f"{len(frame):,} rows", note="Each matching record counts once.")

    if re.fullmatch(NOUN, query):
        if frame.empty:
            return no_matches()
        return preview(frame, result)

    if query in ("missing values", "missing values by column", "which columns have missing values"):
        counts = frame.isna().sum().sort_values(ascending=False)
        rows = [[str(k), str(v)] for k, v in counts.items() if v]
        return dict(result, answer=f"{counts.sum():,} missing cells", _bars=[int(row[1]) for row in rows], headers=["Column", "Missing"],
                    rows=rows, note="Only columns with missing values appear below.")

    parts = measure_parts(query)
    if not parts:
        raise ValueError(HELP)
    metric, field, group, order = parts
    ascending = order == "lowest"
    ranked = bool(order)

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
    if ranked and ties == 1:
        result["focus"] = f"{key} = {rows[0][0]}"
    if action:
        if ties != 1:
            raise ValueError("Several groups tied. Use a full question naming the group you want.")
        # Match by the original value, never by a rounded or truncated display label.
        selected = frame.loc[frame[key].eq(scores.index[0]).fillna(False)]
        result["condition"] = " · ".join(filter(None, [result["condition"], result["focus"]]))
        result["matched"] = len(selected)
        result["note"] = (f"{len(selected):,} rows in this group. "
                          f"{sizes.loc[scores.index[0]]:,} had a usable {name} for the ranking.")
        if action == "count":
            return dict(result, answer=f"{len(selected):,} rows")
        return preview(selected, result)
    best = rows[0][0] if ties == 1 else f"{ties} groups tied"
    title = f"{best} · {rows[0][1]}" if ranked else f"{label} by {key}"
    note = f"Showing {len(rows)} of {len(scores):,} groups, " + ("lowest" if ascending else "highest")
    note += f" first. Used {valid.sum():,} rows with both values present."
    return dict(result, answer=title, _bars=scores.head(LIMIT).tolist(), headers=[str(key), label, "Rows"], rows=rows, note=note)


def preview(frame, result):
    rows = [[display(v) for v in row] for row in frame.head(LIMIT).itertuples(index=False, name=None)]
    note = f"Showing the first {len(rows)} in file order. A dash marks a missing value."
    return dict(result, answer=f"{len(frame):,} matching rows", headers=list(map(str, frame.columns)),
                rows=rows, note=(result.get("note", "") + " " + note).strip())
