"""Local, descriptive findings from the same selection and statistics as the dashboard."""

TOPICS = {
    "Key insights": {"insights", "key insights", "summarize this dataset", "summarize my data",
                     "what stands out", "what are the key insights", "insights and recommendations",
                     "what should i check next", "recommendations"},
    "Data quality": {"data quality", "check data quality", "are there any data quality issues",
                     "data quality issues", "check for missing values"},
    "Unusual values": {"outliers", "unusual values", "are there any outliers",
                       "are there any unusual values"},
    "Relationships": {"relationships", "strongest relationships", "strongest correlation",
                      "which columns are most correlated", "strongest relationship"},
}


def topic_for(text):
    return next((title for title, phrases in TOPICS.items() if text in phrases), None)


def readable(name):
    return name.replace("_", " ")


def insights(frame, report, topic="Key insights", focus=None):
    findings = []
    n = len(frame)
    specs = report["recommendations"]
    columns = report["columns"]
    numeric = [c["name"] for c in columns if c["role"] == "numeric"]
    overview = topic == "Key insights"

    def add(kind, title, evidence, advice, question=""):
        if len(question) > 240:
            question = ""
        findings.append(dict(kind=kind, title=title, evidence=evidence, advice=advice, question=question))

    if overview or topic == "Data quality":
        missing = report["missing"]
        dup = report["dashboard"]["duplicate_rows"]
        affected = int(frame.isna().any(axis=1).sum())
        if missing:
            peak = next(s for s in specs if s["chart"] == "missing_values")
            add("Quality", f"{missing:,} missing cells across {affected:,} rows", peak["insight"],
                "Check whether missing values cluster in a particular group before filling or dropping them.",
                "Bar chart of missing values")
        if dup:
            add("Quality", "Repeated records", f"{dup:,} of {n:,} rows repeat an earlier row in every column.",
                "Check whether each copy represents a separate event before removing it.")
        fixed = [readable(c["name"]) for c in columns if c["role"] == "constant"]
        if fixed:
            add("Quality", "Columns with one observed value",
                f"{len(fixed):,} {'column has' if len(fixed)==1 else 'columns have'} no variation among recorded values. Examples include " +
                ", ".join(fixed[:3]) + ".", "Check the active filters before excluding these columns.")
        infinite = sum(int(s.isin([float("inf"), float("-inf")]).sum())
                       for _, s in frame.select_dtypes(include="number").items())
        if infinite:
            add("Quality", "Infinite numeric values", f"Found {infinite:,} infinite entries.",
                "Check for divisions by zero or conversion errors. Numeric summaries exclude these entries.")
        if not (missing or dup or fixed or infinite):
            add("Quality", "Basic checks", f"No missing cells, exact duplicates or constant columns in {n:,} rows.",
                "Verify units, category labels and whether each row represents the intended observation.")

    if overview or topic == "Relationships":
        pairs = [s for s in specs if s["chart"] == "scatter" and s["valid"] >= 30
                 and s["pearson"] is not None and (focus is None or focus in s["columns"])]
        pairs.sort(key=lambda s: abs(s["pearson"]), reverse=True)
        if not pairs:
            add("Relationships", "Too little information for a comparison",
                "No eligible pair has 30 complete rows and variation in both columns.",
                "Check missing values and filters. The scan uses the first eight varying numeric columns.")
        for pair in pairs[:1 if overview else 3]:
            left, right = pair["columns"]
            r = pair["pearson"]
            direction = "positive" if r > 0 else "negative"
            strength = "Little linear association" if abs(r) < .1 else f"A {direction} linear association"
            add("Relationships", f"{readable(left)} and {readable(right)}",
                f"{strength} across {pair['valid']:,} complete pairs (Pearson r = {r:.4f}).",
                "Inspect the scatter plot for curves, clusters and extreme points. Correlation does not establish causation.",
                f"Scatter plot of {left} vs {right}")

    if overview or topic == "Unusual values":
        eligible = [s for s in specs if s["chart"] == "histogram" and s["valid"] >= 20
                    and s["box"]["q3"] > s["box"]["q1"]]
        flagged = [s for s in eligible if s["box"]["outlier_count"]]
        flagged.sort(key=lambda s: s["box"]["outlier_count"]/s["valid"], reverse=True)
        if not flagged:
            add("Outliers", "No values flagged" if eligible else "No eligible distributions",
                f"Checked {len(eligible)} of {len(numeric)} varying numeric columns using the 1.5 × IQR rule.",
                "Check expected ranges separately. This rule needs 20 finite values and a nonzero interquartile range.")
        for spec in flagged[:1 if overview else 5]:
            name = spec["columns"][0]
            box = spec["box"]
            count = box["outlier_count"]
            add("Outliers", f"{readable(name)} · {count:,} flagged",
                f"{count:,} of {spec['valid']:,} values ({count/spec['valid']:.2%}) fall outside the 1.5 × IQR limits. "
                f"The middle half spans {box['q1']:.5g} to {box['q3']:.5g}.",
                "Check the units and original records. Unusual observations can be genuine.",
                f"Plot the distribution of {name}")

    if overview:
        groups = [s for s in specs if s["chart"] == "bar" and s["valid"] >= 30]
        if groups:
            group = max(groups, key=lambda s: max(s["y"])/s["valid"])
            name = group["columns"][0]
            add("Categories", f"{readable(name)} breakdown", group["insight"],
                "Compare group sizes before interpreting differences in their averages.",
                f"Bar chart of count rows by {name}")

    return findings
