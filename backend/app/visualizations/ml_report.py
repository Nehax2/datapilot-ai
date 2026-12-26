"""Render an ML results snapshot. No access to uploads, fitted models or holdouts."""
from math import isfinite

from reportlab.lib.colors import HexColor

from .pdf_report import Report, LEFT as L, RIGHT as R, SPAN, PAPER, INK, GREEN, ORANGE, MUTED, RULE

MINT = "#A7E6CC"


def num(v):
    if type(v) not in (int, float) or not isfinite(v) or abs(v) > 1e150:
        raise ValueError
    return f"{v:,.5g}"


def metric(v, classification):
    if classification:
        if not 0 <= v <= 1:
            raise ValueError
        return f"{v:.2%}"
    return num(v)


def line(items):
    return ", ".join(str(s) for s in items[:100]) or "None"


class MLReport(Report):
    def page(self):
        super().page()
        self.rect(L, 20, 150, 16, PAPER)
        self.text(L, 25, "MACHINE LEARNING REPORT", 8, GREEN, True)
        self.text(R-32, 25, "DataPilot   /   Model evaluation", 8, MUTED, right=True)

    def title(self, title, sub):
        self.rect(L, 703, SPAN, 77, INK, 12)
        self.text(52, 755, sub, 10, MINT, True, 478)
        self.text(52, 724, title, 21, PAPER, True, 478)

    def heading_at(self, y, title):
        self.rect(L, y-2, 4, 14, ORANGE, 2)
        self.text(L+11, y, title, 14, INK, True, SPAN-12)

    def pair(self, y, key, value):
        self.text(L, y, key, 9, MUTED, True, 130)
        self.text(L+136, y, value, 9, INK, width=SPAN-136)

    def summary(self, d, final, chosen, cls):
        p = d["prep"]
        baseline = final["baseline"]
        selected = final["selected"]
        same = baseline["name"] == selected["name"]
        primary, secondary = ("Accuracy", "Macro F1") if cls else ("MAE", "RMSE")
        self.title(d["target"], f"FINAL TEST    /    {d['task'].upper()}    /    {selected['name']}")
        for i, (key, value) in enumerate([
                ("Training rows", f"{final['training_rows']:,}"), ("Test rows", f"{final['test_rows']:,}"),
                (primary, metric(selected["metrics"][0], cls)),
                (secondary, metric(selected["metrics"][1], cls))]):
            x = L + i*133
            self.rect(x, 634, 124, 57, "#E4EFE7", 8)
            self.text(x+10, 672, key, 9, MUTED)
            self.text(x+10, 647, value, 15, GREEN, True, 107)
        self.heading_at(606, "How did the final model perform?")
        for i, row in enumerate([None, baseline] if same else [None, baseline, selected]):
            y = 582-23*i
            cells = (["Predictor", primary, secondary, "Correct" if cls else "R²"] if row is None else
                     [row["name"], *[metric(v, cls) for v in row["metrics"]],
                      str(row["correct"]) if cls else ("Undefined" if row["r2"] is None else num(row["r2"]))])
            for j, (x, cell) in enumerate(zip([L, 342, 458, R], cells)):
                self.text(x, y, cell, 10, GREEN if row is selected else INK, row is not baseline,
                          190 if not j else 98, bool(j))
            self.rect(L, y-7, SPAN, 0.6, RULE)
        delta = (selected["metrics"][0]-baseline["metrics"][0])*(1 if cls else -1)
        if same:
            conclusion = "The final predictor is the baseline. It gives the same prediction for every row."
        elif not delta:
            conclusion = f"The model matched the baseline on test {primary.lower()}."
        else:
            amount = f"{abs(delta)*100:.2f} percentage points" if cls else num(abs(delta))
            direction = "higher" if (delta > 0) == cls else "lower"
            conclusion = f"Test {primary.lower() if cls else primary} was {amount} {direction} than the baseline. "
            conclusion += "The model performed better." if delta > 0 else "The baseline performed better."
        if not same and cls and delta:
            conclusion = f"The model classified {selected['correct']:,} of {final['test_rows']:,} test rows correctly. Accuracy was {amount} {direction} than the baseline."
        self.y = 516
        self.paragraph(conclusion)
        self.text(L, 476, "Accuracy counts correct predictions. Macro F1 gives each class equal weight." if cls else
                  "MAE is the average absolute error in target units. RMSE gives more weight to large errors.", 9, MUTED)
        self.heading_at(443, "Dataset and preprocessing")
        self.pair(421, "Data used", f"{d['rows']:,} of {d['total']:,} rows   /   {d['columns']} columns   /   {p['excluded_rows']} targets excluded")
        self.pair(402, "Filters", line(d["filters"]))
        self.pair(383, "Holdout", ("Stratified by class" if cls else "Random split") + "   /   20% reserved for testing")
        self.pair(364, "Median fill and scaling", line(p["numeric"]))
        self.pair(345, "Mode fill and one-hot", line(p["categorical"]))
        self.pair(326, "Skipped predictors", line([s["column"] for s in p["skipped"]]))
        self.pair(307, "Transformed features", f"{p['output_features']}   /   Filled cells in training {p['training_imputed']:,}, in test {p['test_imputed']:,}")
        self.heading_at(274, "Validation comparison")
        self.text(L, 254, f"{d['fit_rows']:,} fitting rows   /   {d['validation_rows']:,} validation rows   /   " +
                  ("Baseline predicts the most frequent class." if cls else "Baseline predicts the median."), 9, MUTED)
        maximum = 1 if cls else max(m["metrics"][0] for m in d["models"]) or 1
        for x, title in [(L,"Model"), (205,"Higher is better" if cls else "Lower is better"), (448,primary), (R,secondary)]:
            self.text(x, 231, title, 9, MUTED, True, right=x>205)
        for i, m in enumerate(d["models"]):
            y = 209-22*i
            color = GREEN if m is chosen else INK
            a, b = m["metrics"]
            self.text(L, y, m["name"], 10, color, m is chosen, 163)
            self.rect(205, y+1, 151, 6, RULE, 3)
            self.rect(205, y+1, 151*a/maximum, 6, ORANGE if not i else GREEN)
            self.text(448, y, metric(a, cls), 9, color, True, 85, True)
            self.text(R, y, metric(b, cls), 9, color, True, 99, True)
        self.text(L, 85, "The final model and preprocessing were refitted on all training rows after selection.", 9, MUTED)
        self.text(L, 68, "The test set has been used. Evaluate future changes on fresh data.", 9, INK, True)

    def scatter(self, detail):
        actual, predicted = detail["actual"], detail["predicted"]
        if not 0 < len(actual) == len(predicted) <= 600:
            raise ValueError
        for value in actual+predicted:
            num(value)
        low, high = min(actual+predicted), max(actual+predicted)
        residual = [a-b for a, b in zip(actual, predicted)]
        limit = max(map(abs, residual)) or 1
        if low == high:
            low, high = low-1, high+1
        for i, (xs, ys, title) in enumerate([(actual,predicted,"Actual vs predicted"),
                                             (predicted,residual,"Predicted vs residual")]):
            x = L+42+267*i
            bottom, top = (-limit,limit) if i else (low,high)
            self.text(x-42, 547, title, 11, INK, True)
            self.rect(x, 379, 203, 150, "#E5EEE8")
            for j in range(3):
                self.text(x-4, 376+j*75, f"{bottom+(top-bottom)*j/2:.3g}", 8, MUTED, width=39, right=True)
                self.rect(x, 379+j*75, 203, .5, RULE)
            self.text(x, 364, num(low), 8, MUTED)
            self.text(x+203, 364, num(high), 8, MUTED, right=True)
            self.c.setFillColor(HexColor(GREEN))
            for a, b in zip(xs, ys):
                self.c.circle(x+203*(a-low)/(high-low),379+150*(b-bottom)/(top-bottom),1.55,fill=1,stroke=0)
            self.c.setStrokeColor(HexColor(ORANGE))
            self.c.setDash(4,3)
            self.c.line(x,454 if i else 379,x+203,454 if i else 529)
            self.c.setDash()
        r2 = "undefined" if detail["r2"] is None else num(detail["r2"])
        self.text(L, 340, f"{len(actual)} points shown per plot. Dashed lines mark perfect predictions and zero residual. R² = {r2}.", 9, MUTED)

    def matrix(self, detail):
        labels, matrix = detail["labels"], detail["matrix"]
        n = len(labels)
        if not 2 <= n <= 20 or len(matrix) != n or any(len(r) != n for r in matrix):
            raise ValueError
        self.text(L, 547, "Confusion matrix    /    Rows are actual classes. Columns are predicted classes.", 10, INK, True)
        w, h = 382/n, 163/n
        if any(type(v) is not int or v < 0 for row in matrix for v in row):
            raise ValueError
        peak = max(map(max,matrix)) or 1
        for j, label in enumerate(labels):
            self.text(177+(j+.5)*w-3, 525, j+1, 8, MUTED, True)
            y = 517-(j+1)*h
            self.text(L, y+h/2-2, f"{j+1}. {label}", min(9,h*.8), INK, width=137)
            for k, count in enumerate(matrix[j]):
                x = 177+k*w
                self.rect(x, y, w-1, h-1, (MINT if count/peak>.45 else "#E1EBE5") if count else RULE)
                self.text(x+w*.66, y+h/2-2, count, min(10,h*.77), INK, j==k, w*.65, True)
        self.text(L, 336, "Column numbers follow the row labels. Bold diagonal counts are correct predictions.", 9, MUTED)

    def diagnostics(self, d, chosen, cls):
        detail = chosen["detail"]
        self.title(chosen["name"], "VALIDATION DIAGNOSTICS    /    "+d["target"])
        key = "accuracy" if cls else "MAE"
        self.heading_at(674, "Does performance hold up on unseen rows?")
        self.text(L, 650, f"Fitting {key}   {metric(detail['fit'],cls)}      /      Validation {key}   {metric(chosen['metrics'][0],cls)}", 11, GREEN, True)
        self.text(L, 627, "Possible overfitting. Performance fell on validation rows." if detail["large_gap"]
                  else "The fitting and validation gap did not trigger an overfitting warning.", 10, ORANGE if detail["large_gap"] else INK, True)
        self.text(L, 608, "Screening rule   /   " + ("Accuracy drops by at least 10 percentage points." if cls else
                  "MAE increases by more than 25% from fitting to validation."), 9, MUTED)
        self.text(L, 586, f"All validation metrics use {d['validation_rows']:,} rows. These charts use the model before final refitting.", 9, MUTED)
        if cls and sum(map(sum,detail["matrix"])) != d["validation_rows"]:
            raise ValueError
        (self.matrix if cls else self.scatter)(detail)
        self.heading_at(304, "Feature importance")
        imp = d.get("importance")
        if imp:
            if (imp["model"],imp["target"],imp["task"],imp["validation_rows"]) != (chosen["name"],d["target"],d["task"],d["validation_rows"]):
                raise ValueError
            features = imp["features"]
            if not 1 <= len(features) <= 100:
                raise ValueError
            self.text(L, 284, f"Top {min(6,len(features))} of {len(features)} inputs by mean " +
                      ("accuracy loss in percentage points" if cls else "increase in MAE") +
                      f" over {imp['repeats']} shuffles. SD measures variation.", 9, MUTED)
            for row in features:
                num(row["mean"])
            scale = max(abs(r["mean"]) for r in features) or 1
            for i, row in enumerate(features[:6]):
                y = 260-19*i
                mean = row["mean"]
                length = 92*mean/scale
                self.text(L, y, row["column"], 9, INK, True, 165)
                self.rect(310, y-2, 1, 13, MUTED)
                self.rect(310+min(0,length), y+1, abs(length), 6, GREEN if mean>0 else ORANGE)
                self.text(472, y, num(mean), 9, INK, True, 67, True)
                self.text(R, y, "SD "+num(row["spread"]), 8, MUTED, False, 80, True)
            self.text(L, 143, "Positive values mean shuffling hurt performance. Related inputs can mask each other. This does not show causation.", 8.7, MUTED)
        else:
            self.y = 277
            self.paragraph("The baseline makes a constant prediction and ignores all features." if chosen is d["models"][0] else
                           "Importance was not calculated for this model. Select the final model under Inspect model, calculate feature importance, then download the report again.")
        self.heading_at(111, "Limits of this estimate")
        self.y = 99
        baseline = d["models"][0]["metrics"][0]
        win = (chosen["metrics"][0]-baseline)*(1 if cls else -1)>0
        note = "Results can vary across splits." if win or chosen is d["models"][0] else "This model did not beat the validation baseline. Treat feature rankings cautiously."
        self.paragraph(note+" Random splitting assumes independent rows. Repeated subjects or time-ordered data may require a different split.")


def render(snapshot):
    d = snapshot
    final = d["final"]
    if d["task"] not in ("classification","regression") or len(d["models"]) != 5:
        raise ValueError
    if any((s["target"],s["task"]) != (d["target"],d["task"]) for s in [d["prep"], final]):
        raise ValueError
    if (d["fit_rows"]+d["validation_rows"] != final["training_rows"]
            or d["reserved_rows"] != final["test_rows"]
            or d["prep"]["training_rows"] != final["training_rows"]
            or d["prep"]["test_rows"] != final["test_rows"]):
        raise ValueError
    if (d["rows"] != final["training_rows"] + final["test_rows"] + d["prep"]["excluded_rows"]
            or d["total"] < d["rows"] or d["models"][0]["name"] != final["baseline"]["name"]):
        raise ValueError
    for row in [*d["models"], final["selected"], final["baseline"]]:
        if len(row["metrics"]) != 2:
            raise ValueError
        for value in row["metrics"]:
            num(value)
            if value < 0:
                raise ValueError
    chosen = next(m for m in d["models"] if m["name"]==final["selected"]["name"])
    cls = d["task"]=="classification"
    report = MLReport(d["filename"])
    report.c.setTitle("DataPilot | Machine learning report")
    report.summary(d, final, chosen, cls)
    report.page()
    report.diagnostics(d, chosen, cls)
    report.c.save()
    return report.buffer.getvalue()
