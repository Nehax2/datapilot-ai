"""Generate vector PDF reports in memory from the filtered explorer statistics."""
import json
from io import BytesIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from .explorer import explore

INK, GREEN, ORANGE = "#152E26", "#21735F", "#BD481D"
MUTED, PAPER, RULE = "#53675F", "#FAF8F2", "#DCE3DB"
W, H = A4
LEFT, RIGHT = 36, W - 36
SPAN = RIGHT - LEFT


def label(value):
    return str(value).replace("_", " ")


def number(value):
    return f"{value:,.6g}"


class Report:
    def __init__(self, name):
        self.buffer = BytesIO()
        self.c = Canvas(self.buffer, pagesize=A4)
        self.c.setTitle("DataPilot | Dataset report")
        self.c.setAuthor("DataPilot")
        self.name = name
        self.page()

    def text(self, x, y, value, size=10, color=INK, bold=False, width=SPAN, right=False):
        font = "Helvetica-Bold" if bold else "Helvetica"
        value = " ".join(str(value)[:500].split())
        if self.c.stringWidth(value, font, size) > width:
            while value and self.c.stringWidth(value + "...", font, size) > width:
                value = value[:-1]
            value += "..."
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        (self.c.drawRightString if right else self.c.drawString)(x, y, value)

    def rect(self, x, y, w, h, color, radius=0):
        self.c.setFillColor(HexColor(color))
        self.c.roundRect(x, y, w, h, radius, fill=1, stroke=0)

    def page(self):
        if hasattr(self, "y"):
            self.c.showPage()
        self.rect(0, 0, W, H, PAPER)
        self.rect(LEFT, H-43, 8, 15, ORANGE, 3)
        self.text(50, H-42, "DataPilot", 15, INK, True)
        self.text(RIGHT, H-41, self.name, 10, MUTED, width=365, right=True)
        self.rect(LEFT, 43, SPAN, 1, RULE)
        self.text(LEFT, 25, "DATASET REPORT", 8, GREEN, True)
        self.text(RIGHT, 25, f"{self.c.getPageNumber():02}", 9, INK, True, right=True)
        self.y = H-66

    def space(self, height):
        if self.y-height < 54:
            self.page()

    def heading(self, title):
        self.text(LEFT, self.y-16, title, 16, INK, True)
        self.y -= 29

    def paragraph(self, text):
        for line in simpleSplit(text[:1500], "Helvetica", 10, SPAN-12):
            self.space(15)
            self.rect(LEFT, self.y-14, 2, 15, ORANGE)
            self.text(LEFT+10, self.y-11, line, width=SPAN-12)
            self.y -= 15
        self.y -= 14

    def overview(self, data, total, filters):
        d = data["dashboard"]
        y = self.y-88
        self.rect(LEFT, y, SPAN, 88, INK, 13)
        self.text(53, y+57, "Dataset overview", 22, PAPER, True)
        self.text(53, y+25, f"{data['rows']:,} of {total:,} rows   /   {len(data['columns'])} columns", 12, PAPER)
        self.c.setFillColor(HexColor("#72B49B"))
        self.c.circle(490, y+55, 19, fill=1, stroke=0)
        self.c.setStrokeColor(HexColor("#FF965E"))
        self.c.setLineWidth(.8)
        for i in range(12):
            z = y+3+i*2
            self.c.bezier(315, z+5, 395, z+65, 455, z-30, RIGHT, z+38)
        self.y = y-10
        pct = d["completeness"]
        filled = ">99.99%" if 99.995 <= pct < 100 else f"{pct:.2f}%"
        metrics = [("Rows", f"{data['rows']:,}"), ("Missing cells", f"{data['missing']:,}"),
                   ("Cells filled", filled), ("Duplicate rows", f"{d['duplicate_rows']:,}")]
        for i, (key, value) in enumerate(metrics):
            x = LEFT+i*(SPAN+6)/4
            self.rect(x, self.y-55, (SPAN-18)/4, 55, "#EEEFE6", 8)
            self.text(x+10, self.y-18, key, 9, MUTED)
            self.text(x+10, self.y-41, value, 16, GREEN, True, width=105)
        self.y -= 66
        if not filters:
            self.paragraph("All rows included. No filters applied.")
        for field, value in filters:
            self.space(17)
            self.text(LEFT, self.y-11, field, 10, GREEN, True, width=190)
            self.text(LEFT+200, self.y-11, value, width=SPAN-200)
            self.y -= 17
        self.y -= 10

    def ranks(self, spec):
        missing = spec["chart"] == "missing_values"
        rows = sorted(zip(spec["x"], spec["y"]), key=lambda row: -row[1])
        self.space(94+17*min(5, len(rows)))
        title = "Missing values" if missing else label(spec["columns"][0])
        self.heading(title + ("  /  Top 5" if len(rows)>5 else ""))
        for name, n in rows[:5]:
            self.text(LEFT, self.y-8, label(name) if missing else name, width=154)
            self.rect(200, self.y-7, 296, 7, RULE, 3)
            length = 296*n/rows[0][1]
            self.rect(200, self.y-7, length, 7, "#D89A25" if missing else GREEN, min(length/2, 3))
            self.text(RIGHT, self.y-8, f"{n:,}", 10, INK, True, width=58, right=True)
            self.y -= 17
        self.paragraph(spec["insight"])

    def grouped_plot(self, spec):
        data = spec["grouped"]
        groups = data["groups"]
        self.space(270)
        self.heading(f"{label(data['measure'])} by {label(data['key'])}")
        self.text(LEFT, self.y, f"{spec['valid']:,} complete pairs. Boxes show the middle 50%. "
                  "Orange marks the median. Whiskers span the full range.", 9, MUTED)
        low = min(g["minimum"] for g in groups)
        high = max(g["maximum"] for g in groups)
        bottom = self.y - 128
        for i in range(3):
            y = bottom + 55*i
            self.rect(100, y, 450, .6, RULE)
            self.text(92, y-3, number(low+(high-low)*i/2), 8, MUTED, width=56, right=True)
        step = 450 / len(groups)
        w = min(56, step*.55)
        for i, group in enumerate(groups):
            x = 100 + step*(i+.5)
            a, q1, med, q3, b = [bottom + 110*(group[k]-low)/(high-low)
                                 for k in ("minimum", "q1", "median", "q3", "maximum")]
            self.rect(x-.5, a, 1, b-a, GREEN)
            for y in (a, b):
                self.rect(x-w/4, y, w/2, 1, GREEN)
            self.rect(x-w/2, q1, w, q3-q1, GREEN)
            self.rect(x-w/2, med-1, w, 2, ORANGE)
            for j, text in enumerate((group["level"], f"n={group['count']:,}")):
                offset = min(step*.7, self.c.stringWidth(text, "Helvetica", 8))/2
                self.text(x-offset, bottom-13-11*j, text, 8, MUTED, width=step*.7)
        self.y = bottom-35
        self.paragraph(spec["insight"])

    def plot(self, spec):
        if spec.get("grouped"):
            return self.grouped_plot(spec)
        scatter = spec["chart"] == "scatter"
        self.space(270)
        self.heading(" vs ".join(map(label, spec["columns"])))
        n = spec["valid"]
        if scatter:
            xs, ys = spec["x"], spec["y"]
            info = f"{n:,} complete pairs  /  {len(xs):,} plotted  /  Vertical axis: {label(spec['columns'][1])}"
        else:
            xs, ys = spec["edges"], spec["y"]
            info = f"{n:,} valid rows  /  Vertical axis: rows per interval"
        self.text(LEFT, self.y, info, 9, MUTED)
        low, high = (min(ys), max(ys)) if scatter else (0, max(ys))
        bottom = self.y-128
        for i in range(3):
            if not scatter and i == 1 and high % 2:
                continue
            y = bottom+55*i
            self.rect(100, y, 450, .6, RULE)
            self.text(92, y-3, number(low+(high-low)*i/2), 8, MUTED, width=56, right=True)
        lo, hi = min(xs), max(xs)
        for i in range(3):
            self.text(100+i*225, bottom-14, number(lo+(hi-lo)*i/2), 8, MUTED, right=i==2)
        if scatter:
            self.c.saveState()
            self.c.setFillColor(HexColor(GREEN))
            self.c.setFillAlpha(.38 if n>200 else .8)
            for x, y in zip(xs, ys):
                self.c.circle(100+450*(x-lo)/(hi-lo or 1), bottom+110*(y-low)/(high-low or 1),
                              1.65, fill=1, stroke=0)
            self.c.restoreState()
        else:
            w = 450/len(ys)
            for i, count in enumerate(ys):
                self.rect(100+w*i, bottom, w-1, 110*count/high, "#E76B32")
        self.y = bottom-24
        self.paragraph(spec["insight"])

    def table(self, title, note, keys, rows):
        if not rows:
            return
        def header():
            self.heading(title)
            self.text(LEFT, self.y, note, 9, MUTED)
            self.y -= 11
            row(keys, True)
        def row(values, bold=False):
            self.rect(LEFT, self.y-21, SPAN, 21 if bold else .5, INK if bold else RULE)
            self.text(LEFT+6, self.y-14, values[0], 9, PAPER if bold else INK, bold, 210)
            for i, value in enumerate(values[1:]):
                self.text(RIGHT-6-75*(len(values)-2-i), self.y-14, value, 9, PAPER if bold else GREEN,
                          bold, width=70, right=True)
            self.y -= 21
        self.space(61 + 21*len(rows) if len(rows) <= 28 else 86)
        header()
        for values in rows:
            if self.y < 76:
                self.page()
                header()
            row(values)
        self.y -= 21


def make_report(name, frame, subset, filters, selection):
    data = explore(subset)
    groups = data["dashboard"]["groups"]
    chosen = json.loads(selection)
    if not isinstance(chosen, dict) or any(type(i) is not int or i not in groups.get(k, [])
                                          for k, i in chosen.items()):
        raise ValueError("Invalid selection")
    report = Report(name)
    applied = [(label(frame.columns[i]), "(Missing)" if j == -1 else str(frame.iloc[:, i].dropna().unique()[j]))
               for i, j in json.loads(filters)]
    report.overview(data, len(frame), applied)
    specs = data["recommendations"]
    for kind, indices in groups.items():
        spec = specs[chosen.get(kind, indices[0])]
        if kind in ("bar", "missing_values"):
            report.ranks(spec)
        else:
            report.plot(spec)
    if not groups:
        report.paragraph("No eligible charts for this selection. Check for constant or identifier columns.")
    boxes, pairs = [], []
    for spec in specs:
        if "box" in spec:
            b = spec["box"]
            boxes.append([label(spec["columns"][0]), number(b["q1"]), number(b["median"]),
                          number(b["q3"]), str(b["outlier_count"])])
        if spec["chart"] == "scatter":
            values = ["n/a" if spec[k] is None else f"{spec[k]:.3f}" for k in ("pearson", "spearman")]
            pairs.append([" / ".join(map(label, spec["columns"])), *values, f"{spec['valid']:,}"])
    report.table("Outlier summary", "Numeric columns with at least four valid values. Flags use 1.5 × IQR. All values retained.",
                 ["Column", "Q1", "Median", "Q3", "Flagged"], boxes)
    report.table("Correlations", "Eligible pairs among the first eight numeric columns. Correlation does not establish causation.",
                 ["Pair", "Pearson", "Spearman", "Rows"], pairs)
    report.c.save()
    return report.buffer.getvalue()
