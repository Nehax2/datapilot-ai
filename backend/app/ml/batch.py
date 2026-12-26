"""Score new CSV records without fitting or reading the holdout."""
import csv
import io
from math import isfinite

import numpy as np
import pandas as pd

from scipy.sparse import issparse

from backend.app.ml.prediction import get_predictor, outside_target, validate_row

MAX_ROWS = 5000


def _inputs(fields, record):
    inputs = {}
    for field in fields:
        name = field["name"]
        value = record[name]
        if (field["kind"] == "category" and value.startswith("'")
                and value not in field["choices"] and value[1:] in field["choices"]
                and value[1:].lstrip().startswith(tuple("=+@-＝＋＠－"))):
            value = value[1:]
        if not value.strip():
            raise ValueError(f"Missing value for {name}.")
        if field["kind"] == "number":
            try:
                value = float(value)
            except ValueError:
                raise ValueError(f"Enter a number for {name}.") from None
            if abs(value) > 1e100:
                raise ValueError(f"Check the magnitude of {name}.")
        inputs[name] = value
    return validate_row(fields, inputs)


def batch_predict(key, content):
    fields, transformer, model, bounds = get_predictor(key)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Save the file as a UTF-8 CSV.") from None
    if "\x00" in text:
        raise ValueError("Upload a UTF-8 CSV without null characters.")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header = next(reader, [])
    if not header or len(header) > 100 or any(not h.strip() for h in header):
        raise ValueError("Provide a header with 1 to 100 named columns.")
    if len(set(header)) != len(header):
        raise ValueError("Each column name must be unique.")
    columns = header.copy()
    for field in fields:
        name = field["name"]
        if (name not in header and name.lstrip().startswith(tuple("=+@-＝＋＠－"))
                and "'"+name in header):
            columns[header.index("'"+name)] = name
    missing = [f["name"] for f in fields if f["name"] not in columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    labels = [str(c) for c in getattr(model, "classes_", [])]
    extra = ["Prediction", "Status", "Notes", *["Probability "+c for c in labels]]
    used = set(header)
    for i, title in enumerate(extra):
        while title in used:
            title = "DataPilot " + title
        used.add(title)
        extra[i] = title
    rows, valid, positions = [], [], []
    for values in reader:
        if not values:
            continue
        if len(rows) >= MAX_ROWS:
            raise ValueError("Split the CSV into files of at most 5,000 rows.")
        if len(values) != len(header):
            raise ValueError(f"Data row {len(rows)+1} has the wrong number of columns.")
        result = ["", "Skipped", "", *([""] * len(labels))]
        rows.append([values, result])
        try:
            row, outside = _inputs(fields, dict(zip(columns, values)))
        except ValueError as exc:
            result[2] = str(exc)[:250]
            continue
        valid.append(row)
        positions.append((result, outside))
    if not rows:
        raise ValueError("Add at least one data row below the header.")

    counts = {"ok": 0, "warning": 0, "skipped": len(rows)}
    for start in range(0, len(valid), 256):
        with np.errstate(over="raise", invalid="raise"):
            x = transformer.transform(pd.DataFrame(valid[start:start+256]))
            chunk = positions[start:start+256]
            if hasattr(model, "estimators_") or hasattr(model, "tree_"):
                # Tree estimators cast transformed features to float32.
                too_large = abs(x) > np.finfo(np.float32).max
                mask = (too_large.getnnz(axis=1) if issparse(x) else too_large.sum(axis=1)) == 0
                for keep, (result, _) in zip(mask, chunk):
                    if not keep:
                        result[2] = "Numeric input too extreme for this model."
                if not mask.any():
                    continue
                x = x[mask]
                chunk = [entry for keep, entry in zip(mask, chunk) if keep]
            predictions = model.predict(x)
            probabilities = model.predict_proba(x) if labels else None
        for i, value in enumerate(predictions):
            result, outside = chunk[i]
            notes = []
            if outside:
                notes.append("Outside training range: " + ", ".join(outside)[:240])
            if labels:
                if not np.isfinite(probabilities[i]).all():
                    result[2] = "Invalid probabilities."
                    continue
                result[3:] = list(map(float, probabilities[i]))
                result[0] = str(value)
            else:
                if not isfinite(value):
                    result[2] = "Invalid prediction."
                    continue
                result[0] = float(value)
                if outside_target(value, bounds):
                    notes.append("Prediction outside training target range")
            result[1:3] = ["Warning" if notes else "OK", ". ".join(notes)]
            counts[result[1].lower()] += 1
            counts["skipped"] -= 1
    return {"header": header + extra, "rows": rows, **counts}
