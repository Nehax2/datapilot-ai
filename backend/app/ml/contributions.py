"""Local contributions relative to one fixed training-derived reference row."""
from math import comb, fsum, isclose, isfinite

import numpy as np
import pandas as pd


def allocate(n, score):
    """Average marginal changes over orders, exactly for up to eight changed inputs."""
    if n <= 8:
        scores = score(list(range(1 << n)))
        parts = []
        for j in range(n):
            bit = 1 << j
            parts.append(fsum((scores[m | bit] - scores[m]) / (n * comb(n - 1, m.bit_count()))
                              for m in range(1 << n) if not m & bit))
        return scores[0], scores[-1], parts, 0

    # Pair each random order with its reverse. Python ints support all 100 columns.
    rng = np.random.default_rng(42)
    paths = []
    masks = [0]
    for _ in range(8):
        order = rng.permutation(n).tolist()
        for path in (order, order[::-1]):
            paths.append(path)
            mask = 0
            for j in path:
                mask |= 1 << j
                masks.append(mask)
    scores = score(masks)
    effects = [[] for _ in range(n)]
    for i, path in enumerate(paths):
        previous = scores[0]
        for k, j in enumerate(path):
            current = scores[i*n + k + 1]
            effects[j].append(current - previous)
            previous = current
    return scores[0], scores[-1], [fsum(p)/len(paths) for p in effects], len(paths)


def explain_row(fields, transformer, model, row, prediction):
    reference = {f["name"]: f["default"] for f in fields}
    changed = [k for k in reference if row[k] != reference[k]]
    label = prediction["value"] if "probabilities" in prediction else None
    if label is not None:
        index = next(i for i, p in enumerate(prediction["probabilities"]) if p["label"] == label)
        actual = prediction["probabilities"][index]["probability"]
    else:
        actual = prediction["value"]

    def score(masks):
        values = []
        for start in range(0, len(masks), 128):
            batch = [dict(reference, **{k: row[k] for j, k in enumerate(changed) if mask & (1 << j)})
                     for mask in masks[start:start+128]]
            matrix = transformer.transform(pd.DataFrame(batch))
            scores = model.predict(matrix) if label is None else model.predict_proba(matrix)[:, index]
            values.extend(map(float, scores))
        if not all(map(isfinite, values)):
            raise ValueError("Non-finite prediction in an intermediate scenario.")
        return values

    base, end, parts, orders = allocate(len(changed), score) if changed else (actual, actual, [], 0)
    if not (all(map(isfinite, parts)) and isclose(actual, end, abs_tol=1e-9)
            and isclose(fsum([base, *parts]), actual, abs_tol=1e-9)):
        raise ValueError("The contributions could not be reconciled.")
    items = [{"name": name, "reference": reference[name], "input": row[name], "effect": effect}
             for name, effect in zip(changed, parts)]
    return {"label": label, "base": base, "actual": actual, "orders": orders,
            "items": sorted(items, key=lambda item: -abs(item["effect"]))}
