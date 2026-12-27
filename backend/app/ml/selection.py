"""Resolve predictor exclusions by original upload position, after row filters."""
import json


def select_inputs(frame, target, excluded):
    width = frame.shape[1]
    if not 0 <= target < width:
        raise ValueError("Choose an available target column.")
    if len(excluded) > 4096:
        raise ValueError("Predictor selection is too large.")
    try:
        indices = json.loads(excluded)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid predictor selection.") from exc
    if (not isinstance(indices, list) or len(indices) > width
            or any(type(i) is not int or not 0 <= i < width or i == target for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Choose distinct predictor columns and keep the target.")
    if not indices:
        return frame, target, []
    if len(indices) == width - 1:
        raise ValueError("Keep at least one predictor.")
    kept = [i for i in range(width) if i not in indices]
    names = [str(frame.columns[i]) for i in sorted(indices)]
    return frame.iloc[:, kept], kept.index(target), names
