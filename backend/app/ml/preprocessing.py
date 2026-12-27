"""Build a supervised holdout and fit feature transforms on training rows only."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.visualizations.recommendations import recommend_charts
from .targets import target_profiles


@dataclass
class Prepared:
    transformer: ColumnTransformer
    train: object
    test: object
    y_train: pd.Series
    y_test: pd.Series
    summary: dict
    test_features: pd.DataFrame


def prepare(frame, target, task):
    frame, train_y, test_y = split_target(frame, target, task)
    return prepare_fold(frame, train_y, test_y, task)


def split_target(frame, target, task):
    if not 0 <= target < frame.shape[1]:
        raise ValueError("Choose an available target column.")
    frame = frame.copy()
    frame.columns = frame.columns.map(str)
    response = frame.iloc[:, [target]]
    profile = target_profiles(response, recommend_charts(response)["columns"])[0]
    if task not in profile["tasks"]:
        raise ValueError("Choose a supported task for this target.")
    name = frame.columns[target]
    y = frame[name].dropna()
    if pd.api.types.is_numeric_dtype(y):
        y = y[np.isfinite(y)]
    if len(y) < 10:
        raise ValueError("Select at least 10 rows with usable target values.")
    classify = task == "classification"
    if classify:
        if profile["smallest"] < 2 or profile["distinct"] > int(np.ceil(len(y)*.2)):
            raise ValueError("Too few examples for a stratified split. Include more rows for each class.")
        y = y.astype(str)
    else:
        y = y.astype(float)
    train_y, test_y = train_test_split(y, test_size=.2, random_state=42,
                                      stratify=y if classify else None)
    if classify and min(train_y.nunique(), test_y.nunique()) != y.nunique():
        raise ValueError("Some classes are missing from a split. Include more examples of rare classes.")

    return frame, train_y, test_y


def prepare_fold(frame, train_y, test_y, task):
    """Learn column roles and transformations from the fitting portion of this fold."""
    if train_y.nunique() < 2:
        raise ValueError("The training target is constant. Include more varied rows.")
    name = train_y.name
    classify = task == "classification"
    y = train_y.index.append(test_y.index)
    numeric, categories, skipped = [], [], []
    features = pd.DataFrame(index=y)
    for key in frame:
        if key == name:
            continue
        values = frame.loc[y, key]
        train = values.loc[train_y.index]
        role = recommend_charts(train.to_frame())["columns"][0]["role"]
        if role not in ("numeric", "categorical"):
            skipped.append({"column": key, "reason": role.replace("_", " ")})
            continue
        if train.astype(str).equals(train_y.astype(str)) or (
                role == "numeric" and not classify and train.astype(float).equals(train_y)):
            skipped.append({"column": key, "reason": "matches training target"})
            continue
        if role == "numeric":
            numeric.append(key)
            features[key] = values.astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            categories.append(key)
            features[key] = values.astype("string").to_numpy(dtype=object, na_value=np.nan)
    if not numeric and not categories:
        raise ValueError("No usable predictors remain. Add a varying column independent of the target.")

    transformer = ColumnTransformer([
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("labels", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                             ("encode", OneHotEncoder(handle_unknown="ignore"))]), categories),
    ], sparse_threshold=1.0)
    train_x, test_x = features.loc[train_y.index], features.loc[test_y.index]
    with np.errstate(over="raise", invalid="raise"):
        train = transformer.fit_transform(train_x)
        test = transformer.transform(test_x)
    for matrix in (train, test):
        if not np.isfinite(matrix.data if issparse(matrix) else matrix).all():
            raise ValueError("Some values could not be transformed. Check numeric ranges.")
    summary = {
        "target": name, "task": task, "training_rows": len(train_y), "test_rows": len(test_y),
        "excluded_rows": len(frame)-len(y), "numeric": numeric, "categorical": categories,
        "skipped": skipped, "output_features": train.shape[1],
        "training_imputed": int(train_x.isna().sum().sum()),
        "test_imputed": int(test_x.isna().sum().sum()),
        "unseen": sum(int((~test_x[c].dropna().isin(train_x[c])).sum()) for c in categories),
    }
    return Prepared(transformer, train, test, train_y, test_y, summary, test_x)
