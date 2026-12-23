import pandas as pd


def assess_data_quality(df: pd.DataFrame) -> dict:
    """Assess dataset completeness and row uniqueness."""

    if df.empty:
        raise ValueError("Cannot assess an empty dataset.")

    total_rows = len(df)
    total_columns = len(df.columns)
    total_cells = total_rows * total_columns

    missing_values = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    completeness = (
        1 - missing_values / total_cells
    ) * 100

    uniqueness = (
        1 - duplicate_rows / total_rows
    ) * 100

    quality_score = (completeness + uniqueness) / 2

    quality_score = round(quality_score, 2)

    if quality_score >= 95:
        quality_rating = "Excellent"

    elif quality_score >= 85:
        quality_rating = "Good"

    elif quality_score >= 70:
        quality_rating = "Fair"

    else:
        quality_rating = "Poor"

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "total_cells": total_cells,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "completeness_percentage": round(completeness, 2),
        "uniqueness_percentage": round(uniqueness, 2),
        "quality_score": quality_score,
        "quality_rating": quality_rating,
        "assessment_basis": "Completeness and row uniqueness"
    }