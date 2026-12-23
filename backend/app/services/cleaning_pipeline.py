import pandas as pd

from backend.app.schemas.cleaning_schema import CleaningConfig

from backend.app.services.cleaning_service import (
    handle_missing_values,
    remove_duplicates,
    standardize_text
)


def run_cleaning_pipeline(
    df: pd.DataFrame,
    config: CleaningConfig
) -> tuple[pd.DataFrame, list]:
    """Execute user-selected cleaning operations."""

    cleaned_df = df.copy()

    operations = []

    # Step 1: Remove duplicates
    if config.remove_duplicates:

        rows_before = len(cleaned_df)

        cleaned_df = remove_duplicates(
            cleaned_df,
            strategy=config.duplicate_strategy,
            columns=config.duplicate_columns
        )

        rows_after = len(cleaned_df)

        operations.append({
            "operation": "duplicate_removal",
            "strategy": config.duplicate_strategy,
            "columns": config.duplicate_columns,
            "rows_removed": rows_before - rows_after
        })

    # Step 2: Standardize text
    for instruction in config.text_standardization:

        cleaned_df = standardize_text(
            cleaned_df,
            column=instruction.column,
            strategy=instruction.strategy
        )

        operations.append({
            "operation": "text_standardization",
            "column": instruction.column,
            "strategy": instruction.strategy
        })

    # Step 3: Handle missing values
    for instruction in config.missing_values:

        column = instruction.column

        if column not in cleaned_df.columns:
            raise ValueError(
                f"Column '{column}' does not exist."
            )

        missing_before = int(
            cleaned_df[column].isnull().sum()
        )

        rows_before = len(cleaned_df)

        cleaned_df = handle_missing_values(
            cleaned_df,
            column=column,
            strategy=instruction.strategy,
            fill_value=instruction.fill_value
        )

        missing_after = int(
            cleaned_df[column].isnull().sum()
        )

        operations.append({
            "operation": "missing_value_treatment",
            "column": column,
            "strategy": instruction.strategy,
            "missing_before": missing_before,
            "missing_after": missing_after,
            "rows_removed": rows_before - len(cleaned_df)
        })

    return cleaned_df, operations
