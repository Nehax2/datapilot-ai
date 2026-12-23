import pandas as pd


def handle_missing_values(
    df: pd.DataFrame,
    column: str,
    strategy: str,
    fill_value=None
) -> pd.DataFrame:
    """Handle missing values without modifying the original dataset."""

    cleaned_df = df.copy()

    if column not in cleaned_df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    valid_strategies = ["mean", "median", "mode", "constant", "drop"]

    if strategy not in valid_strategies:
        raise ValueError("Invalid cleaning strategy.")

    series = cleaned_df[column]

    if not series.isnull().any():
        return cleaned_df

    if strategy in ["mean", "median"]:

        if (
            not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
        ):
            raise ValueError(
                f"{strategy} requires a numerical column."
            )

        if series.dropna().empty:
            raise ValueError(
                "Cannot calculate a replacement from an empty column."
            )

        if strategy == "mean":
            replacement = series.mean()
        else:
            replacement = series.median()

        cleaned_df[column] = (
            series.astype("float64").fillna(replacement)
        )

    elif strategy == "mode":

        modes = series.mode()

        if len(modes) != 1:
            raise ValueError(
                "No unique mode. Choose another strategy."
            )

        cleaned_df[column] = series.fillna(modes.iloc[0])

    elif strategy == "constant":

        if fill_value is None or pd.isna(fill_value):
            raise ValueError("A replacement value is required.")

        try:
            cleaned_df[column] = series.fillna(fill_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Replacement value is incompatible with the column."
            ) from exc

    elif strategy == "drop":

        cleaned_df = cleaned_df.dropna(
            subset=[column]
        ).reset_index(drop=True)

    return cleaned_df
def get_duplicate_records(
    df: pd.DataFrame,
    columns: list[str] | None = None
) -> pd.DataFrame:
    """Return all records belonging to duplicate groups."""

    if columns is not None:

        if not columns:
            raise ValueError("Select at least one column.")

        invalid_columns = [
            col for col in columns
            if col not in df.columns
        ]

        if invalid_columns:
            raise ValueError(
                f"Invalid columns: {invalid_columns}"
            )

    duplicate_mask = df.duplicated(
        subset=columns,
        keep=False
    )

    return df[duplicate_mask].copy()


def remove_duplicates(
    df: pd.DataFrame,
    strategy: str = "first",
    columns: list[str] | None = None
) -> pd.DataFrame:
    """Remove duplicates while preserving the original dataset."""

    cleaned_df = df.copy()

    valid_strategies = ["first", "last", "none"]

    if strategy not in valid_strategies:
        raise ValueError("Invalid duplicate removal strategy.")

    if columns is not None:

        if not columns:
            raise ValueError("Select at least one column.")

        invalid_columns = [
            col for col in columns
            if col not in cleaned_df.columns
        ]

        if invalid_columns:
            raise ValueError(
                f"Invalid columns: {invalid_columns}"
            )

    keep_option = False if strategy == "none" else strategy

    cleaned_df = cleaned_df.drop_duplicates(
        subset=columns,
        keep=keep_option
    )

    return cleaned_df.reset_index(drop=True)
def standardize_text(
    df: pd.DataFrame,
    column: str,
    strategy: str = "standardize"
) -> pd.DataFrame:
    """Standardize text while preserving the original dataset."""

    cleaned_df = df.copy()

    if column not in cleaned_df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    valid_strategies = [
        "lower",
        "upper",
        "title",
        "strip",
        "normalize_spaces",
        "standardize"
    ]

    if strategy not in valid_strategies:
        raise ValueError("Invalid text cleaning strategy.")

    series = cleaned_df[column]

    if not series.dropna().map(
        lambda value: isinstance(value, str)
    ).all():
        raise ValueError(
            "Text standardisation requires a text column."
        )

    if series.dropna().empty:
        return cleaned_df

    if strategy == "lower":
        cleaned_df[column] = series.str.lower()

    elif strategy == "upper":
        cleaned_df[column] = series.str.upper()

    elif strategy == "title":
        cleaned_df[column] = series.str.title()

    elif strategy == "strip":
        cleaned_df[column] = series.str.strip()

    elif strategy == "normalize_spaces":
        cleaned_df[column] = (
            series.str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    elif strategy == "standardize":
        cleaned_df[column] = (
            series.str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )

    return cleaned_df