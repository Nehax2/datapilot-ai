from io import BytesIO
import json
import pandas as pd


def read_dataset(file_content: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a DataFrame."""

    filename = filename.lower()

    if filename.endswith(".csv"):
        df = pd.read_csv(BytesIO(file_content))

    elif filename.endswith(".xlsx"):
        df = pd.read_excel(BytesIO(file_content), engine="openpyxl")

    else:
        raise ValueError("Only CSV and XLSX files are supported.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    return df


def generate_dataset_profile(df: pd.DataFrame) -> dict:
    """Generate a basic statistical profile of the dataset."""

    profile = {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "column_names": [str(col) for col in df.columns],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_columns": int(
            df.select_dtypes(include="number").shape[1]
        ),
        "categorical_columns": int(
            df.select_dtypes(
                include=["object", "string", "category", "bool"]
            ).shape[1]
        ),
        "data_types": {
            str(col): str(dtype)
            for col, dtype in df.dtypes.items()
        },
        "missing_values_per_column": {
            str(col): int(count)
            for col, count in df.isnull().sum().items()
        }
    }

    return profile


def get_dataset_preview(df: pd.DataFrame) -> list:
    """Return the first five rows of the dataset."""

    return json.loads(
        df.head(5).to_json(orient="records", date_format="iso")
    )


def generate_statistics(df: pd.DataFrame) -> dict:
    """Generate descriptive statistics for numerical columns."""

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return {}

    statistics = numerical_df.describe().T.round(2)

    statistics = statistics.rename(columns={
        "25%": "first_quartile",
        "50%": "median",
        "75%": "third_quartile"
    })

    return json.loads(statistics.to_json(orient="index"))


def generate_column_summary(df: pd.DataFrame) -> dict:
    """Generate additional insights for each column."""

    summary = {}

    for column in df.columns:

        summary[str(column)] = {
            "data_type": str(df[column].dtype),
            "unique_values": int(df[column].nunique()),
            "missing_count": int(df[column].isnull().sum()),
            "missing_percentage": round(
                float(df[column].isnull().mean() * 100), 2
            )
        }

    return summary
