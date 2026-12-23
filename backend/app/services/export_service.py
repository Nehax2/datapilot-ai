from io import BytesIO

import pandas as pd


def export_dataset(
    df: pd.DataFrame,
    file_format: str
) -> BytesIO:
    """Export a DataFrame to CSV or Excel in memory."""

    buffer = BytesIO()

    if file_format == "csv":

        df.to_csv(
            buffer,
            index=False,
            encoding="utf-8-sig"
        )

    elif file_format == "xlsx":

        df.to_excel(
            buffer,
            index=False,
            engine="openpyxl",
            sheet_name="Cleaned Data"
        )

    else:
        raise ValueError(
            "Unsupported export format. Use csv or xlsx."
        )

    buffer.seek(0)

    return buffer