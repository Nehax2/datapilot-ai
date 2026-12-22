from zipfile import BadZipFile

from fastapi import APIRouter, UploadFile, File, HTTPException
from openpyxl.utils.exceptions import InvalidFileException

from backend.app.services.dataset_service import (
    read_dataset,
    generate_dataset_profile,
    get_dataset_preview,
    generate_statistics,
    generate_column_summary
)



router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"]
)

MAX_FILE_SIZE = 10 * 1024 * 1024


@router.post("/upload")
def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV or Excel file and generate its profile."""

    filename = file.filename or ""

    if not filename.lower().endswith((".csv", ".xlsx")):
        raise HTTPException(
            status_code=400,
            detail="Only CSV and XLSX files are supported."
        )

    contents = file.file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    try:
        df = read_dataset(contents, filename)

        profile = generate_dataset_profile(df)
        preview = get_dataset_preview(df)
        statistics = generate_statistics(df)
        column_summary = generate_column_summary(df)

    except (ValueError, BadZipFile, InvalidFileException, KeyError):
        raise HTTPException(
            status_code=400,
            detail="Unable to read the dataset. Check the file format and contents."
        )

    return {
        "message": "Dataset uploaded successfully",
        "filename": filename,
        "file_size_bytes": len(contents),
        "profile": profile,
        "preview": preview,
        "statistics": statistics,
        "column_summary": column_summary
    }