from zipfile import BadZipFile

from fastapi import HTTPException, UploadFile
from openpyxl.utils.exceptions import InvalidFileException

from backend.app.services.dataset_service import read_dataset


# Maximum allowed file size: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024


def read_upload(file: UploadFile) -> tuple[str, bytes]:
    """Validate and read an uploaded dataset."""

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

    return filename, contents


def parse_upload(filename: str, contents: bytes):
    """Translate parser errors to a consistent client error."""
    try:
        return read_dataset(contents, filename)

    except (
        ValueError,
        BadZipFile,
        InvalidFileException,
        KeyError
    ) as error:

        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded dataset."
        ) from error
