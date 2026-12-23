from typing import Literal
from zipfile import BadZipFile

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    Query,
    Response,
    HTTPException
)

from pydantic import ValidationError
from openpyxl.utils.exceptions import InvalidFileException

from backend.app.schemas.cleaning_schema import CleaningConfig

from backend.app.services.dataset_service import (
    read_dataset,
    get_dataset_preview
)

from backend.app.services.cleaning_pipeline import (
    run_cleaning_pipeline
)

from backend.app.services.data_quality_service import (
    assess_data_quality
)

from backend.app.services.export_service import (
    export_dataset
)


# Configure API router
router = APIRouter(
    prefix="/datasets",
    tags=["Data Cleaning"]
)


# Maximum allowed file size: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024


@router.post(
    "/clean",
    responses={
        200: {
            "description": "Cleaning preview or downloadable dataset",
            "content": {
                "application/json": {},
                "text/csv": {
                    "schema": {
                        "type": "string",
                        "format": "binary"
                    }
                },
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {
                    "schema": {
                        "type": "string",
                        "format": "binary"
                    }
                }
            }
        }
    }
)
def clean_dataset(
    file: UploadFile = File(...),
    config: str = Form(...),
    output_format: Literal["preview", "csv", "xlsx"] = Query(
        default="preview",
        description="Select the output format"
    )
):
    """
    Clean a dataset using user-selected operations.

    Supports:
    - Missing value imputation
    - Duplicate removal
    - Text standardization
    - Data quality comparison
    - CSV and Excel downloads
    """

    # Step 1: Validate file format
    filename = file.filename or ""

    if not filename.lower().endswith((".csv", ".xlsx")):
        raise HTTPException(
            status_code=400,
            detail="Only CSV and XLSX files are supported."
        )

    # Step 2: Read uploaded file
    contents = file.file.read(MAX_FILE_SIZE + 1)

    # Step 3: Validate file size
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    # Step 4: Check for empty file
    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    # Step 5: Validate cleaning configuration
    try:
        cleaning_config = CleaningConfig.model_validate_json(
            config
        )

    except ValidationError as error:
        raise HTTPException(
            status_code=422,
            detail=error.errors(
                include_input=False,
                include_context=False,
                include_url=False
            )
        ) from error

    # Step 6: Read dataset
    try:
        df = read_dataset(contents, filename)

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

    # Step 7: Execute cleaning pipeline
    try:
        # Calculate original data quality
        quality_before = assess_data_quality(df)

        # Apply selected cleaning operations
        cleaned_df, operations = run_cleaning_pipeline(
            df,
            cleaning_config
        )

        # Prevent removal of every row
        if cleaned_df.empty:
            raise ValueError(
                "Cleaning would remove every row."
            )

        # Calculate cleaned data quality
        quality_after = assess_data_quality(cleaned_df)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    # Step 8: Export cleaned dataset
    if output_format in ["csv", "xlsx"]:

        buffer = export_dataset(
            cleaned_df,
            output_format
        )

        if output_format == "csv":
            media_type = "text/csv"

        else:
            media_type = (
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )

        download_filename = (
            f"datapilot_cleaned.{output_format}"
        )

        return Response(
            content=buffer.getvalue(),
            media_type=media_type,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{download_filename}"'
                )
            }
        )

    # Step 9: Return cleaning preview
    return {
        "message": "Dataset cleaned successfully",
        "filename": filename,
        "operations_performed": len(operations),
        "cleaning_history": operations,
        "quality_before": quality_before,
        "quality_after": quality_after,
        "cleaned_preview": get_dataset_preview(cleaned_df)
    }