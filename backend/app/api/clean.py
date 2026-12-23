from typing import Literal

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

from backend.app.schemas.cleaning_schema import CleaningConfig

from backend.app.api.dataset_io import parse_upload, read_upload
from backend.app.services.dataset_service import (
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

    filename, contents = read_upload(file)

    # Validate cleaning configuration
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

    df = parse_upload(filename, contents)

    # Execute cleaning pipeline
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

    # Export cleaned dataset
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

    # Return cleaning preview
    return {
        "message": "Dataset cleaned successfully",
        "filename": filename,
        "operations_performed": len(operations),
        "cleaning_history": operations,
        "quality_before": quality_before,
        "quality_after": quality_after,
        "cleaned_preview": get_dataset_preview(cleaned_df)
    }
