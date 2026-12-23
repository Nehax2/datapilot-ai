
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Query,
    HTTPException
)


from backend.app.api.dataset_io import parse_upload, read_upload

from backend.app.services.eda_pipeline import (
    run_eda_pipeline
)


# Configure EDA router
router = APIRouter(
    prefix="/eda",
    tags=["Exploratory Data Analysis"]
)


@router.post("/analyze")
def analyze_dataset(
    file: UploadFile = File(...),

    bins: int = Query(
        default=10,
        ge=2,
        le=100,
        description="Number of histogram bins"
    ),

    correlation_threshold: float = Query(
        default=0.7,
        ge=0.0,
        le=0.95,
        description="Minimum absolute correlation to highlight"
    )
):
    """
    Perform exploratory data analysis on an uploaded dataset.

    Includes:
    - Dataset overview
    - Numerical analysis
    - Categorical analysis
    - Correlation analysis
    - Distribution analysis
    - Automated statistical insights
    """

    df = parse_upload(*read_upload(file))

    try:
        result = run_eda_pipeline(
            df,
            bins=bins,
            correlation_threshold=correlation_threshold
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    return {
        "message": "Exploratory data analysis completed successfully",
        "filename": file.filename,
        "analysis": result
    }
