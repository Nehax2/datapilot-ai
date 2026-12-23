from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException
)

from backend.app.api.dataset_io import parse_upload, read_upload

from backend.app.services.crosstab_service import (
    analyze_crosstab
)

from backend.app.services.relationship_insight_service import (
    generate_crosstab_insights
)


router = APIRouter(
    prefix="/eda",
    tags=["Exploratory Data Analysis"]
)


@router.post("/crosstab")
def crosstab_analysis(
    file: UploadFile = File(...),

    first_column: str = Form(
        ...,
        min_length=1,
        description="First categorical column"
    ),

    second_column: str = Form(
        ...,
        min_length=1,
        description="Second categorical column"
    )
):
    """
    Analyze relationships between categorical features.

    Includes:
    - Frequency distribution
    - Percentage distribution
    - Dominant categories
    - Category relationships
    - Automated statistical insights
    """

    # Load and validate dataset
    df = parse_upload(*read_upload(file))

    try:
        # Generate cross-tabulation analysis
        analysis = analyze_crosstab(
            df,
            first_column,
            second_column
        )

        # Generate human-readable observations
        insights = generate_crosstab_insights(
            df,
            first_column,
            second_column,
            result=analysis
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    return {
        "message": "Cross-tabulation analysis completed successfully",
        "filename": file.filename,
        "first_column": first_column,
        "second_column": second_column,
        "analysis": analysis,
        "insights": insights
    }
