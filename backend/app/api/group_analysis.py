from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException
)

from backend.app.api.dataset_io import parse_upload, read_upload

from backend.app.services.relationship_service import (
    analyze_group_relationship
)

from backend.app.services.relationship_insight_service import (
    generate_group_insights
)


router = APIRouter(
    prefix="/eda",
    tags=["Exploratory Data Analysis"]
)


@router.post("/group-analysis")
def group_analysis(
    file: UploadFile = File(...),

    category_column: str = Form(
        ...,
        min_length=1,
        description="Categorical column used for grouping"
    ),

    numerical_column: str = Form(
        ...,
        min_length=1,
        description="Numerical column to analyze"
    )
):
    """
    Analyze numerical features across categories.

    Calculates:
    - Group-wise averages
    - Minimum and maximum values
    - Median and standard deviation
    - Group totals
    - Highest and lowest averages
    - Automated relationship insights
    """

    df = parse_upload(*read_upload(file))

    try:
        analysis = analyze_group_relationship(
            df,
            category_column,
            numerical_column
        )

        insights = generate_group_insights(
            df,
            category_column,
            numerical_column,
            result=analysis
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    return {
        "message": "Group analysis completed successfully",
        "filename": file.filename,
        "category_column": category_column,
        "numerical_column": numerical_column,
        "analysis": analysis,
        "insights": insights
    }
