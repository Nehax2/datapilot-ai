from backend.app.services.data_quality_service import assess_data_quality
from backend.app.services.recommendation_service import generate_recommendations
from fastapi import APIRouter, UploadFile, File, HTTPException
from backend.app.services.outlier_service import detect_all_outliers

from backend.app.api.dataset_io import parse_upload, read_upload
from backend.app.services.dataset_service import (
    generate_dataset_profile,
    get_dataset_preview,
    generate_statistics,
    generate_column_summary
)



router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"]
)

@router.post("/upload")
def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV or Excel file and generate its profile."""

    filename, contents = read_upload(file)
    df = parse_upload(filename, contents)
    size = len(contents)
    del contents

    try:
        profile = generate_dataset_profile(df)
        preview = get_dataset_preview(df)
        statistics = generate_statistics(df)
        column_summary = generate_column_summary(df)
        data_quality = assess_data_quality(df)
        recommendations = generate_recommendations(df)
        outliers = detect_all_outliers(df)

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the dataset. Check the file format and contents."
        )

    return {
        "message": "Dataset uploaded successfully",
        "filename": filename,
        "file_size_bytes": size,
        "profile": profile,
        "preview": preview,
        "statistics": statistics,
        "column_summary": column_summary,
        "data_quality": data_quality,
        "recommendations": recommendations,
        "outliers": outliers
    }
