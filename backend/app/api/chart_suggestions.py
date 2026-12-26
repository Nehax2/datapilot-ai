from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.api.dataset_io import parse_upload, read_upload
from backend.app.visualizations.recommendations import recommend_charts

router = APIRouter(prefix="/visualizations", tags=["Visualisations"])


@router.post("/recommend")
def recommend_visualizations(file: UploadFile = File(...)):
    """Suggest charts for a CSV or XLSX file without changing the data."""
    name, contents = read_upload(file)
    frame = parse_upload(name, contents)
    try:
        return {"filename": name, **recommend_charts(frame)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
