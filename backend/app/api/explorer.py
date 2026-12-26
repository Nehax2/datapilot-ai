from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import HTMLResponse
from plotly.offline import get_plotlyjs

from backend.app.api.dataset_io import parse_upload, read_upload
from backend.app.visualizations.explorer import explore

from backend.app.visualizations.filters import filter_options, filter_rows

router = APIRouter(tags=["Visualisations"])


@router.get("/explore", response_class=HTMLResponse)
def explorer_page():
    page = Path(__file__).resolve().parents[1] / "visualizations" / "explorer.html"
    return page.read_text(encoding="utf-8")


@router.get("/explore/plotly.js", include_in_schema=False)
def plotly_bundle():
    return Response(get_plotlyjs(), media_type="application/javascript",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.post("/visualizations/explore")
def explore_upload(file: UploadFile = File(...), filters: str = Form("[]")):
    name, content = read_upload(file)
    frame = parse_upload(name, content)
    try:
        subset = filter_rows(frame, filters)
        result = explore(subset)
        if len(subset) == len(frame):
            result["filter_options"] = filter_options(frame, result["columns"])
        return {"filename": name, "total_rows": len(frame), **result}
    except (ValueError, OverflowError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/explore/overview.js", include_in_schema=False)
def overview_script():
    script = Path(__file__).resolve().parents[1] / "visualizations" / "overview.js"
    return Response(script.read_text(encoding="utf-8"), media_type="application/javascript")
