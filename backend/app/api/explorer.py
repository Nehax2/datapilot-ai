from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import HTMLResponse
from plotly.offline import get_plotlyjs

from backend.app.api.dataset_io import parse_upload, read_upload
from backend.app.services.ask_insights import insights
from backend.app.ml.selection import select_inputs
from backend.app.ml.targets import target_profiles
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
        result["insights"] = insights(subset, result)
        result["targets"] = target_profiles(subset, result["columns"])
        if len(subset) == len(frame):
            result["filter_options"] = filter_options(frame, result["columns"])
        return {"filename": name, "total_rows": len(frame), **result}
    except (ValueError, OverflowError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/explore/overview.js", include_in_schema=False)
def overview_script():
    script = Path(__file__).resolve().parents[1] / "visualizations" / "overview.js"
    return Response(script.read_text(encoding="utf-8"), media_type="application/javascript")


@router.post("/visualizations/report", response_class=Response)
def download_report(file: UploadFile = File(...), filters: str = Form("[]"),
                    selection: str = Form("{}")):
    from backend.app.visualizations.pdf_report import make_report

    name, content = read_upload(file)
    frame = parse_upload(name, content)
    try:
        subset = filter_rows(frame, filters)
        pdf = make_report(name, frame, subset, filters, selection)
    except (ValueError, OverflowError, RecursionError) as exc:
        raise HTTPException(400, "Check your dataset, filters and chart selections.") from exc
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": 'attachment; filename="DataPilot-report.pdf"',
        "Cache-Control": "no-store",
    })


@router.post("/ml/preprocess", tags=["Machine learning"])
def preview_preprocessing(file: UploadFile = File(...), target: int = Form(...),
                          task: str = Form(...), filters: str = Form("[]"), excluded: str = Form("[]")):
    from backend.app.ml.preprocessing import prepare
    from backend.app.ml.quality import diagnose

    name, content = read_upload(file)
    frame = parse_upload(name, content)
    try:
        subset = filter_rows(frame, filters)
        inputs, position, removed = select_inputs(subset, target, excluded)
        split = prepare(inputs, position, task)
        return {**split.summary, "manual_exclusions": removed,
                "quality": diagnose(subset, split, removed)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (FloatingPointError, OverflowError, TypeError) as exc:
        raise HTTPException(400, "Check numeric ranges and mixed column types.") from exc


@router.post("/ml/train", tags=["Machine learning"])
def train_models(file: UploadFile = File(...), target: int = Form(...),
                 task: str = Form(...), filters: str = Form("[]"), excluded: str = Form("[]")):
    from backend.app.ml.training import compare

    return _run_training(file, filters, target, task, excluded, compare)


@router.post("/ml/cross-validate", tags=["Machine learning"])
def check_stability(response: Response, file: UploadFile = File(...), target: int = Form(...),
                    task: str = Form(...), filters: str = Form("[]"), excluded: str = Form("[]")):
    from backend.app.ml.stability import cross_validate

    response.headers["Cache-Control"] = "no-store"
    return _run_training(file, filters, target, task, excluded, cross_validate)


@router.post("/ml/finalize", tags=["Machine learning"])
def final_evaluation(response: Response, file: UploadFile = File(...), target: int = Form(...),
                     task: str = Form(...), model: str = Form(...), filters: str = Form("[]"), excluded: str = Form("[]"),
                     estimate: bool = Form(False)):
    from backend.app.ml.training import finalize

    response.headers["Cache-Control"] = "no-store"
    return _run_training(file, filters, target, task, excluded, finalize, model, estimate)


@router.post("/ml/importance", tags=["Machine learning"])
def explain_model(response: Response, file: UploadFile = File(...), target: int = Form(...),
                  task: str = Form(...), model: str = Form(...), filters: str = Form("[]"), excluded: str = Form("[]")):
    from backend.app.ml.importance import explain

    response.headers["Cache-Control"] = "no-store"
    return _run_training(file, filters, target, task, excluded, explain, model)


@router.post("/ml/tune", tags=["Machine learning"])
def tune_model(response: Response, file: UploadFile = File(...), target: int = Form(...),
                  task: str = Form(...), model: str = Form(...), filters: str = Form("[]"), excluded: str = Form("[]")):
    from backend.app.ml.tuning import tune

    response.headers["Cache-Control"] = "no-store"
    return _run_training(file, filters, target, task, excluded, tune, model)


def _run_training(file, filters, target, task, excluded, operation, *args):
    from backend.app.ml.training import training_slot

    if not training_slot.acquire(blocking=False):
        raise HTTPException(429, "Training is in progress. Try again in a moment.")
    try:
        name, content = read_upload(file)
        frame = parse_upload(name, content)
        inputs, position, _ = select_inputs(filter_rows(frame, filters), target, excluded)
        return operation(inputs, position, task, *args)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (ArithmeticError, TypeError) as exc:
        raise HTTPException(400, "Check numeric ranges and column types before training.") from exc
    finally:
        training_slot.release()


@router.post("/ml/predict", tags=["Machine learning"])
def predict_row(response: Response, key: str = Form(...), inputs: str = Form(...),
                explain: bool = Form(False)):
    import json
    from backend.app.ml.prediction import predict

    response.headers["Cache-Control"] = "no-store"
    if len(inputs) > 100000 or len(key) > 100:
        raise HTTPException(400, "Prediction request too large.")
    try:
        return predict(key, json.loads(inputs), explain=explain)
    except LookupError as exc:
        raise HTTPException(410, "This model is no longer available. Its session has ended.") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (ArithmeticError, TypeError, RecursionError) as exc:
        raise HTTPException(400, "Check the input values and ranges.") from exc


@router.post("/ml/predict/batch", tags=["Machine learning"])
def predict_batch(response: Response, key: str = Form(...), file: UploadFile = File(...)):
    import csv
    from backend.app.ml.batch import batch_predict
    from backend.app.ml.training import training_slot

    response.headers["Cache-Control"] = "no-store"
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Choose a CSV file.")
    limit = 2 * 1024 * 1024
    content = file.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, "CSV exceeds 2 MiB.")
    if not training_slot.acquire(blocking=False):
        raise HTTPException(429, "Another model operation is running. Try again shortly.")
    try:
        return batch_predict(key, content)
    except LookupError as exc:
        raise HTTPException(410, "Model unavailable. Its session has ended.") from exc
    except csv.Error as exc:
        raise HTTPException(400, "Check CSV quoting and field lengths.") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (ArithmeticError, TypeError) as exc:
        raise HTTPException(400, "Check numeric ranges in the CSV.") from exc
    finally:
        training_slot.release()


@router.post("/ml/report", tags=["Machine learning"], response_class=Response)
def download_ml_report(snapshot: dict):
    from backend.app.visualizations.ml_report import render

    try:
        pdf = render(snapshot)
    except (LookupError, TypeError, ValueError, ArithmeticError, StopIteration,
            AttributeError, RecursionError) as exc:
        raise HTTPException(400, "Check that the report contains matching model results.") from exc
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": 'attachment; filename="DataPilot-ML-report.pdf"',
        "Cache-Control": "no-store",
    })


@router.post("/ml/export", tags=["Machine learning"], response_class=Response)
def download_model(key: str = Form(..., max_length=100)):
    from backend.app.ml.model_export import export_model

    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    try:
        archive = export_model(key)
    except LookupError as exc:
        raise HTTPException(410, "This model is no longer available.", headers=headers) from exc
    headers["Content-Disposition"] = 'attachment; filename="DataPilot-model.zip"'
    return Response(archive, media_type="application/zip", headers=headers)


@router.post("/visualizations/ask")
def ask_dataset(response: Response, file: UploadFile = File(...), question: str = Form(...),
                filters: str = Form("[]"), previous: str = Form("", max_length=512)):
    from backend.app.services.questions import ask

    name, content = read_upload(file)
    frame = parse_upload(name, content)
    response.headers["Cache-Control"] = "no-store"
    try:
        return ask(filter_rows(frame, filters), question, previous)
    except (ValueError, OverflowError) as exc:
        raise HTTPException(400, str(exc), headers={"Cache-Control": "no-store"}) from exc
