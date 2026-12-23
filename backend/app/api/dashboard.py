"""Serve the local retail dashboard and compute summaries in one upload."""
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from backend.app.api.dataset_io import parse_upload, read_upload
from backend.app.services.crosstab_service import analyze_crosstab

router = APIRouter(prefix="/dashboard", tags=["Retail dashboard"])
PAGE = Path(__file__).resolve().parents[1] / "visualizations" / "tiger-lily.html"


@router.get("", response_class=HTMLResponse)
def dashboard():
    return PAGE.read_text(encoding="utf-8")


@router.post("/retail")
def retail(file: UploadFile = File(...)):
    """Count payments separately from product quantities. Preserve duplicate rows."""
    name, contents = read_upload(file)
    df = parse_upload(name, contents)
    columns = ["Product", "Quantity", "City", "Payment_Method"]
    missing = [col for col in columns if col not in df]
    if missing:
        raise HTTPException(400, "Missing columns: " + ", ".join(missing))

    for col in ("Product", "City", "Payment_Method"):
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    sales = df.dropna(subset=["Product", "Quantity"]).copy()
    if sales.empty:
        raise HTTPException(400, "No complete product and quantity rows.")
    qty = pd.to_numeric(sales["Quantity"], errors="coerce").astype(float)
    if (not np.isfinite(qty).all() or (qty < 0).any() or (qty % 1 != 0).any()
            or qty.sum() >= 2**53 or pd.api.types.is_bool_dtype(sales["Quantity"])
            or pd.api.types.is_datetime64_any_dtype(sales["Quantity"])):
        raise HTTPException(400, "Use non-negative whole units with a total below 2^53.")
    sales["Quantity"] = qty
    grouped = sales.groupby("Product")["Quantity"].agg(["sum", "count"])
    try:
        payments = analyze_crosstab(df, "City", "Payment_Method")
    except ValueError as exc:
        raise HTTPException(400, f"Payment mix: {exc}") from exc

    return {
        "filename": name, "rows": len(df), "sales_rows": len(sales),
        "duplicates": int(df.duplicated().sum()),
        "products": [[str(product), int(row["sum"]), int(row["count"])]
                     for product, row in grouped.iterrows()],
        "payments": payments,
    }
