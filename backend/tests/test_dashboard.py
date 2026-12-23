from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)
CSV = b"Product,Quantity,City,Payment_Method\nA,3,Pune,Card\nB,2,,Cash\nA,,Pune,UPI\nA,3,Pune,Card\n"


def test_dashboard_page():
    page = client.get("/dashboard")
    assert page.status_code == 200
    assert "Product ranking" in page.text and "Payment mix" in page.text
    assert "/dashboard/retail" in page.text


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_live_retail(ext):
    content = CSV
    if ext == "xlsx":
        stream = BytesIO()
        pd.read_csv(BytesIO(CSV)).to_excel(stream, index=False)
        content = stream.getvalue()
    response = client.post("/dashboard/retail", files={"file": ("orders." + ext, content)})
    assert response.status_code == 200
    data = response.json()
    assert data["products"] == [["A", 6, 2], ["B", 2, 1]]
    assert data["rows"] == 4 and data["sales_rows"] == 3
    assert data["duplicates"] == 1
    assert data["payments"]["valid_observations"] == 3
    assert data["payments"]["relationships"][0]["dominant_count"] == 2


@pytest.mark.parametrize("data", [b"Product\nA\n", CSV.replace(b",3,", b",-1,"),
                                  CSV.replace(b"Pune", b"")])
def test_invalid_retail(data):
    response = client.post("/dashboard/retail", files={"file": ("bad.csv", data)})
    assert response.status_code == 400
