import plotly.graph_objects as go
import pytest

from backend.app.visualizations.theme import apply_chart_theme, palette
from backend.app.visualizations.preview import build_preview, sample_chart


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_modes(mode):
    fig = sample_chart(mode)
    assert fig.layout.paper_bgcolor == palette(mode)["surface"]
    assert sum(fig.data[0].x) == 143
    assert fig.layout.barcornerradius == "40%"
    assert fig.data[0].marker.color[-1] == palette(mode)["primary"]


def test_existing_signature():
    fig = go.Figure(go.Scatter(x=[1, 2], y=[4, 8], line_color="red"))
    assert apply_chart_theme(fig, "Sales", "Day", "Units", 400) is fig
    assert fig.layout.height == 400
    assert fig.layout.font.color == palette("dark")["text"]
    assert fig.data[0].line.color == "red"


def test_unknown_mode():
    with pytest.raises(ValueError):
        palette("blue")


def test_offline_preview():
    html = build_preview()
    assert 'class="tiger night"' in html
    assert "Product ranking" in html and "Payment mix" in html
    assert "id=waves" in html and "conic-gradient" in html
    assert "id=city" in html and "id=metric" in html
    assert "body.tiger.night{" in html and "body.tiger{" in html
    assert '<script src=' not in html
