"""Run with python -m backend.app.visualizations.preview from the repo root."""
import webbrowser
from pathlib import Path

import plotly.graph_objects as go

from .theme import apply_chart_theme, palette


def sample_chart(mode):
    c = palette(mode)
    fig = go.Figure(go.Bar(
        x=[24, 31, 38, 50], y=["Headset", "Laptop stand", "Mouse", "Keyboard"],
        orientation="h", text=[24, 31, 38, 50], textposition="outside",
        textfont=dict(color=c["text"], size=15),
        marker_color=[c["secondary"]] * 3 + [c["primary"]],
        hovertemplate="<b>%{y}</b><br>%{x} units<extra></extra>",
    ))
    apply_chart_theme(fig, "Units by product", height=335, mode=mode)
    fig.update_xaxes(range=[0, 58], visible=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=110, r=24, t=70, b=16))
    return fig


def build_preview() -> str:
    """Use the same offline dashboard as the Tiger Lily design preview."""
    return Path(__file__).with_name("tiger-lily.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    output = Path("reports/tiger-lily.html").resolve()
    output.parent.mkdir(exist_ok=True)
    output.write_text(build_preview(), encoding="utf-8")
    print(output)
    webbrowser.open(output.as_uri())
