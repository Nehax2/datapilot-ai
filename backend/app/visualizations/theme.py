"""DataPilot's Tiger Lily chart theme. Each figure owns its styling."""
import plotly.graph_objects as go

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif"
BRAND = {
    "orange": "#E5652B", "forest": "#111814", "green": "#237466",
    "gold": "#E3AD35", "ivory": "#FAF7F0", "peach": "#FFB58A",
}
THEMES = {
    "dark": {
        "background": BRAND["forest"], "surface": "#1A251F",
        "text": BRAND["ivory"], "muted": "#B8C2B8", "grid": "#34473D",
        "primary": "#FF8448", "secondary": "#60C2A2", "warning": "#F4CA64",
        "danger": "#FF827B", "success": "#80D59B", "accent": BRAND["peach"],
    },
    "light": {
        "background": BRAND["ivory"], "surface": "#FFFEF9",
        "text": BRAND["forest"], "muted": "#615F52", "grid": "#E4DED0",
        "primary": "#C44913", "secondary": BRAND["green"], "warning": "#946200",
        "danger": "#B82D43", "success": "#357443", "accent": "#965127",
    },
}


def palette(mode="dark"):
    if mode not in THEMES:
        raise ValueError("Choose 'dark' or 'light'.")
    return THEMES[mode].copy()


def color_sequence(mode="dark"):
    colors = palette(mode)
    return [colors[k] for k in ("primary", "secondary", "warning", "accent")]


# Keep existing imports working for charts using the default theme.
COLORS = palette()
COLOR_SEQUENCE = color_sequence()


def apply_chart_theme(
    fig: go.Figure, title: str, x_label: str = "", y_label: str = "",
    height: int = 480, *, mode: str = "dark",
) -> go.Figure:
    """Style a figure without replacing explicit trace colours or data."""
    c = palette(mode)
    fig.update_layout(
        template="none", autosize=True, height=height,
        paper_bgcolor=c["surface"], plot_bgcolor=c["surface"],
        font=dict(family=FONT_FAMILY, size=14, color=c["text"]),
        title=dict(text=title, x=0.045, xanchor="left", font=dict(size=21)),
        margin=dict(l=55, r=38, t=80, b=58),
        colorway=color_sequence(mode), bargap=0.32, barcornerradius="40%",
        hovermode="closest",
        hoverlabel=dict(bgcolor=c["text"], bordercolor=c["text"],
                        font=dict(color=c["surface"], family=FONT_FAMILY, size=14)),
        legend=dict(orientation="h", y=-0.22, x=0),
    )
    axis = dict(automargin=True, zeroline=False, tickfont=dict(color=c["muted"]),
                gridcolor=c["grid"], linecolor=c["grid"])
    fig.update_xaxes(title_text=x_label, showgrid=False, **axis)
    fig.update_yaxes(title_text=y_label, showgrid=True, **axis)
    return fig
