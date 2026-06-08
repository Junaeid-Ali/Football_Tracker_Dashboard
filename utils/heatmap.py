import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter


PITCH_W = 105.0
PITCH_H = 68.0


def _normalize_positions(frame_results: list, frame_w: int = 640, frame_h: int = 480) -> list:
    """Convert pixel bounding box centers to pitch coordinates (0-105, 0-68)."""
    positions = []
    for r in frame_results:
        for box in r["boxes"]:
            cx = ((box[0] + box[2]) / 2) / frame_w * PITCH_W
            cy = ((box[1] + box[3]) / 2) / frame_h * PITCH_H
            positions.append((cx, cy))
    return positions


def create_heatmap_figure(frame_results: list, frame_w: int = 640, frame_h: int = 480,
                          sigma: float = 3.0) -> go.Figure:
    positions = _normalize_positions(frame_results, frame_w, frame_h)
    grid_w, grid_h = 210, 136
    density = np.zeros((grid_h, grid_w))
    for cx, cy in positions:
        xi = int(cx / PITCH_W * (grid_w - 1))
        yi = int(cy / PITCH_H * (grid_h - 1))
        xi = np.clip(xi, 0, grid_w - 1)
        yi = np.clip(yi, 0, grid_h - 1)
        density[yi, xi] += 1
    density = gaussian_filter(density, sigma=sigma)

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        z=density,
        x=np.linspace(0, PITCH_W, grid_w),
        y=np.linspace(0, PITCH_H, grid_h),
        colorscale=[
            [0.0, "rgba(0,0,0,0)"],
            [0.1, "rgba(0,0,128,0.3)"],
            [0.4, "rgba(0,200,50,0.6)"],
            [0.7, "rgba(255,165,0,0.8)"],
            [1.0, "rgba(255,0,0,1.0)"],
        ],
        showscale=True,
        colorbar=dict(title="Density", tickfont=dict(color="white")),
        zsmooth="best",
        opacity=0.75,
    ))

    _add_pitch_lines(fig)

    fig.update_layout(
        title="Player Position Heatmap",
        xaxis=dict(range=[0, PITCH_W], showgrid=False, zeroline=False,
                   title="Pitch Length (m)", color="white"),
        yaxis=dict(range=[0, PITCH_H], showgrid=False, zeroline=False,
                   title="Pitch Width (m)", color="white", scaleanchor="x", scaleratio=1),
        plot_bgcolor="#2D5A27",
        paper_bgcolor="#0E1117",
        font=dict(color="white"),
        height=500,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def _add_pitch_lines(fig: go.Figure):
    lc = "rgba(255,255,255,0.8)"
    lw = 2

    def line(x0, y0, x1, y1):
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1,
                      line=dict(color=lc, width=lw))

    line(0, 0, PITCH_W, 0)
    line(PITCH_W, 0, PITCH_W, PITCH_H)
    line(PITCH_W, PITCH_H, 0, PITCH_H)
    line(0, PITCH_H, 0, 0)
    line(PITCH_W / 2, 0, PITCH_W / 2, PITCH_H)

    fig.add_shape(type="circle",
                  x0=PITCH_W / 2 - 9.15, y0=PITCH_H / 2 - 9.15,
                  x1=PITCH_W / 2 + 9.15, y1=PITCH_H / 2 + 9.15,
                  line=dict(color=lc, width=lw))
    fig.add_shape(type="circle",
                  x0=PITCH_W / 2 - 0.4, y0=PITCH_H / 2 - 0.4,
                  x1=PITCH_W / 2 + 0.4, y1=PITCH_H / 2 + 0.4,
                  fillcolor=lc, line=dict(color=lc))

    for x_side in [0, PITCH_W]:
        sign = 1 if x_side == 0 else -1
        line(x_side, (PITCH_H / 2) - 20.16, x_side + sign * 16.5, (PITCH_H / 2) - 20.16)
        line(x_side + sign * 16.5, (PITCH_H / 2) - 20.16, x_side + sign * 16.5, (PITCH_H / 2) + 20.16)
        line(x_side, (PITCH_H / 2) + 20.16, x_side + sign * 16.5, (PITCH_H / 2) + 20.16)
        line(x_side, (PITCH_H / 2) - 9.16, x_side + sign * 5.5, (PITCH_H / 2) - 9.16)
        line(x_side + sign * 5.5, (PITCH_H / 2) - 9.16, x_side + sign * 5.5, (PITCH_H / 2) + 9.16)
        line(x_side, (PITCH_H / 2) + 9.16, x_side + sign * 5.5, (PITCH_H / 2) + 9.16)
        fig.add_shape(type="circle",
                      x0=x_side + sign * 11 - 9.15,
                      y0=PITCH_H / 2 - 9.15,
                      x1=x_side + sign * 11 + 9.15,
                      y1=PITCH_H / 2 + 9.15,
                      line=dict(color=lc, width=lw))


def compute_zone_stats(frame_results: list, frame_w: int = 640, frame_h: int = 480) -> dict:
    positions = _normalize_positions(frame_results, frame_w, frame_h)
    zones = {
        "Defensive Left": 0, "Defensive Center": 0, "Defensive Right": 0,
        "Mid Left": 0, "Mid Center": 0, "Mid Right": 0,
        "Attack Left": 0, "Attack Center": 0, "Attack Right": 0,
    }
    for cx, cy in positions:
        col = "Left" if cy < PITCH_H / 3 else ("Center" if cy < 2 * PITCH_H / 3 else "Right")
        row = "Defensive" if cx < PITCH_W / 3 else ("Mid" if cx < 2 * PITCH_W / 3 else "Attack")
        key = f"{row} {col}"
        if key in zones:
            zones[key] += 1
    return zones


def create_zone_chart(zone_stats: dict) -> go.Figure:
    zone_matrix = np.array([
        [zone_stats.get("Defensive Left", 0), zone_stats.get("Mid Left", 0), zone_stats.get("Attack Left", 0)],
        [zone_stats.get("Defensive Center", 0), zone_stats.get("Mid Center", 0), zone_stats.get("Attack Center", 0)],
        [zone_stats.get("Defensive Right", 0), zone_stats.get("Mid Right", 0), zone_stats.get("Attack Right", 0)],
    ])
    x_labels = ["Defensive", "Mid", "Attack"]
    y_labels = ["Left", "Center", "Right"]
    fig = go.Figure(go.Heatmap(
        z=zone_matrix,
        x=x_labels,
        y=y_labels,
        colorscale="YlOrRd",
        text=zone_matrix,
        texttemplate="%{text}",
        textfont=dict(color="white", size=14),
        showscale=True,
        colorbar=dict(title="Count", tickfont=dict(color="white")),
    ))
    fig.update_layout(
        title="Zone Occupation Count",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis_title="Field Zone (Lengthwise)",
        yaxis_title="Field Zone (Widthwise)",
    )
    return fig
