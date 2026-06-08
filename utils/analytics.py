import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def compute_kpis(frame_results: list) -> dict:
    if not frame_results:
        return {}
    counts = [r["detection_count"] for r in frame_results]
    confs = [r["avg_conf"] for r in frame_results]
    fps_vals = [r["fps"] for r in frame_results]
    unique_ids = set()
    for r in frame_results:
        unique_ids.update(r["track_ids"])
    return {
        "total_frames": len(frame_results),
        "avg_detections": round(np.mean(counts), 1),
        "max_detections": int(np.max(counts)),
        "min_detections": int(np.min(counts)),
        "avg_confidence": round(float(np.mean([c for c in confs if c > 0])), 3) if any(c > 0 for c in confs) else 0.0,
        "avg_fps": round(float(np.mean(fps_vals)), 1),
        "unique_track_ids": len(unique_ids),
        "total_detections": int(np.sum(counts)),
    }


def create_detection_chart(frame_results: list) -> go.Figure:
    frames = [r["frame_idx"] for r in frame_results]
    counts = [r["detection_count"] for r in frame_results]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames, y=counts,
        mode="lines+markers",
        name="Players Detected",
        line=dict(color="#00FF88", width=2),
        marker=dict(size=4),
        fill="tozeroy",
        fillcolor="rgba(0,255,136,0.1)"
    ))
    avg = np.mean(counts)
    fig.add_hline(y=avg, line_dash="dash", line_color="#FFD700",
                  annotation_text=f"Avg: {avg:.1f}", annotation_position="top right")
    fig.update_layout(
        title="Player Detection Count per Frame",
        xaxis_title="Frame",
        yaxis_title="Players Detected",
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def create_confidence_chart(frame_results: list) -> go.Figure:
    frames = [r["frame_idx"] for r in frame_results]
    confs = [r["avg_conf"] for r in frame_results]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames, y=confs,
        mode="lines",
        name="Avg Confidence",
        line=dict(color="#00BFFF", width=2),
        fill="tozeroy",
        fillcolor="rgba(0,191,255,0.1)"
    ))
    fig.update_layout(
        title="Average Detection Confidence per Frame",
        xaxis_title="Frame",
        yaxis_title="Confidence Score",
        yaxis=dict(range=[0, 1]),
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def create_fps_chart(frame_results: list) -> go.Figure:
    frames = [r["frame_idx"] for r in frame_results]
    fps_vals = [r["fps"] for r in frame_results]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames, y=fps_vals,
        mode="lines",
        name="FPS",
        line=dict(color="#FF6B6B", width=2),
    ))
    avg_fps = np.mean(fps_vals)
    fig.add_hline(y=avg_fps, line_dash="dash", line_color="#FFA500",
                  annotation_text=f"Avg: {avg_fps:.1f} FPS", annotation_position="top right")
    fig.update_layout(
        title="Processing FPS per Frame",
        xaxis_title="Frame",
        yaxis_title="FPS",
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def create_detection_histogram(frame_results: list) -> go.Figure:
    counts = [r["detection_count"] for r in frame_results]
    fig = px.histogram(x=counts, nbins=15, color_discrete_sequence=["#00FF88"])
    fig.update_layout(
        title="Distribution of Player Counts per Frame",
        xaxis_title="Players Detected",
        yaxis_title="Frame Count",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=50, b=40),
        bargap=0.1,
    )
    return fig


def create_summary_subplots(frame_results: list) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Detections per Frame", "Confidence per Frame",
                        "FPS per Frame", "Detection Distribution"),
        vertical_spacing=0.15,
        horizontal_spacing=0.1,
    )
    frames = [r["frame_idx"] for r in frame_results]
    counts = [r["detection_count"] for r in frame_results]
    confs = [r["avg_conf"] for r in frame_results]
    fps_vals = [r["fps"] for r in frame_results]

    fig.add_trace(go.Scatter(x=frames, y=counts, mode="lines",
                             line=dict(color="#00FF88"), name="Detections",
                             fill="tozeroy", fillcolor="rgba(0,255,136,0.1)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=frames, y=confs, mode="lines",
                             line=dict(color="#00BFFF"), name="Confidence",
                             fill="tozeroy", fillcolor="rgba(0,191,255,0.1)"), row=1, col=2)
    fig.add_trace(go.Scatter(x=frames, y=fps_vals, mode="lines",
                             line=dict(color="#FF6B6B"), name="FPS"), row=2, col=1)
    fig.add_trace(go.Histogram(x=counts, marker_color="#FFD700", name="Distribution"), row=2, col=2)
    fig.update_layout(template="plotly_dark", height=600, showlegend=False,
                      margin=dict(l=40, r=20, t=60, b=40))
    return fig


def frame_results_to_df(frame_results: list) -> pd.DataFrame:
    return pd.DataFrame([{
        "frame": r["frame_idx"],
        "detections": r["detection_count"],
        "avg_confidence": r["avg_conf"],
        "fps": r["fps"],
    } for r in frame_results])


def compare_trackers(results_map: dict) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Avg Detections", "Avg Confidence", "Avg FPS"),
        horizontal_spacing=0.1,
    )
    names = list(results_map.keys())
    colors = ["#00FF88", "#00BFFF", "#FF6B6B", "#FFD700"]

    for i, (name, results) in enumerate(results_map.items()):
        kpis = compute_kpis(results)
        color = colors[i % len(colors)]
        fig.add_trace(go.Bar(name=name, x=[name], y=[kpis.get("avg_detections", 0)],
                             marker_color=color, showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(name=name, x=[name], y=[kpis.get("avg_confidence", 0)],
                             marker_color=color, showlegend=False), row=1, col=2)
        fig.add_trace(go.Bar(name=name, x=[name], y=[kpis.get("avg_fps", 0)],
                             marker_color=color, showlegend=False), row=1, col=3)

    fig.update_layout(template="plotly_dark", height=350, barmode="group",
                      margin=dict(l=40, r=20, t=60, b=40))
    return fig
