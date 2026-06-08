import streamlit as st
import os
import cv2
import numpy as np
import pandas as pd
import tempfile
import time
from pathlib import Path

st.set_page_config(
    page_title="Football Tracker Pro",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global paths ───────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "models", "best.pt")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "outputs")
PUBLIC_DIR  = os.path.join(os.path.dirname(__file__), "public")
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(PUBLIC_DIR, exist_ok=True)

# Helper function to read video as bytes
def read_video_bytes(video_path):
    """Read video file as bytes"""
    if not os.path.exists(video_path):
        return None
    try:
        with open(video_path, "rb") as f:
            return f.read()
    except Exception as e:
        st.error(f"Error reading video: {e}")
        return None

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ────────────────────────────────────── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Sidebar ─────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1923 0%, #1a2634 100%);
    border-right: 1px solid #2d3a4a;
}
[data-testid="stSidebar"] .stRadio label {
    font-size: 0.92rem;
    padding: 6px 10px;
    border-radius: 6px;
    transition: background 0.2s;
}

/* ── Cards ───────────────────────────────────── */
.stat-card {
    background: linear-gradient(135deg, #1e2d3d, #162333);
    border: 1px solid #2d4a6a;
    border-radius: 12px;
    padding: 18px 20px;
    text-align: center;
    margin-bottom: 8px;
}
.stat-card .val  { font-size: 2rem; font-weight: 700; color: #38bdf8; line-height: 1.1; }
.stat-card .lbl  { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .05em; margin-top: 4px; }

.feature-card {
    background: #131f2e;
    border: 1px solid #1e3a50;
    border-radius: 10px;
    padding: 16px 18px;
    height: 100%;
}
.feature-card .icon { font-size: 1.5rem; }
.feature-card h4 { color: #e2e8f0; margin: 8px 0 4px; font-size: 0.95rem; }
.feature-card p  { color: #64748b; font-size: 0.8rem; margin: 0; }

/* ── Hero banner ─────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
    border: 1px solid #1e40af44;
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 24px;
    text-align: center;
}
.hero h1 { color: #f1f5f9; font-size: 2.4rem; font-weight: 800; margin: 0 0 8px; }
.hero p  { color: #94a3b8; font-size: 1.05rem; margin: 0; }

/* ── Step pill ───────────────────────────────── */
.step-pill {
    background: #1e293b;
    border-left: 3px solid #38bdf8;
    border-radius: 0 8px 8px 0;
    padding: 10px 16px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.step-pill .num  { color: #38bdf8; font-weight: 700; font-size: 0.85rem; min-width: 28px; }
.step-pill .text { color: #cbd5e1; font-size: 0.88rem; }

/* ── Tracker badge ───────────────────────────── */
.tracker-badge {
    display: inline-block;
    background: #1e3a5f;
    color: #7dd3fc;
    border: 1px solid #2d6a9f;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 2px;
}

/* ── Section header ──────────────────────────── */
.section-header {
    color: #f1f5f9;
    font-size: 1.1rem;
    font-weight: 700;
    border-bottom: 2px solid #1e40af;
    padding-bottom: 6px;
    margin: 20px 0 14px;
}

/* ── Comparison table ────────────────────────── */
.cmp-row {
    background: #1a2634;
    border: 1px solid #2d3a4a;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 6px;
}
.cmp-row .tracker-name { color: #38bdf8; font-weight: 700; font-size: 0.95rem; }
.cmp-row .metric-val   { color: #f1f5f9; font-weight: 600; }
.cmp-row .metric-lbl   { color: #64748b; font-size: 0.75rem; }

/* ── Buttons ─────────────────────────────────── */
.stButton button {
    border-radius: 8px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load YOLO model (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading yolo26s model…")
def load_model():
    from ultralytics import YOLO
    if not os.path.exists(MODEL_PATH):
        return None
    return YOLO(MODEL_PATH)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 12px 0 8px;'>
        <div style='font-size:2.2rem;'>⚽</div>
        <div style='color:#38bdf8; font-weight:800; font-size:1.1rem; letter-spacing:.04em;'>Football Tracker Pro</div>
        <div style='color:#475569; font-size:0.72rem; margin-top:2px;'>Powered by yolo26s</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "🏠 Overview",
            "📤 Upload & Preview",
            "🎯 Run Analysis",
            "📊 Analytics Charts",
            "🗺️ Heatmap & Tactics",
            "⚡ Tracker Comparison",
            "💾 Export & Report",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Model status
    model_exists = os.path.exists(MODEL_PATH)
    if model_exists:
        st.markdown("""
        <div style='background:#052e16;border:1px solid #16a34a;border-radius:8px;
                    padding:8px 12px;font-size:0.82rem;color:#4ade80;'>
            ✅ &nbsp;<strong>yolo26s</strong> loaded
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background:#450a0a;border:1px solid #dc2626;border-radius:8px;
                    padding:8px 12px;font-size:0.82rem;color:#f87171;'>
            ❌ &nbsp;Model not found
        </div>""", unsafe_allow_html=True)

    # Quick stats if analysis done
    if st.session_state.get("analysis_done"):
        kpis = st.session_state.get("kpis", {})
        st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
        st.markdown("""<div style='color:#64748b;font-size:0.72rem;
                       text-transform:uppercase;letter-spacing:.06em;
                       margin-bottom:8px;'>Last Analysis</div>""",
                    unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        col_a.metric("Players", kpis.get("avg_detections", "—"))
        col_b.metric("FPS", kpis.get("avg_fps", "—"))

    # Video loaded indicator
    if "video_path" in st.session_state:
        st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
        vname = st.session_state.get("video_name", "video")
        st.markdown(f"""
        <div style='background:#0c1a2e;border:1px solid #1e3a5f;border-radius:8px;
                    padding:8px 12px;font-size:0.78rem;color:#7dd3fc;'>
            📹 &nbsp;{vname[:22]}{'…' if len(vname) > 22 else ''}
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":

    st.markdown("""
    <div class="hero">
        <h1>⚽ Football Tracker Pro</h1>
        <p>Upload a football video — detect & track every player using yolo26s + multi-algorithm tracking</p>
    </div>
    """, unsafe_allow_html=True)

    # Quick stats row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="stat-card"><div class="val">yolo26s</div><div class="lbl">Model</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="stat-card"><div class="val">4</div><div class="lbl">Trackers</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="stat-card"><div class="val">0.45</div><div class="lbl">Conf Threshold</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="stat-card"><div class="val">2</div><div class="lbl">Player Classes</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='margin:20px 0 8px;'></div>", unsafe_allow_html=True)

    # How to use — 3 steps
    st.markdown('<div class="section-header">How to Use</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
        <div class="feature-card">
            <div class="icon">📤</div>
            <h4>1. Upload Video</h4>
            <p>Go to <strong>Upload & Preview</strong> and drop in any MP4/AVI/MOV football clip.</p>
        </div>""", unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="feature-card">
            <div class="icon">🎯</div>
            <h4>2. Run Analysis</h4>
            <p>Pick a tracker (SimpleIoU, SORT, ByteTrack, BoT-SORT), set confidence, and process.</p>
        </div>""", unsafe_allow_html=True)
    with s3:
        st.markdown("""
        <div class="feature-card">
            <div class="icon">💾</div>
            <h4>3. Explore & Export</h4>
            <p>View analytics charts, heatmaps, compare trackers, then download video / CSV / PDF.</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin:20px 0 8px;'></div>", unsafe_allow_html=True)

    # Features
    st.markdown('<div class="section-header">Features</div>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    features = [
        ("📊", "Plotly Analytics", "Detection count, confidence & FPS charts per frame"),
        ("🗺️", "Pitch Heatmap", "Player position heatmap overlaid on a football pitch"),
        ("⚡", "Tracker Compare", "Side-by-side KPI comparison of all algorithms"),
        ("🎬", "Annotated Video", "H264 output with trails, ID labels & corner dots"),
    ]
    for col, (icon, title, desc) in zip([f1, f2, f3, f4], features):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <div class="icon">{icon}</div>
                <h4>{title}</h4>
                <p>{desc}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:24px;'></div>", unsafe_allow_html=True)
    st.info("👈 Start with **Upload & Preview** in the sidebar to load a football video.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: UPLOAD & PREVIEW
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📤 Upload & Preview":
    st.title("📤 Upload & Preview")
    st.markdown("Drop in a football video to get started. Supported: **MP4, AVI, MOV, MKV**.")
    st.markdown("---")

    uploaded = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov", "mkv"],
                                 label_visibility="collapsed")

    if uploaded is not None:
        tmp_path = os.path.join(OUTPUTS_DIR, "uploaded_video" + os.path.splitext(uploaded.name)[1])
        with open(tmp_path, "wb") as f:
            f.write(uploaded.read())
        st.session_state["video_path"] = tmp_path
        st.session_state["video_name"] = uploaded.name
        st.success(f"✅ Uploaded: **{uploaded.name}**")

        from utils.video_processor import get_video_metadata
        meta = get_video_metadata(tmp_path)

        st.markdown('<div class="section-header">Video Info</div>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Width",    f"{meta.get('width',0)}px")
        m2.metric("Height",   f"{meta.get('height',0)}px")
        m3.metric("FPS",      meta.get("fps", 0))
        m4.metric("Duration", f"{meta.get('duration',0)}s")
        m5.metric("Frames",   meta.get("frame_count", 0))

        st.markdown('<div class="section-header">Frame Preview</div>', unsafe_allow_html=True)
        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = st.slider("Scrub through video", 0, max(0, total_frames - 1), 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if ret:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                     caption=f"Frame {frame_idx} / {total_frames}",
                     use_container_width=True)
        st.info("➡️ Next: go to **Run Analysis** to process this video.")

    elif "video_path" in st.session_state:
        st.info(f"📹 **{st.session_state.get('video_name','')}** is ready — head to **Run Analysis**.")
    else:
        st.warning("No video loaded yet. Upload one above.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RUN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Run Analysis":
    st.title("🎯 Run Analysis")

    if "video_path" not in st.session_state:
        st.warning("⚠️ Upload a video first on the **Upload & Preview** page.")
        st.stop()

    model = load_model()
    if model is None:
        st.error("❌ yolo26s model not found at models/best.pt")
        st.stop()

    st.markdown(f"**Video:** `{st.session_state.get('video_name','')}`")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        tracker_type = st.selectbox(
            "Tracker Algorithm",
            ["Detection Only", "SimpleIoU", "SORT", "ByteTrack", "BoT-SORT"],
            help="Detection Only: raw YOLO boxes. SimpleIoU: IoU+velocity. SORT: Kalman+Hungarian. ByteTrack/BoT-SORT: Ultralytics built-in."
        )
        iou_thresh = st.slider("IoU Threshold", 0.1, 0.9, 0.45, 0.05)
    with col2:
        conf_thresh = st.slider("Confidence Threshold", 0.1, 0.9, 0.45, 0.05)
        max_frames  = st.slider("Max Frames to Process", 30, 300, 100, 10)

    st.markdown("---")

    if st.button("🚀 Run Analysis", type="primary", use_container_width=True):
        from utils.video_processor import process_and_write_video
        from utils.analytics import compute_kpis

        out_path = os.path.join(OUTPUTS_DIR, f"output_{tracker_type.replace(' ','_').lower()}.mp4")

        with st.status("Processing video…", expanded=True) as status:
            st.write(f"🎯 Running **{tracker_type}** on every frame…")
            pb  = st.progress(0)
            ptx = st.empty()

            def update_progress(current, total):
                pct = int(current / total * 100)
                pb.progress(pct)
                ptx.text(f"Frame {current} / {total}")

            t0 = time.time()
            results, fps = process_and_write_video(
                video_path    = st.session_state["video_path"],
                output_path   = out_path,
                model         = model,
                tracker_type  = tracker_type,
                conf_thresh   = conf_thresh,
                max_frames    = max_frames,
                progress_cb   = update_progress,
            )
            elapsed = time.time() - t0
            kpis = compute_kpis(results)

            st.session_state.update({
                "frame_results":      results,
                "output_video_path":  out_path,
                "kpis":               kpis,
                "tracker_type":       tracker_type,
                "analysis_done":      True,
                "fps_video":          fps,
                "annotated_frames":   [],
            })
            status.update(label=f"✅ Done in {elapsed:.1f}s — {len(results)} frames", state="complete")

        st.markdown('<div class="section-header">Results</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Players/Frame",  kpis.get("avg_detections", 0))
        c2.metric("Avg FPS",            kpis.get("avg_fps", 0))
        c3.metric("Avg Confidence",     kpis.get("avg_confidence", 0))
        c4.metric("Unique Track IDs",   kpis.get("unique_track_ids", 0))

        st.markdown('<div class="section-header">Annotated Output Video</div>', unsafe_allow_html=True)
        if os.path.exists(out_path):
            video_bytes = read_video_bytes(out_path)
            if video_bytes:
                st.video(video_bytes)
                st.success(f"✅ {len(results)} frames annotated with **{tracker_type}**")
            else:
                st.error("Could not load video file")
        else:
            st.warning("Output video not found — check logs.")

        st.info("➡️ Explore **Analytics Charts** or **Heatmap & Tactics** next.")

    elif st.session_state.get("analysis_done"):
        kpis     = st.session_state.get("kpis", {})
        out_path = st.session_state.get("output_video_path", "")
        st.success(f"✅ Last run: **{st.session_state.get('tracker_type','')}**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Players/Frame",  kpis.get("avg_detections", 0))
        c2.metric("Avg FPS",            kpis.get("avg_fps", 0))
        c3.metric("Avg Confidence",     kpis.get("avg_confidence", 0))
        c4.metric("Unique Track IDs",   kpis.get("unique_track_ids", 0))
        if out_path and os.path.exists(out_path):
            st.markdown('<div class="section-header">Annotated Output Video</div>', unsafe_allow_html=True)
            video_bytes = read_video_bytes(out_path)
            if video_bytes:
                st.video(video_bytes)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS CHARTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics Charts":
    st.title("📊 Analytics Charts")

    if not st.session_state.get("analysis_done"):
        st.warning("⚠️ Run an analysis first on the **Run Analysis** page.")
        st.stop()

    from utils.analytics import (
        create_detection_chart, create_confidence_chart,
        create_fps_chart, create_summary_subplots,
        create_detection_histogram, compute_kpis
    )
    results      = st.session_state["frame_results"]
    kpis         = st.session_state["kpis"]
    tracker_type = st.session_state.get("tracker_type", "")

    st.markdown(f"**Tracker:** `{tracker_type}` &nbsp;|&nbsp; **Frames:** `{len(results)}`")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Frames",      kpis.get("total_frames"))
    c2.metric("Total Detections",  kpis.get("total_detections"))
    c3.metric("Unique Track IDs",  kpis.get("unique_track_ids"))
    c4.metric("Max Players/Frame", kpis.get("max_detections"))

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(["📈 All Charts", "👥 Detections", "🎯 Confidence", "⚡ FPS"])

    with tab1:
        st.plotly_chart(create_summary_subplots(results), use_container_width=True)
    with tab2:
        st.plotly_chart(create_detection_chart(results), use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(create_detection_histogram(results), use_container_width=True)
        with col2:
            st.metric("Avg Detections", kpis.get("avg_detections"))
            st.metric("Max Detections", kpis.get("max_detections"))
            st.metric("Min Detections", kpis.get("min_detections"))
    with tab3:
        st.plotly_chart(create_confidence_chart(results), use_container_width=True)
        st.metric("Avg Confidence", kpis.get("avg_confidence"))
    with tab4:
        st.plotly_chart(create_fps_chart(results), use_container_width=True)
        st.metric("Avg FPS", kpis.get("avg_fps"))


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HEATMAP & TACTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Heatmap & Tactics":
    st.title("🗺️ Heatmap & Tactical Analysis")

    if not st.session_state.get("analysis_done"):
        st.warning("⚠️ Run an analysis first on the **Run Analysis** page.")
        st.stop()

    from utils.heatmap import create_heatmap_figure, compute_zone_stats, create_zone_chart
    results = st.session_state["frame_results"]

    sigma = st.slider("Heatmap Smoothing (sigma)", 1.0, 8.0, 3.0, 0.5)
    st.plotly_chart(create_heatmap_figure(results, sigma=sigma), use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-header">Zone Occupation</div>', unsafe_allow_html=True)
    zone_stats = compute_zone_stats(results)
    st.plotly_chart(create_zone_chart(zone_stats), use_container_width=True)

    st.markdown("#### Zone Breakdown")
    zone_cols = st.columns(3)
    for i, (zone, count) in enumerate(zone_stats.items()):
        with zone_cols[i % 3]:
            st.metric(zone, count)

    total = sum(zone_stats.values())
    if total > 0:
        st.markdown("#### Zone %")
        for zone, count in zone_stats.items():
            pct = count / total * 100
            st.write(f"**{zone}**: {pct:.1f}%")
            st.progress(pct / 100)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: TRACKER COMPARISON  (fixed)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚡ Tracker Comparison":
    st.title("⚡ Tracker Comparison")
    st.markdown("Run multiple trackers on the same video and compare their performance side-by-side.")

    if "video_path" not in st.session_state:
        st.warning("⚠️ Upload a video first on the **Upload & Preview** page.")
        st.stop()

    model = load_model()
    if model is None:
        st.error("❌ yolo26s model not found.")
        st.stop()

    st.markdown("---")
    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        conf_thresh     = st.slider("Confidence Threshold", 0.1, 0.9, 0.45, 0.05, key="cmp_conf")
        max_frames_cmp  = st.slider("Max Frames per Tracker", 10, 100, 30, 5, key="cmp_frames")
    with col_cfg2:
        trackers_to_compare = st.multiselect(
            "Trackers to Compare",
            ["Detection Only", "SimpleIoU", "SORT", "ByteTrack", "BoT-SORT"],
            default=["SimpleIoU", "SORT", "ByteTrack"],
        )
        st.caption("Each tracker runs independently on the same video clip.")

    if not trackers_to_compare:
        st.info("Select at least one tracker above.")
        st.stop()

    if st.button("🔄 Run Comparison", type="primary", use_container_width=True):
        from utils.video_processor import process_and_write_video
        from utils.analytics import compute_kpis

        comparison_results = {}
        comparison_kpis    = {}
        comparison_videos  = {}

        progress_overall = st.progress(0)
        for ti, tracker in enumerate(trackers_to_compare):
            status_txt = st.empty()
            status_txt.info(f"⏳ Running **{tracker}** ({ti+1}/{len(trackers_to_compare)})…")

            out_path = os.path.join(OUTPUTS_DIR,
                                    f"cmp_{tracker.replace(' ','_').lower()}.mp4")
            res, _ = process_and_write_video(
                video_path   = st.session_state["video_path"],
                output_path  = out_path,
                model        = model,
                tracker_type = tracker,
                conf_thresh  = conf_thresh,
                max_frames   = max_frames_cmp,
            )
            comparison_results[tracker] = res
            comparison_kpis[tracker]    = compute_kpis(res)
            comparison_videos[tracker]  = out_path if os.path.exists(out_path) else None
            status_txt.success(f"✅ **{tracker}** done — {len(res)} frames")
            progress_overall.progress(int((ti + 1) / len(trackers_to_compare) * 100))

        st.session_state["comparison_results"] = comparison_results
        st.session_state["comparison_kpis"]    = comparison_kpis
        st.session_state["comparison_videos"]  = comparison_videos
        st.success("All trackers complete!")

    # ── Results display ──────────────────────────────────────────────────────
    if "comparison_results" in st.session_state:
        import plotly.graph_objects as go
        from utils.analytics import compare_trackers

        comparison_results = st.session_state["comparison_results"]
        comparison_kpis    = st.session_state["comparison_kpis"]
        comparison_videos  = st.session_state.get("comparison_videos", {})

        # KPI table
        st.markdown('<div class="section-header">KPI Comparison Table</div>', unsafe_allow_html=True)
        colors_map = {
            "Detection Only": "#38bdf8",
            "SimpleIoU":      "#4ade80",
            "SORT":           "#f472b6",
            "ByteTrack":      "#fb923c",
            "BoT-SORT":       "#a78bfa",
        }
        rows = []
        for tracker, kpis in comparison_kpis.items():
            rows.append({
                "Tracker":           tracker,
                "Avg Players/Frame": kpis.get("avg_detections", 0),
                "Max Players":       kpis.get("max_detections", 0),
                "Avg Confidence":    kpis.get("avg_confidence", 0),
                "Avg FPS":           kpis.get("avg_fps", 0),
                "Unique Track IDs":  kpis.get("unique_track_ids", 0),
                "Total Detections":  kpis.get("total_detections", 0),
            })
        df_cmp = pd.DataFrame(rows)
        st.dataframe(df_cmp.set_index("Tracker"), use_container_width=True)

        # Bar chart comparison
        st.markdown('<div class="section-header">Visual Comparison</div>', unsafe_allow_html=True)
        st.plotly_chart(compare_trackers(comparison_results), use_container_width=True)

        # Frame-level line chart
        st.markdown('<div class="section-header">Detection Count per Frame</div>', unsafe_allow_html=True)
        fig_line = go.Figure()
        color_list = ["#38bdf8", "#4ade80", "#f472b6", "#fb923c", "#a78bfa"]
        for i, (tracker, res) in enumerate(comparison_results.items()):
            fig_line.add_trace(go.Scatter(
                x=[r["frame_idx"] for r in res],
                y=[r["detection_count"] for r in res],
                mode="lines", name=tracker,
                line=dict(color=color_list[i % len(color_list)], width=2),
            ))
        fig_line.update_layout(
            xaxis_title="Frame", yaxis_title="Players Detected",
            template="plotly_dark", height=380,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=20, t=40, b=40),
        )
        st.plotly_chart(fig_line, use_container_width=True)

        # Per-tracker annotated video downloads
        if comparison_videos:
            st.markdown('<div class="section-header">Annotated Videos</div>', unsafe_allow_html=True)
            vid_cols = st.columns(len(comparison_videos))
            for col, (tracker, vid_path) in zip(vid_cols, comparison_videos.items()):
                with col:
                    color = colors_map.get(tracker, "#38bdf8")
                    st.markdown(f"""<div style='text-align:center;color:{color};
                                    font-weight:700;margin-bottom:6px;'>{tracker}</div>""",
                                unsafe_allow_html=True)
                    if vid_path and os.path.exists(vid_path):
                        with open(vid_path, "rb") as vf:
                            st.download_button(
                                f"⬇️ Download",
                                data=vf.read(),
                                file_name=f"{tracker.replace(' ','_').lower()}_annotated.mp4",
                                mime="video/mp4",
                                use_container_width=True,
                                key=f"dl_{tracker}",
                            )
                        kpis = comparison_kpis.get(tracker, {})
                        st.caption(
                            f"Players: {kpis.get('avg_detections','—')} avg  |  "
                            f"IDs: {kpis.get('unique_track_ids','—')}"
                        )
                    else:
                        st.caption("Video unavailable")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPORT & REPORT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💾 Export & Report":
    st.title("💾 Export & Report")

    if not st.session_state.get("analysis_done"):
        st.warning("⚠️ Run an analysis first on the **Run Analysis** page.")
        st.stop()

    from utils.export_utils import results_to_csv_bytes, generate_pdf_report

    results       = st.session_state["frame_results"]
    kpis          = st.session_state["kpis"]
    tracker_type  = st.session_state.get("tracker_type", "Unknown")
    video_name    = st.session_state.get("video_name", "")
    out_video     = st.session_state.get("output_video_path", "")

    st.markdown('<div class="section-header">Downloads</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📊 Detection Data (CSV)**")
        csv_bytes = results_to_csv_bytes(results, tracker_type)
        st.download_button(
            "⬇️ Download CSV", csv_bytes,
            file_name=f"detections_{tracker_type.replace(' ','_').lower()}.csv",
            mime="text/csv", use_container_width=True,
        )
        st.caption("Per-frame bounding boxes, confidence & track IDs.")

    with col2:
        st.markdown("**📄 PDF Report**")
        pdf_bytes = generate_pdf_report(kpis, tracker_type, video_name)
        if pdf_bytes:
            st.download_button(
                "⬇️ Download PDF", pdf_bytes,
                file_name=f"report_{tracker_type.replace(' ','_').lower()}.pdf",
                mime="application/pdf", use_container_width=True,
            )
        else:
            st.info("Install fpdf2 to enable PDF export.")
        st.caption("Full analytics report with KPIs and tracker config.")

    with col3:
        st.markdown("**🎬 Annotated Video (MP4)**")
        if out_video and os.path.exists(out_video):
            with open(out_video, "rb") as vf:
                st.download_button(
                    "⬇️ Download Video", vf.read(),
                    file_name=f"annotated_{tracker_type.replace(' ','_').lower()}.mp4",
                    mime="video/mp4", use_container_width=True,
                )
        else:
            st.info("Run analysis to generate the output video.")
        st.caption("H264 video with motion trails, ID labels & corner dots.")

    st.markdown("---")
    st.markdown('<div class="section-header">Analysis Summary</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tracker",                tracker_type)
    c2.metric("Frames Analyzed",        kpis.get("total_frames"))
    c3.metric("Total Detections",       kpis.get("total_detections"))
    c4.metric("Unique Players Tracked", kpis.get("unique_track_ids"))

    from utils.analytics import frame_results_to_df
    st.markdown('<div class="section-header">Frame Data Preview</div>', unsafe_allow_html=True)
    df = frame_results_to_df(results)
    st.dataframe(df.head(50), use_container_width=True)
