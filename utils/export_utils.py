import io
import pandas as pd
from datetime import datetime


def results_to_csv_bytes(frame_results: list, tracker_type: str = "") -> bytes:
    rows = []
    for r in frame_results:
        for i, box in enumerate(r["boxes"]):
            rows.append({
                "frame": r["frame_idx"],
                "track_id": r["track_ids"][i] if i < len(r["track_ids"]) else -1,
                "x1": round(box[0], 1),
                "y1": round(box[1], 1),
                "x2": round(box[2], 1),
                "y2": round(box[3], 1),
                "confidence": round(r["confs"][i], 3) if i < len(r["confs"]) else 0,
                "fps": round(r["fps"], 2),
                "tracker": tracker_type,
            })
    if not rows:
        rows = [{"frame": 0, "track_id": -1, "x1": 0, "y1": 0, "x2": 0, "y2": 0,
                 "confidence": 0, "fps": 0, "tracker": tracker_type}]
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def generate_pdf_report(kpis: dict, tracker_type: str, video_name: str = "") -> bytes:
    try:
        from fpdf import FPDF
    except ImportError:
        return b""

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_fill_color(14, 17, 23)
    pdf.rect(0, 0, 210, 297, "F")

    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(0, 255, 136)
    pdf.cell(0, 15, "Football Analytics Dashboard", new_x="LMARGIN", new_y="NEXT", align="C")

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(200, 200, 200)
    pdf.cell(0, 8, f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             new_x="LMARGIN", new_y="NEXT", align="C")
    if video_name:
        pdf.cell(0, 8, f"Video: {video_name}", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(0, 255, 136)
    pdf.cell(0, 10, f"Tracker: {tracker_type}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "Key Performance Indicators", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(200, 200, 200)
    pdf.ln(2)

    kpi_labels = {
        "total_frames": "Total Frames Analyzed",
        "avg_detections": "Average Players Detected",
        "max_detections": "Max Players in Frame",
        "min_detections": "Min Players in Frame",
        "avg_confidence": "Average Detection Confidence",
        "avg_fps": "Average Processing FPS",
        "unique_track_ids": "Unique Track IDs",
        "total_detections": "Total Detections",
    }
    for key, label in kpi_labels.items():
        if key in kpis:
            pdf.cell(95, 8, label + ":", border=0)
            pdf.cell(0, 8, str(kpis[key]), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(10)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 255, 136)
    pdf.cell(0, 8, "Model & Tracker Configuration", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(180, 180, 180)
    config_items = [
        ("Model", "YOLOv8 (best.pt) - Football Player Detection"),
        ("Classes", "footballer_0, footballer_1"),
        ("Confidence Threshold", "0.45"),
        ("IoU Threshold", "0.45"),
        ("Max Track Age", "8 frames"),
        ("Min Hits", "1"),
        ("Tracker", tracker_type),
    ]
    for k, v in config_items:
        pdf.cell(80, 7, k + ": ", border=0)
        pdf.cell(0, 7, v, new_x="LMARGIN", new_y="NEXT")

    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()
