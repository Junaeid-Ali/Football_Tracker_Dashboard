"""
Video processor — uses tracker implementations from tracker_utils.py
which are ported exactly from the football-player-tracker notebook.
"""
import cv2
import numpy as np
import subprocess
import os
import time
from collections import defaultdict


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_video_metadata(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    cap.release()
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration": round(duration, 2),
    }


def read_video_frames(video_path: str, max_frames: int = 300, resize: tuple = None):
    cap = cv2.VideoCapture(video_path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_frames)
    idx = 0
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            if resize:
                frame = cv2.resize(frame, resize)
            frames.append(frame)
        idx += 1
    cap.release()
    return frames, fps


def reencode_for_web(input_path: str, output_path: str) -> bool:
    """Re-encode mp4 to H264 for browser playback via ffmpeg."""
    try:
        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "fast",
            "-crf", "23",
            "-movflags", "+faststart",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=300)
        return result.returncode == 0
    except Exception:
        return False


# ── Drawing — exact match to notebook Cell 8 ─────────────────────────────────
def get_color(track_id):
    from utils.tracker_utils import PALETTE
    return PALETTE[int(track_id) % len(PALETTE)]


def draw_tracks_on_frame(frame, active_tracks, track_history,
                         class_names=None, title='', draw_trail=True):
    """
    Draws bounding boxes, ID labels, class names, and motion trails.
    Exact port of draw_tracks_on_frame from the tracker notebook (Cell 8).

    active_tracks : list of (track_id, x1, y1, x2, y2, cls)
    track_history : dict  track_id -> list of (cx, cy) centres
    """
    if class_names is None:
        class_names = {0: 'footballer_0', 1: 'footballer_1'}

    canvas = frame.copy()

    # ── Draw motion trails ────────────────────────────────────────
    if draw_trail:
        for tid, x1, y1, x2, y2, cls in active_tracks:
            trail = track_history.get(tid, [])
            color = get_color(tid)
            for k in range(1, len(trail)):
                alpha = k / len(trail)
                pt1 = (int(trail[k - 1][0]), int(trail[k - 1][1]))
                pt2 = (int(trail[k][0]), int(trail[k][1]))
                thickness = max(1, int(3 * alpha))
                trail_color = tuple(int(c * alpha) for c in color)
                cv2.line(canvas, pt1, pt2, trail_color, thickness)
                cv2.circle(canvas, pt2, max(1, int(4 * alpha)), trail_color, -1)

    # ── Draw bounding boxes & labels ─────────────────────────────
    for tid, x1, y1, x2, y2, cls in active_tracks:
        color = get_color(tid)
        x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)

        cv2.rectangle(canvas, (x1i, y1i), (x2i, y2i), color, 2)

        label = f'ID{tid} {class_names.get(int(cls), str(cls))}'
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        lx, ly = x1i, max(y1i - 3, th + 3)
        cv2.rectangle(canvas, (lx, ly - th - baseline), (lx + tw, ly + baseline), color, -1)
        cv2.putText(canvas, label, (lx, ly), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

        for cx_, cy_ in [(x1i, y1i), (x2i, y1i), (x1i, y2i), (x2i, y2i)]:
            cv2.circle(canvas, (cx_, cy_), 3, color, -1)

    # ── Title overlay ─────────────────────────────────────────────
    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(canvas, title, (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


def draw_detections_only(frame, yolo_result, class_names=None, frame_idx=0, total=0):
    """Raw YOLO detections with class name + confidence, no track IDs."""
    if class_names is None:
        class_names = {0: 'footballer_0', 1: 'footballer_1'}
    canvas = frame.copy()
    for box in yolo_result.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
        conf = float(box.conf[0].cpu())
        cls = int(box.cls[0].cpu())
        label = f'{class_names.get(cls, str(cls))} {conf:.2f}'
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(canvas, label, (x1, max(y1 - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    n = len(yolo_result.boxes)
    title = f'Detection Only  |  Frame {frame_idx}/{total}  |  Dets: {n}'
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(canvas, title, (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


# ── Main pipeline ─────────────────────────────────────────────────────────────
def process_and_write_video(
    video_path: str,
    output_path: str,
    model,
    tracker_type: str = "Detection Only",
    conf_thresh: float = 0.45,
    max_frames: int = 0,
    progress_cb=None,
) -> tuple:
    """
    Stream every frame through YOLO + tracker, draw annotations, write H264 mp4.
    Returns (frame_results list, fps float).

    frame_results dicts: {frame_idx, boxes, track_ids, confs, fps,
                          detection_count, avg_conf}
    """
    from utils.tracker_utils import (
        apply_nms, write_bytetrack_yaml, write_botsort_yaml,
        SimpleIoUTracker, SORTTracker,
        CONF_THRESH, CLASS_NAMES, TRAIL_LENGTH
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 25.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    # Reduce FPS to 15 to compress file size
    fps = min(fps, 15.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Reduce resolution to 60% to compress file size
    scale_factor = 0.6
    width = int(width * scale_factor)
    height = int(height * scale_factor)

    total_to_process = min(max_frames, total_frames) if max_frames > 0 else total_frames

    output_dir = os.path.dirname(output_path)
    raw_path = output_path  # Keep as .mp4
    # Use FFV1 codec - most reliable
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    writer = cv2.VideoWriter(raw_path, fourcc, fps, (width, height))

    # ── Initialise tracker ────────────────────────────────────────
    simple_iou_tracker = None
    sort_tracker = None
    bytetrack_cfg_path = None
    botsort_cfg_path = None

    if tracker_type == "SimpleIoU":
        simple_iou_tracker = SimpleIoUTracker()
        track_history = simple_iou_tracker.track_history
    elif tracker_type == "SORT":
        sort_tracker = SORTTracker()
        track_history = sort_tracker.track_history
    elif tracker_type == "ByteTrack":
        bytetrack_cfg_path = write_bytetrack_yaml(output_dir)
        track_history = defaultdict(list)
    elif tracker_type == "BoT-SORT":
        botsort_cfg_path = write_botsort_yaml(output_dir)
        track_history = defaultdict(list)
    else:
        track_history = {}

    frame_results = []
    frame_idx = 0

    while cap.isOpened() and frame_idx < total_to_process:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()

        if tracker_type == "Detection Only":
            yolo_res = model(frame, conf=conf_thresh, verbose=False)[0]
            boxes, track_ids, confs = [], [], []
            for box in yolo_res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf_v = float(box.conf[0].cpu())
                boxes.append([float(x1), float(y1), float(x2), float(y2)])
                confs.append(conf_v)
                track_ids.append(len(track_ids))
            annotated = draw_detections_only(
                frame, yolo_res, CLASS_NAMES, frame_idx, total_to_process
            )

        elif tracker_type == "SimpleIoU":
            yolo_res = model(frame, conf=conf_thresh, verbose=False)[0]
            dets = []
            for box in yolo_res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf_v = float(box.conf[0].cpu())
                cls_v = int(box.cls[0].cpu())
                dets.append([float(x1), float(y1), float(x2), float(y2), conf_v, float(cls_v)])
            dets_arr = np.array(dets) if dets else np.empty((0, 6))
            dets_arr = apply_nms(dets_arr)
            active = simple_iou_tracker.update(dets_arr)
            boxes = [[t[1], t[2], t[3], t[4]] for t in active]
            track_ids = [t[0] for t in active]
            confs = [conf_thresh] * len(active)
            title = (f'SimpleIoU  |  Frame {frame_idx + 1}/{total_to_process}'
                     f'  |  Tracks: {len(active)}')
            annotated = draw_tracks_on_frame(
                frame, active, track_history, CLASS_NAMES, title=title
            )

        elif tracker_type == "SORT":
            yolo_res = model(frame, conf=conf_thresh, verbose=False)[0]
            dets = []
            for box in yolo_res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf_v = float(box.conf[0].cpu())
                cls_v = int(box.cls[0].cpu())
                dets.append([float(x1), float(y1), float(x2), float(y2), conf_v, float(cls_v)])
            dets_arr = np.array(dets) if dets else np.empty((0, 6))
            dets_arr = apply_nms(dets_arr)
            active = sort_tracker.update(dets_arr)
            boxes = [[t[1], t[2], t[3], t[4]] for t in active]
            track_ids = [t[0] for t in active]
            confs = [conf_thresh] * len(active)
            title = (f'SORT  |  Frame {frame_idx + 1}/{total_to_process}'
                     f'  |  Tracks: {len(active)}')
            annotated = draw_tracks_on_frame(
                frame, active, track_history, CLASS_NAMES, title=title
            )

        elif tracker_type in ("ByteTrack", "BoT-SORT"):
            cfg_path = bytetrack_cfg_path if tracker_type == "ByteTrack" else botsort_cfg_path
            try:
                yolo_res = model.track(
                    frame, conf=conf_thresh,
                    tracker=cfg_path,
                    persist=True, verbose=False
                )[0]
                active = []
                boxes, track_ids, confs = [], [], []
                if yolo_res.boxes.id is not None:
                    for box, tid, cls in zip(
                        yolo_res.boxes.xyxy,
                        yolo_res.boxes.id,
                        yolo_res.boxes.cls
                    ):
                        x1, y1, x2, y2 = box.cpu().numpy()
                        tid_i = int(tid.cpu())
                        cls_i = int(cls.cpu())
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2
                        track_history[tid_i].append((cx, cy))
                        if len(track_history[tid_i]) > TRAIL_LENGTH:
                            track_history[tid_i].pop(0)
                        active.append((tid_i, x1, y1, x2, y2, cls_i))
                        boxes.append([float(x1), float(y1), float(x2), float(y2)])
                        track_ids.append(tid_i)
                        confs.append(conf_thresh)
                title = (f'{tracker_type}  |  Frame {frame_idx + 1}/{total_to_process}'
                         f'  |  Tracks: {len(active)}')
                annotated = draw_tracks_on_frame(
                    frame, active, track_history, CLASS_NAMES, title=title
                )
            except Exception as e:
                yolo_res = model(frame, conf=conf_thresh, verbose=False)[0]
                boxes, track_ids, confs = [], [], []
                for box in yolo_res.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf_v = float(box.conf[0].cpu())
                    boxes.append([float(x1), float(y1), float(x2), float(y2)])
                    confs.append(conf_v)
                    track_ids.append(len(track_ids))
                annotated = draw_detections_only(
                    frame, yolo_res, CLASS_NAMES, frame_idx, total_to_process
                )
        else:
            boxes, track_ids, confs = [], [], []
            annotated = frame.copy()

        elapsed = time.time() - t0
        frame_fps = 1.0 / elapsed if elapsed > 0 else 0.0

        # Resize frame to match output dimensions
        annotated_resized = cv2.resize(annotated, (width, height))
        writer.write(annotated_resized)

        frame_results.append({
            "frame_idx": frame_idx,
            "boxes": boxes,
            "track_ids": track_ids,
            "confs": confs,
            "fps": frame_fps,
            "detection_count": len(boxes),
            "avg_conf": float(np.mean(confs)) if confs else 0.0,
        })

        frame_idx += 1
        if progress_cb:
            progress_cb(frame_idx, total_to_process)

    cap.release()
    writer.release()
    # Video is ready - no conversion needed

    return frame_results, fps


def save_annotated_video(frames: list, output_path: str, fps: float = 25.0):
    """Utility for saving pre-annotated frame lists."""
    if not frames:
        return
    h, w = frames[0].shape[:2]
    
    # Compress: reduce resolution to 60% and FPS to 15
    scale_factor = 0.6
    w = int(w * scale_factor)
    h = int(h * scale_factor)
    fps = min(fps, 15.0)
    
    raw_path = output_path  # Keep as .mp4
    # Use FFV1 codec - most reliable
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    out = cv2.VideoWriter(raw_path, fourcc, fps, (w, h))
    for frame in frames:
        # Resize frame before writing
        frame_resized = cv2.resize(frame, (w, h))
        out.write(frame_resized)
    out.release()
    # Video is ready - no conversion needed
