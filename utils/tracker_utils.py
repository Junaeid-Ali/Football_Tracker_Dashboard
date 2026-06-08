"""
Tracker utilities — ported exactly from the football-player-tracker notebook.

Trackers:
  1. SimpleIoU  — IoU matching + velocity prediction (Notebook Cell 4)
  2. SORT       — Kalman Filter + Hungarian matching  (Notebook Cell 5, tuned noise)
  3. ByteTrack  — Ultralytics built-in, custom YAML   (Notebook Cell 6)
  4. BoT-SORT   — Ultralytics built-in, custom YAML   (Notebook Cell 7)
"""
import numpy as np
import time
import os
import yaml
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

# ── Global config (from notebook Cell 2) ─────────────────────────────────────
CONF_THRESH  = 0.45
IOU_THRESH   = 0.45
MAX_AGE      = 8
MIN_HITS     = 1
TRAIL_LENGTH = 20
NMS_IOU_TH   = 0.45
FRAME_SIZE   = (640, 480)

PALETTE = [
    (0, 255, 128), (0, 128, 255), (255, 0, 128), (255, 128, 0),
    (128, 0, 255), (0, 255, 255), (255, 0, 255), (255, 255, 0),
    (0, 200, 100), (100, 0, 200), (200, 100, 0), (0, 100, 200),
    (200, 0, 100), (100, 200, 0), (50, 150, 250), (250, 150, 50),
]

CLASS_NAMES = {0: 'footballer_0', 1: 'footballer_1'}


def get_color(track_id):
    return PALETTE[int(track_id) % len(PALETTE)]


# ── NMS (from notebook Cell 3) ────────────────────────────────────────────────
def apply_nms(dets, iou_threshold=NMS_IOU_TH):
    """
    Non-Maximum Suppression on raw YOLO boxes.
    dets: np.array shape (N, 6) [x1, y1, x2, y2, conf, cls]
    """
    if len(dets) == 0:
        return dets
    order = np.argsort(dets[:, 4])[::-1]
    dets = dets[order]
    keep = []
    suppressed = np.zeros(len(dets), dtype=bool)
    for i in range(len(dets)):
        if suppressed[i]:
            continue
        keep.append(i)
        for j in range(i + 1, len(dets)):
            if suppressed[j]:
                continue
            xA = max(dets[i, 0], dets[j, 0])
            yA = max(dets[i, 1], dets[j, 1])
            xB = min(dets[i, 2], dets[j, 2])
            yB = min(dets[i, 3], dets[j, 3])
            inter = max(0, xB - xA) * max(0, yB - yA)
            aA = (dets[i, 2] - dets[i, 0]) * (dets[i, 3] - dets[i, 1])
            aB = (dets[j, 2] - dets[j, 0]) * (dets[j, 3] - dets[j, 1])
            union = aA + aB - inter
            if union > 0 and inter / union > iou_threshold:
                suppressed[j] = True
    return dets[keep]


# ── IoU helper ────────────────────────────────────────────────────────────────
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# TRACKER 1 — SimpleIoU + velocity prediction  (Notebook Cell 4)
# ══════════════════════════════════════════════════════════════════════════════
class SimpleIoUTracker:
    def __init__(self, iou_thresh=IOU_THRESH, max_age=MAX_AGE):
        self.iou_thresh    = iou_thresh
        self.max_age       = max_age
        self.tracks        = {}
        self.next_id       = 1
        self.track_history = defaultdict(list)

    def reset(self):
        self.tracks = {}
        self.next_id = 1
        self.track_history = defaultdict(list)

    def _predict_box(self, track):
        x1, y1, x2, y2 = track['bbox']
        vx, vy = track.get('vx', 0.0), track.get('vy', 0.0)
        return np.array([x1 + vx, y1 + vy, x2 + vx, y2 + vy])

    def _update_velocity(self, track, new_bbox):
        old_cx = (track['bbox'][0] + track['bbox'][2]) / 2
        old_cy = (track['bbox'][1] + track['bbox'][3]) / 2
        new_cx = (new_bbox[0] + new_bbox[2]) / 2
        new_cy = (new_bbox[1] + new_bbox[3]) / 2
        alpha = 0.6
        track['vx'] = alpha * (new_cx - old_cx) + (1 - alpha) * track.get('vx', 0.0)
        track['vy'] = alpha * (new_cy - old_cy) + (1 - alpha) * track.get('vy', 0.0)

    def update(self, detections):
        """
        detections: np.array shape (N, 6) [x1, y1, x2, y2, conf, cls]
        returns: list of (track_id, x1, y1, x2, y2, cls)
        """
        if len(detections) == 0:
            to_del = [tid for tid, t in self.tracks.items() if t['age'] >= self.max_age]
            for tid in to_del:
                del self.tracks[tid]
            for t in self.tracks.values():
                t['age'] += 1
            return []

        track_ids = list(self.tracks.keys())
        det_boxes = detections[:, :4]
        results = []

        if len(track_ids) == 0:
            for det in detections:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'bbox': det[:4], 'age': 0, 'hits': 1,
                    'cls': int(det[5]), 'vx': 0.0, 'vy': 0.0
                }
                cx = (det[0] + det[2]) / 2
                cy = (det[1] + det[3]) / 2
                self.track_history[tid].append((cx, cy))
                results.append((tid, *det[:4], int(det[5])))
            return results

        pred_boxes = [self._predict_box(self.tracks[t]) for t in track_ids]
        cost = np.zeros((len(track_ids), len(det_boxes)))
        for i, pb in enumerate(pred_boxes):
            for j, db in enumerate(det_boxes):
                cost[i, j] = 1 - iou(pb, db)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_tracks = set()
        matched_dets = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= (1 - self.iou_thresh):
                tid = track_ids[r]
                det = detections[c]
                self._update_velocity(self.tracks[tid], det[:4])
                self.tracks[tid]['bbox'] = det[:4]
                self.tracks[tid]['age'] = 0
                self.tracks[tid]['hits'] += 1
                cx = (det[0] + det[2]) / 2
                cy = (det[1] + det[3]) / 2
                self.track_history[tid].append((cx, cy))
                if len(self.track_history[tid]) > TRAIL_LENGTH:
                    self.track_history[tid].pop(0)
                results.append((tid, *det[:4], int(det[5])))
                matched_tracks.add(r)
                matched_dets.add(c)

        for j, det in enumerate(detections):
            if j not in matched_dets:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'bbox': det[:4], 'age': 0, 'hits': 1,
                    'cls': int(det[5]), 'vx': 0.0, 'vy': 0.0
                }
                cx = (det[0] + det[2]) / 2
                cy = (det[1] + det[3]) / 2
                self.track_history[tid].append((cx, cy))
                results.append((tid, *det[:4], int(det[5])))

        to_del = []
        for i, tid in enumerate(track_ids):
            if i not in matched_tracks:
                self.tracks[tid]['age'] += 1
                if self.tracks[tid]['age'] > self.max_age:
                    to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]

        return results


# ══════════════════════════════════════════════════════════════════════════════
# TRACKER 2 — SORT (Kalman Filter + Hungarian)  (Notebook Cell 5)
# ══════════════════════════════════════════════════════════════════════════════
class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox, cls):
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.cls = cls
        self.age = 0
        self.hits = 0
        self.hit_streak = 0
        self.time_since_update = 0
        self.history = []

        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=float)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=float)

        # FIXED noise (from notebook): R *2 (was *10), Q *0.1 (was *0.01)
        self.kf.R[2:, 2:] *= 2.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.1
        self.kf.Q[4:, 4:] *= 0.1
        self.kf.x[:4] = self._bbox_to_z(bbox)

    @staticmethod
    def _bbox_to_z(bbox):
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w / 2
        cy = y1 + h / 2
        s = w * h
        r = w / float(h) if h != 0 else 1
        return np.array([[cx], [cy], [s], [r]], dtype=float)

    @staticmethod
    def _z_to_bbox(x):
        # kf.x is shape (7,1) — flatten to 1D first so indexing gives true scalars
        xf = np.array(x).flatten()
        cx = float(xf[0])
        cy = float(xf[1])
        s  = float(xf[2])
        r  = float(xf[3])
        w = np.sqrt(abs(s * r))
        h = abs(s) / w if w != 0 else 1
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=float)

    def predict(self):
        if (float(np.array(self.kf.x[6]).flatten()[0]) +
                float(np.array(self.kf.x[2]).flatten()[0])) <= 0:
            self.kf.x[6] = 0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        pred_bbox = self._z_to_bbox(self.kf.x)
        self.history.append(pred_bbox)
        return pred_bbox

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))

    def get_state(self):
        return self._z_to_bbox(self.kf.x)


def associate_detections_to_trackers(dets, trks, iou_threshold=IOU_THRESH):
    if len(trks) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(dets)), np.empty((0,), dtype=int)
    cost = np.zeros((len(dets), len(trks)))
    for d, det in enumerate(dets):
        for t, trk in enumerate(trks):
            cost[d, t] = 1 - iou(det, trk)
    row_ind, col_ind = linear_sum_assignment(cost)
    matched, unmatched_d, unmatched_t = [], [], []
    for d in range(len(dets)):
        if d not in row_ind:
            unmatched_d.append(d)
    for t in range(len(trks)):
        if t not in col_ind:
            unmatched_t.append(t)
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] > 1 - iou_threshold:
            unmatched_d.append(r)
            unmatched_t.append(c)
        else:
            matched.append([r, c])
    return np.array(matched), np.array(unmatched_d), np.array(unmatched_t)


class SORTTracker:
    def __init__(self, max_age=MAX_AGE, min_hits=MIN_HITS, iou_threshold=IOU_THRESH):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.track_history = defaultdict(list)
        KalmanBoxTracker.count = 0

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        self.track_history = defaultdict(list)
        KalmanBoxTracker.count = 0

    def update(self, detections):
        """
        detections: np.array shape (N, 6) [x1, y1, x2, y2, conf, cls]
        returns: list of (track_id, x1, y1, x2, y2, cls)
        """
        self.frame_count += 1
        det_boxes = detections[:, :4] if len(detections) else np.empty((0, 4))

        trks = np.array([t.predict() for t in self.trackers])
        if len(trks) == 0:
            trks = np.empty((0, 4))

        matched, unmatched_d, unmatched_t = associate_detections_to_trackers(
            det_boxes, trks, self.iou_threshold
        )

        cls_map = {i: int(detections[i, 5]) for i in range(len(detections))}
        for m in matched:
            self.trackers[m[1]].update(det_boxes[m[0]])

        for i in unmatched_d:
            self.trackers.append(KalmanBoxTracker(det_boxes[i], cls_map.get(i, 0)))

        results = []
        survivors = []
        for t in self.trackers:
            if t.time_since_update <= self.max_age:
                survivors.append(t)
                if t.time_since_update == 0 and \
                   (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                    bbox = t.get_state()
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                    self.track_history[t.id].append((cx, cy))
                    if len(self.track_history[t.id]) > TRAIL_LENGTH:
                        self.track_history[t.id].pop(0)
                    results.append((t.id, *bbox, t.cls))
        self.trackers = survivors
        return results


# ══════════════════════════════════════════════════════════════════════════════
# YAML config writers for ByteTrack & BoT-SORT  (Notebook Cells 6 & 7)
# ══════════════════════════════════════════════════════════════════════════════
def write_bytetrack_yaml(output_dir: str) -> str:
    cfg = {
        'tracker_type':      'bytetrack',
        'track_high_thresh': CONF_THRESH,
        'track_low_thresh':  max(0.1, CONF_THRESH * 0.5),
        'new_track_thresh':  CONF_THRESH,
        'track_buffer':      MAX_AGE,
        'match_thresh':      0.65,
        'fuse_score':        True,
    }
    path = os.path.join(output_dir, 'bytetrack_custom.yaml')
    with open(path, 'w') as f:
        yaml.dump(cfg, f)
    return path


def write_botsort_yaml(output_dir: str) -> str:
    cfg = {
        'tracker_type':      'botsort',
        'track_high_thresh': CONF_THRESH,
        'track_low_thresh':  max(0.1, CONF_THRESH * 0.5),
        'new_track_thresh':  CONF_THRESH,
        'track_buffer':      MAX_AGE,
        'match_thresh':      0.65,
        'fuse_score':        True,
        'gmc_method':        'sparseOptFlow',
        'cmc_method':        'none',
        'with_reid':         False,
        'proximity_thresh':  0.5,
        'appearance_thresh': 0.25,
    }
    path = os.path.join(output_dir, 'botsort_custom.yaml')
    with open(path, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return path
