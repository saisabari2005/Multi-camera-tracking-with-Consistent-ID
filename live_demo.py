"""
live_demo.py — Real-time multi-camera tracking live visualiser.

Streams cam1.mp4–cam7.mp4, runs YOLOv8 + ByteTrack per camera frame,
projects to world coordinates using homography, associates globally,
and shows a live OpenCV window:

 ┌──────────────────────────────────────────┬──────────┐
 │  [C1]  [C2]  [C3]  [C4]   4×2 mosaic   │  Stats   │
 │  [C5]  [C6]  [C7]  [ ]    with bboxes  │  Panel   │
 ├──────────────────────────────────────────┤          │
 │                                          │  Track   │
 │     Bird's-Eye Floor Plan (landscape)    │  Legend  │
 │     colour-coded trails per Global ID   │          │
 └──────────────────────────────────────────┴──────────┘

Controls:
    q / ESC   quit
    p         pause / resume
    s         save screenshot PNG
    +/-       increase / decrease playback speed
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

logger = logging.getLogger("live_demo")

# ── Dataset constants ──────────────────────────────────────────────────────────
CAMERAS = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
VIDEO_MAP = {
    "C1": "cam1.mp4", "C2": "cam2.mp4", "C3": "cam3.mp4",
    "C4": "cam4.mp4", "C5": "cam5.mp4", "C6": "cam6.mp4",
    "C7": "cam7.mp4",
}
PERSON_CLS      = 0
WILDTRACK_STEP  = 5       # annotation frame-ID step (0,5,10,…2000)
WORLD_DX        = 299.0   # cm – empirical origin X offset
WORLD_DY        = 896.0   # cm – empirical origin Y offset
WORLD_W_CM      = 1200.0  # 480 × 2.5 cm  (scene width)
WORLD_H_CM      = 3600.0  # 1440 × 2.5 cm (scene depth)
ANN_FPS_DEFAULT = 2.0     # WildTrack annotation cadence (Hz)
TRAIL_MAXLEN    = 40      # history length per global track

# ── 20-colour BGR palette ──────────────────────────────────────────────────────
_PALETTE: List[Tuple[int, int, int]] = [
    (0, 220, 0),   (0, 60, 230),  (230, 120, 0), (0, 230, 230),
    (230, 0, 230), (100, 0, 230), (0, 100, 230), (230, 100, 0),
    (0, 230, 100), (100, 230, 0), (230, 0, 100), (160, 160, 0),
    (0, 160, 160), (160, 0, 160), (200, 80, 30),  (30, 200, 80),
    (80, 30, 200), (200, 200, 30),(30, 200, 200), (200, 30, 200),
]

def _col(gid: int) -> Tuple[int, int, int]:
    return _PALETTE[int(gid) % len(_PALETTE)]

# ── Window geometry (1600 × 720) ───────────────────────────────────────────────
WIN_W, WIN_H      = 1600, 720

# Camera mosaic: 4 cols × 2 rows = 8 slots  (cameras are large for inspection)
GRID_COLS         = 4
GRID_ROWS         = 2
THUMB_W           = 320     # 320 × 180 = 16:9  (was 240×135)
THUMB_H           = 180
MOSAIC_W          = GRID_COLS * THUMB_W   # 1280
MOSAIC_H          = GRID_ROWS * THUMB_H   # 360

# Bird's-eye panel (compact strip below mosaic, same width)
BIRD_W            = MOSAIC_W             # 1280
BIRD_H            = WIN_H - MOSAIC_H    # 360  → compact BEV

# Right stats panel
PANEL_W           = WIN_W - MOSAIC_W    # 320
PANEL_H           = WIN_H               # 720

assert MOSAIC_W + PANEL_W == WIN_W, "Layout mismatch"
assert MOSAIC_H + BIRD_H  == WIN_H, "Layout mismatch"


# ── Online global tracker ──────────────────────────────────────────────────────
class OnlineGlobalTracker:
    """Robust cross-camera association using two-stage Hungarian matching
    with velocity prediction.

    Stage 1: Strict d_thresh gate for fresh active tracks (miss_count == 0).
    Stage 2: Relaxed 3x gate for coasting tracks (miss_count > 0),
             using EMA velocity-predicted positions.

    Each unique detection cluster gets a unique global ID that persists as long
    as the track is continuously matched (within t_thresh frames).
    """

    def __init__(self, d_thresh: float = 100.0, t_thresh: int = 60):
        self.d_thresh = d_thresh
        self.t_thresh = t_thresh
        self._active_tracks: List[Dict] = []
        # Each track: {"global_id": int, "last_world_xy": [x,y], "velocity": [vx,vy], "miss_count": int}
        self.trails: Dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_MAXLEN))
        self._next_id = 1

    # ── helpers ───────────────────────────────────────────────────────────────
    def _predicted_xy(self, track: Dict) -> np.ndarray:
        """Return last_world_xy shifted forward by velocity × miss_count."""
        xy  = np.array(track["last_world_xy"], dtype=np.float64)
        vel = np.array(track.get("velocity", [0.0, 0.0]), dtype=np.float64)
        miss = track.get("miss_count", 0)
        return xy + vel * min(miss, 5)   # cap prediction at 5 frames ahead

    @staticmethod
    def _ema_velocity(old_vel: List[float], displacement: np.ndarray, alpha: float = 0.4) -> List[float]:
        """Exponential moving average of frame-to-frame displacement."""
        old = np.array(old_vel, dtype=np.float64)
        return (alpha * displacement + (1.0 - alpha) * old).tolist()

    # ── cluster step ─────────────────────────────────────────────────────────
    def _cluster(self, dets):
        clusters: List[List] = []
        centroids: List[np.ndarray] = []
        for det in dets:
            cam_id, lid, wx, wy = det
            xy = np.array([wx, wy], dtype=np.float64)
            if not centroids:
                clusters.append([det]); centroids.append(xy)
                continue
            best_idx, best_dist = -1, self.d_thresh
            for idx, cluster in enumerate(clusters):
                if cam_id in {d[0] for d in cluster}:
                    continue
                d = np.linalg.norm(xy - centroids[idx])
                if d < best_dist:
                    best_dist = d; best_idx = idx
            if best_idx != -1:
                clusters[best_idx].append(det)
                n = len(clusters[best_idx])
                centroids[best_idx] = (centroids[best_idx] * (n - 1) + xy) / n
            else:
                clusters.append([det]); centroids.append(xy)
        return clusters, centroids

    # ── Hungarian helper ─────────────────────────────────────────────────────
    @staticmethod
    def _hungarian(track_xys, centroids, gate):
        """Return (matches, unmatched_tracks, unmatched_clusters) for given gate."""
        from scipy.optimize import linear_sum_assignment
        n_t, n_c = len(track_xys), len(centroids)
        if n_t == 0 or n_c == 0:
            return [], list(range(n_t)), list(range(n_c))
        cost = np.zeros((n_t, n_c), dtype=np.float64)
        for i, t_xy in enumerate(track_xys):
            for j, c_xy in enumerate(centroids):
                cost[i, j] = np.linalg.norm(t_xy - c_xy)
        row_ind, col_ind = linear_sum_assignment(cost)
        matched_t, matched_c, matches = set(), set(), []
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < gate:
                matches.append((int(r), int(c)))
                matched_t.add(r); matched_c.add(c)
        unmatched_t = [i for i in range(n_t) if i not in matched_t]
        unmatched_c = [j for j in range(n_c) if j not in matched_c]
        return matches, unmatched_t, unmatched_c

    # ── main update ──────────────────────────────────────────────────────────
    def update(
        self,
        dets: List[Tuple[str, int, float, float]],
    ) -> Dict[Tuple[str, int], int]:
        """Two-stage matching update. Returns {(cam_id, local_id): global_id}.

        Stage 1: strict gate for fresh active tracks (miss_count == 0).
        Stage 2: 3x relaxed gate for coasting tracks using velocity prediction.
        Unmatched clusters get a brand-new global ID (guaranteed unique).
        """
        if not dets:
            for track in self._active_tracks:
                track["miss_count"] += 1
            self._age_out_tracks()
            return {}

        clusters, centroids = self._cluster(dets)
        n_tracks = len(self._active_tracks)
        all_c = list(range(len(clusters)))

        # ── STAGE 1: fresh tracks, strict gate ───────────────────────────────
        fresh_idxs    = [i for i in range(n_tracks) if self._active_tracks[i]["miss_count"] == 0]
        coasting_idxs = [i for i in range(n_tracks) if self._active_tracks[i]["miss_count"] > 0]
        fresh_xys     = [np.array(self._active_tracks[i]["last_world_xy"]) for i in fresh_idxs]

        s1_local, _, _ = self._hungarian(fresh_xys, [centroids[j] for j in all_c], self.d_thresh)
        s1_matches = [(fresh_idxs[r], all_c[c]) for r, c in s1_local]
        matched_t = {r for r, _ in s1_matches}
        matched_c = {c for _, c in s1_matches}

        # ── STAGE 2: coasting tracks, 3x relaxed gate ────────────────────────
        rem_c     = [j for j in all_c if j not in matched_c]
        coast_xys = [self._predicted_xy(self._active_tracks[i]) for i in coasting_idxs]
        s2_local, _, _ = self._hungarian(coast_xys, [centroids[j] for j in rem_c], self.d_thresh * 3.0)
        s2_matches = [(coasting_idxs[r], rem_c[c]) for r, c in s2_local]
        for r, c in s2_matches:
            matched_t.add(r); matched_c.add(c)

        all_matches    = s1_matches + s2_matches
        unmatched_t    = [i for i in range(n_tracks) if i not in matched_t]
        unmatched_c    = [j for j in range(len(clusters)) if j not in matched_c]

        # ── Apply matched tracks ──────────────────────────────────────────────
        assign_map: Dict[Tuple[str, int], int] = {}
        for track_idx, cluster_idx in all_matches:
            track  = self._active_tracks[track_idx]
            gid    = track["global_id"]
            c_xy   = centroids[cluster_idx]
            old_xy = np.array(track["last_world_xy"], dtype=np.float64)

            track["velocity"]      = self._ema_velocity(track.get("velocity", [0.0, 0.0]), c_xy - old_xy)
            track["last_world_xy"] = c_xy.tolist()
            track["miss_count"]    = 0
            self.trails[gid].append((c_xy[0], c_xy[1]))
            for cam_id, lid, _, _ in clusters[cluster_idx]:
                assign_map[(cam_id, lid)] = gid

        # ── Brand-new unique global ID for every unmatched cluster ────────────
        for cluster_idx in unmatched_c:
            gid  = self._next_id; self._next_id += 1
            c_xy = centroids[cluster_idx]
            self._active_tracks.append({
                "global_id":     gid,
                "last_world_xy": c_xy.tolist(),
                "velocity":      [0.0, 0.0],
                "miss_count":    0,
            })
            self.trails[gid].append((c_xy[0], c_xy[1]))
            for cam_id, lid, _, _ in clusters[cluster_idx]:
                assign_map[(cam_id, lid)] = gid

        # ── Age unmatched active tracks ───────────────────────────────────────
        for track_idx in unmatched_t:
            self._active_tracks[track_idx]["miss_count"] += 1

        self._age_out_tracks()
        return assign_map

    def _age_out_tracks(self) -> None:
        """Delete tracks that have exceeded t_thresh consecutive missed frames."""
        surviving = []
        for track in self._active_tracks:
            if track["miss_count"] <= self.t_thresh:
                surviving.append(track)
            else:
                gid = track["global_id"]
                if gid in self.trails:
                    del self.trails[gid]
        self._active_tracks = surviving

    @property
    def active_count(self) -> int:
        return len(self._active_tracks)


# ── Model / tracker helpers ────────────────────────────────────────────────────
def _build_bytetrack(track_thresh=0.5, match_thresh=0.8, track_buffer=30) -> Any:
    import supervision as sv
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore", FutureWarning)
        return sv.ByteTrack(
            track_activation_threshold=track_thresh,
            lost_track_buffer=track_buffer,
            minimum_matching_threshold=match_thresh,
            frame_rate=2,
            minimum_consecutive_frames=1,
        )


def _load_yolo(model_name: str):
    from ultralytics import YOLO
    logger.info("Loading YOLO model: %s …", model_name)
    m = YOLO(model_name)
    logger.info("Model ready.")
    return m


def _load_homographies(data_root: Path) -> Dict[str, np.ndarray]:
    from utils.calibration import load_all_homographies
    H_all = load_all_homographies(data_root, CAMERAS)
    return {k: v for k, v in H_all.items() if v is not None}


def _project(H: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    """Image foot-point (u,v) px → world (wx,wy) cm."""
    from utils.calibration import project_to_world
    wx, wy = project_to_world([u, v], H)
    return float(wx), float(wy)


# ── Per-frame detection ────────────────────────────────────────────────────────
def _detect_frame(
    frame: np.ndarray,
    model: Any,
    tracker: Any,
    conf_thresh: float,
) -> List[Tuple[int, float, float, float, float]]:
    """
    Returns [(local_id, x1, y1, x2, y2), …]
    """
    import supervision as sv
    import torch

    # Use half precision (FP16) on CUDA for faster inference
    use_half = torch.cuda.is_available()

    results = model.predict(
        source=frame, conf=conf_thresh, classes=[PERSON_CLS],
        verbose=False, stream=False, imgsz=640, half=use_half
    )
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return []

    r = results[0]
    xyxy  = r.boxes.xyxy.cpu().numpy()
    conf  = r.boxes.conf.cpu().numpy()
    cls_  = r.boxes.cls.cpu().numpy().astype(int)
    mask  = cls_ == PERSON_CLS
    xyxy, conf = xyxy[mask], conf[mask]
    if len(xyxy) == 0:
        return []

    dets = sv.Detections(
        xyxy=xyxy, confidence=conf,
        class_id=np.zeros(len(xyxy), dtype=int),
    )
    tracked = tracker.update_with_detections(dets)
    if tracked is None or len(tracked) == 0 or tracked.tracker_id is None:
        return []

    out = []
    for i in range(len(tracked)):
        x1, y1, x2, y2 = tracked.xyxy[i]
        tid = int(tracked.tracker_id[i])
        out.append((tid, float(x1), float(y1), float(x2), float(y2)))
    return out


# ── Drawing helpers ────────────────────────────────────────────────────────────
def _draw_thumb(
    frame: np.ndarray,
    dets: List[Tuple[int, float, float, float, float]],
    gid_map: Dict[Tuple, int],
    cam_id: str,
    src_w: int, src_h: int,
) -> np.ndarray:
    """Return THUMB_W×THUMB_H BGR thumbnail with detection overlays."""
    thumb = cv2.resize(frame, (THUMB_W, THUMB_H))
    sx, sy = THUMB_W / src_w, THUMB_H / src_h

    for (lid, x1, y1, x2, y2) in dets:
        gid = gid_map.get((cam_id, lid), lid)
        col = _col(gid)
        tx1, ty1 = int(x1 * sx), int(y1 * sy)
        tx2, ty2 = int(x2 * sx), int(y2 * sy)

        # Bounding box
        cv2.rectangle(thumb, (tx1, ty1), (tx2, ty2), col, 1)

        # Global ID label with filled background
        label = f"G{gid}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.rectangle(thumb, (tx1, ty1 - lh - 3), (tx1 + lw + 2, ty1), col, -1)
        cv2.putText(thumb, label, (tx1 + 1, ty1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

    # Camera label (top-left)
    cv2.rectangle(thumb, (0, 0), (28, 16), (0, 0, 0), -1)
    cv2.putText(thumb, cam_id, (2, 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)

    # Track count (bottom-right)
    n_label = f"{len(dets)}t"
    cv2.putText(thumb, n_label, (THUMB_W - 26, THUMB_H - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)
    return thumb


def _build_mosaic(
    frames: Dict[str, np.ndarray],
    dets_map: Dict[str, List],
    gid_map: Dict[Tuple, int],
    cameras: List[str],
    src_w: int, src_h: int,
) -> np.ndarray:
    """4×2 camera grid."""
    mosaic = np.full((MOSAIC_H, MOSAIC_W, 3), 22, dtype=np.uint8)
    for idx, cam in enumerate(cameras):
        row = idx // GRID_COLS
        col = idx % GRID_COLS
        if row >= GRID_ROWS:
            break
        y0, x0 = row * THUMB_H, col * THUMB_W

        if cam in frames and frames[cam] is not None:
            thumb = _draw_thumb(
                frames[cam], dets_map.get(cam, []),
                gid_map, cam, src_w, src_h,
            )
        else:
            thumb = np.full((THUMB_H, THUMB_W, 3), 30, dtype=np.uint8)
            cv2.putText(thumb, f"{cam} N/A", (8, THUMB_H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1)

        mosaic[y0:y0 + THUMB_H, x0:x0 + THUMB_W] = thumb
        # Grid border
        cv2.rectangle(mosaic, (x0, y0), (x0 + THUMB_W - 1, y0 + THUMB_H - 1),
                      (50, 50, 50), 1)

    return mosaic


def _world_to_px(
    wx: float, wy: float,
    canvas_w: int = BIRD_W,
    canvas_h: int = BIRD_H,
    pad: float = 80.0,
) -> Tuple[int, int]:
    """
    Landscape bird's-eye: Y-world (depth, 3600 cm) → horizontal pixel axis
                          X-world (width, 1200 cm) → vertical pixel axis
    """
    u = int((wy + pad) / (WORLD_H_CM + 2 * pad) * canvas_w)
    v = int((wx + pad) / (WORLD_W_CM + 2 * pad) * canvas_h)
    return (max(0, min(canvas_w - 1, u)),
            max(0, min(canvas_h - 1, v)))


def _build_birdeye(trails: Dict[int, deque]) -> np.ndarray:
    """Landscape 960×450 bird's-eye floor plan with colour-coded trails."""
    canvas = np.full((BIRD_H, BIRD_W, 3), 18, dtype=np.uint8)

    # Subtle grid
    for xi in range(0, BIRD_W, BIRD_W // 12):
        cv2.line(canvas, (xi, 0), (xi, BIRD_H), (35, 35, 35), 1)
    for yi in range(0, BIRD_H, BIRD_H // 5):
        cv2.line(canvas, (0, yi), (BIRD_W, yi), (35, 35, 35), 1)

    # Scene boundary box
    p0 = _world_to_px(0.0, 0.0)
    p1 = _world_to_px(WORLD_W_CM, WORLD_H_CM)
    cv2.rectangle(canvas, p0, p1, (70, 70, 70), 1)

    # Trails and dots per global ID
    for gid, trail in trails.items():
        pts = list(trail)
        if not pts:
            continue
        col = _col(gid)
        n = len(pts)
        # Faded trail
        for j in range(1, n):
            alpha = j / n
            faded = tuple(int(c * (0.2 + 0.8 * alpha)) for c in col)
            p_prev = _world_to_px(*pts[j - 1])
            p_curr = _world_to_px(*pts[j])
            cv2.line(canvas, p_prev, p_curr, faded, 1)

        # Current position dot
        cx, cy = _world_to_px(*pts[-1])
        cv2.circle(canvas, (cx, cy), 6, col, -1)
        cv2.circle(canvas, (cx, cy), 7, (255, 255, 255), 1)

        # ID label
        label = str(gid)
        cv2.putText(canvas, label, (cx + 8, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1)

    # Axis labels
    cv2.putText(canvas, "Y (depth) →", (BIRD_W // 2 - 50, BIRD_H - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
    cv2.putText(canvas, "X", (4, BIRD_H // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)

    # Title
    cv2.putText(canvas, "Bird's-Eye Floor Plan  (world coords, cm)",
                (BIRD_W // 2 - 140, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1)

    return canvas


def _build_panel(
    trails: Dict[int, deque],
    fps: float,
    ann_frame: int,
    n_samples: int,
    paused: bool,
    step_ms: int,
) -> np.ndarray:
    """Right-side stats + legend panel."""
    panel = np.full((PANEL_H, PANEL_W, 3), 14, dtype=np.uint8)

    # ── Header ────────────────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, 0), (PANEL_W, 44), (30, 30, 30), -1)
    cv2.putText(panel, "LIVE TRACKING", (10, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 200, 255), 1)
    cv2.line(panel, (0, 44), (PANEL_W, 44), (60, 60, 60), 1)

    # ── Stats ─────────────────────────────────────────────────────────────────
    progress = ann_frame / (n_samples * WILDTRACK_STEP) if n_samples > 0 else 0
    status_col = (0, 80, 200) if paused else (0, 180, 60)
    status_txt = "PAUSED" if paused else "RUNNING"

    rows = [
        ("Frame",   f"{ann_frame:05d} / {n_samples * WILDTRACK_STEP:05d}", (180, 180, 180)),
        ("Tracks",  str(len(trails)),                                        (0, 220, 220)),
        ("FPS",     f"{fps:.1f}",                                            (180, 180, 180)),
        ("Status",  status_txt,                                              status_col),
        ("Speed",   f"step x1  ({step_ms}ms delay)",                        (120, 120, 120)),
    ]
    for i, (lbl, val, col) in enumerate(rows):
        y = 68 + i * 32
        cv2.putText(panel, lbl, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1)
        cv2.putText(panel, val, (80, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

    # Progress bar
    pb_y = 230
    cv2.rectangle(panel, (10, pb_y), (PANEL_W - 10, pb_y + 8), (40, 40, 40), -1)
    bar_end = 10 + int((PANEL_W - 20) * min(progress, 1.0))
    cv2.rectangle(panel, (10, pb_y), (bar_end, pb_y + 8), (0, 160, 255), -1)

    # ── Divider + Controls ────────────────────────────────────────────────────
    cv2.line(panel, (0, 248), (PANEL_W, 248), (50, 50, 50), 1)
    ctrl_rows = [
        "Controls",
        "q / ESC  quit",
        "p        pause",
        "s        screenshot",
        "+ / -    speed",
    ]
    for i, txt in enumerate(ctrl_rows):
        col = (0, 180, 255) if i == 0 else (90, 90, 90)
        sz  = 0.42 if i > 0 else 0.45
        cv2.putText(panel, txt, (10, 270 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, sz, col, 1)

    # ── Legend ────────────────────────────────────────────────────────────────
    cv2.line(panel, (0, 386), (PANEL_W, 386), (50, 50, 50), 1)
    cv2.putText(panel, "Active IDs", (10, 406),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 180, 255), 1)

    active = sorted(trails.keys())[:14]  # show up to 14
    for i, gid in enumerate(active):
        col = _col(gid)
        row_y = 420 + i * 21
        if row_y + 16 > PANEL_H:
            break
        # Colour swatch
        cv2.rectangle(panel, (10, row_y), (22, row_y + 12), col, -1)
        # Label
        cv2.putText(panel, f"ID {gid:3d}", (28, row_y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 170, 170), 1)

    return panel


# ── Main ───────────────────────────────────────────────────────────────────────
def normalize_camera_names(cam_input: Any) -> List[str]:
    from typing import Any
    if not cam_input:
        return []
    if isinstance(cam_input, str):
        parts = [c.strip() for c in cam_input.split(",") if c.strip()]
    elif isinstance(cam_input, list):
        parts = []
        for c in cam_input:
            c_str = str(c).strip()
            if "," in c_str:
                parts.extend([item.strip() for item in c_str.split(",") if item.strip()])
            else:
                parts.append(c_str)
    else:
        parts = [str(cam_input).strip()]

    normalized = []
    for part in parts:
        part_upper = part.upper()
        if part_upper.startswith("CAM"):
            cam_num = part_upper[3:]
            normalized.append(f"C{cam_num}")
        elif part_upper.startswith("C") and part_upper[1:].isdigit():
            normalized.append(part_upper)
        else:
            normalized.append(part)
    return normalized


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Live multi-camera tracking demo (WildTrack)"
    )
    p.add_argument("--config",      default="default.yaml",
                   help="Path to a YAML configuration file.")
    p.add_argument("--data_root",   default="../Wildtrack",
                   help="WildTrack dataset root (for calibrations/)")
    p.add_argument("--video_dir",   default=None,
                   help="Directory with cam1.mp4–cam7.mp4 (default=data_root)")
    p.add_argument("--model",       default="yolov8n.pt",
                   help="YOLOv8 model (yolov8n.pt / yolov8m.pt / …)")
    p.add_argument("--conf_thresh", type=float, default=0.35,
                   help="Detection confidence threshold")
    p.add_argument("--ann_fps",     type=float, default=ANN_FPS_DEFAULT,
                   help="Annotation Hz (2.0 for WildTrack)")
    p.add_argument("--video_step",  type=int,   default=None,
                   help="Frame step for video processing (set to 1 to process every frame)")
    p.add_argument("--max_frames",  type=int,   default=None,
                   help="Maximum number of frames to process (null/None for entire video)")
    p.add_argument("--d_thresh",    type=float, default=150.0,
                   help="Global association distance threshold (cm)")
    p.add_argument("--t_thresh",    type=int,   default=60,
                   help="Maximum age gap (frames) to keep a dead global track")
    p.add_argument("--cameras",     nargs="+",  default=CAMERAS,
                   help="Cameras to process")
    p.add_argument("--delay_ms",    type=int,   default=1,
                   help="cv2.waitKey delay between frames (ms); increase to slow down")
    p.add_argument("--max_workers", type=int,   default=4,
                   help="Parallel YOLO threads")
    p.add_argument("--window",      default="WildTrack — Live Multi-Camera Tracking")

    # Pre-parse config file
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="default.yaml")
    pre_args, _ = pre_parser.parse_known_args()

    config_dict = {}
    if pre_args.config:
        cfg_path = Path(pre_args.config)
        if cfg_path.exists():
            try:
                import yaml
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    config_dict = yaml.safe_load(fh) or {}
            except Exception as exc:
                print(f"Warning: Failed to load config from {cfg_path}: {exc}")

    if config_dict:
        p.set_defaults(**config_dict)

    return p.parse_args()


class CameraFrameReader:
    """Reads frames from a cv2.VideoCapture in a background thread sequentially."""
    def __init__(self, cam_id: str, cap: cv2.VideoCapture, step: int, max_frames: Optional[int]):
        self.cam_id = cam_id
        self.cap = cap
        self.step = step
        self.max_frames = max_frames
        self.queue = queue.Queue(maxsize=2)
        self.stopped = False
        self.thread = threading.Thread(target=self._read_loop, name=f"Reader-{cam_id}", daemon=True)
        self.thread.start()

    def _read_loop(self):
        try:
            frame_count = 0
            while not self.stopped:
                if self.max_frames is not None and frame_count >= self.max_frames:
                    break

                # For frame_count = 0, read first frame. For subsequent frame_counts,
                # skip step - 1 frames using grab()
                success = True
                if frame_count > 0:
                    for _ in range(self.step - 1):
                        if not self.cap.grab():
                            success = False
                            break
                if not success:
                    break

                ret, frame = self.cap.read()
                if not ret or frame is None:
                    break

                # Put frame into queue; blocks if queue is full
                while not self.stopped:
                    try:
                        self.queue.put((frame_count, frame), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                frame_count += 1
        except Exception as exc:
            logger.error("Error in CameraFrameReader for %s: %s", self.cam_id, exc, exc_info=True)
        finally:
            # Signal EOF by putting None
            try:
                self.queue.put((None, None), timeout=0.5)
            except Exception:
                pass

    def stop(self):
        self.stopped = True
        # Drain queue to allow the thread to unblock and finish
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = parse_args()

    data_root = Path(args.data_root)
    video_dir = Path(args.video_dir) if args.video_dir else data_root
    cameras   = normalize_camera_names(args.cameras)
    delay_ms  = args.delay_ms

    # ── Load assets ───────────────────────────────────────────────────────────
    shared_model = _load_yolo(args.model)
    homographies = _load_homographies(data_root)
    trackers     = {cam: _build_bytetrack() for cam in cameras}
    g_tracker = OnlineGlobalTracker(d_thresh=args.d_thresh, t_thresh=args.t_thresh)

    # ── Open videos ───────────────────────────────────────────────────────────
    caps: Dict[str, cv2.VideoCapture] = {}
    video_fps = 30.0
    for cam in cameras:
        vname = VIDEO_MAP.get(cam, f"cam{cam[1:]}.mp4")
        vpath = video_dir / vname
        if not vpath.exists():
            logger.warning("Video not found: %s — skipping %s", vpath, cam)
            continue
        cap = cv2.VideoCapture(str(vpath))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps > 0:
                video_fps = fps
            caps[cam] = cap
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            logger.info("Opened %-12s  %6d frames @ %.1f fps", vpath.name, total, fps)
        else:
            logger.error("Cannot open video: %s", vpath)

    if not caps:
        logger.error("No camera videos found. Exiting.")
        sys.exit(1)

    step = args.video_step if args.video_step is not None else max(1, round(video_fps / args.ann_fps))
    total_vfr = int(next(iter(caps.values())).get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames is not None:
        n_samples = min(args.max_frames, total_vfr // step + 1)
    else:
        n_samples = total_vfr // step + 1
    src_w, src_h = 1920, 1080   # WildTrack frame size

    logger.info("Step=%d  Samples=%d  Cameras=%s", step, n_samples, list(caps.keys()))
    logger.info("Press 'q' to quit, 'p' to pause, 's' to screenshot, '+'/'-' for speed")

    # ── Window ────────────────────────────────────────────────────────────────
    cv2.namedWindow(args.window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window, WIN_W, WIN_H)

    # ── Shared Pipeline and GUI State ─────────────────────────────────────────
    pipeline_state = {
        "last_frames": {},
        "last_dets": {},
        "last_gid_map": {},
    }
    gui_state = {
        "paused": False,
        "delay_ms": delay_ms,
        "stopped": False,
    }
    display_queue = queue.Queue(maxsize=5)
    screenshot_n = 0

    active_cams = list(caps.keys())

    def _render(ann_idx: int, fps_hist: deque) -> np.ndarray:
        """Assemble the full 1280×720 display canvas."""
        avg_fps = sum(fps_hist) / max(len(fps_hist), 1)
        mosaic  = _build_mosaic(pipeline_state["last_frames"], pipeline_state["last_dets"],
                                pipeline_state["last_gid_map"], cameras, src_w, src_h)
        bird    = _build_birdeye(g_tracker.trails)
        panel   = _build_panel(
            g_tracker.trails, avg_fps,
            ann_idx * WILDTRACK_STEP, n_samples,
            gui_state["paused"], gui_state["delay_ms"],
        )
        c = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        c[:MOSAIC_H, :MOSAIC_W]   = mosaic
        c[MOSAIC_H:, :MOSAIC_W]   = bird
        c[:, MOSAIC_W:]            = panel
        # Dividers
        cv2.line(c, (MOSAIC_W, 0), (MOSAIC_W, WIN_H), (60, 60, 60), 1)
        cv2.line(c, (0, MOSAIC_H), (MOSAIC_W, MOSAIC_H), (60, 60, 60), 1)
        return c

    # ── Video Writer ──────────────────────────────────────────────────────────
    video_writer = None
    pipeline_thread = None
    readers = {}

    try:
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        out_video_path = output_dir / "live_demo.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            str(out_video_path),
            fourcc,
            4.0,  # 4 FPS matches visual cadence
            (WIN_W, WIN_H)
        )
        if not video_writer.isOpened():
            logger.warning("Could not open VideoWriter for saving live video.")
            video_writer = None
        else:
            logger.info("Saving live video output to: %s", out_video_path)

        # ── Start Reader Threads ──────────────────────────────────────────────
        for cam_id in active_cams:
            readers[cam_id] = CameraFrameReader(cam_id, caps[cam_id], step, args.max_frames)

        def run_pipeline() -> None:
            import torch
            import supervision as sv
            use_half = torch.cuda.is_available()
            
            ann_idx = 0
            fps_hist = deque(maxlen=10)
            was_paused = False

            try:
                while ann_idx < n_samples and not gui_state["stopped"]:
                    # Handle pause
                    if gui_state["paused"]:
                        if not was_paused:
                            # Render one frame to show "PAUSED" state on stats panel
                            canvas = _render(ann_idx, fps_hist)
                            try:
                                display_queue.put(canvas.copy(), timeout=0.5)
                            except Exception:
                                pass
                            was_paused = True
                        time.sleep(0.05)
                        continue
                    else:
                        was_paused = False

                    t0 = time.perf_counter()

                    # Fetch frame from each camera's queue
                    frames_this_step = {}
                    eof_detected = False
                    for cam_id in active_cams:
                        reader = readers[cam_id]
                        try:
                            _, frame = reader.queue.get(timeout=5.0)
                            if frame is None:
                                eof_detected = True
                                break
                            frames_this_step[cam_id] = frame
                        except queue.Empty:
                            logger.warning("Timeout waiting for frame from camera %s", cam_id)
                            eof_detected = True
                            break

                    if eof_detected or gui_state["stopped"]:
                        break

                    # Batch YOLO inference
                    frames_list = [frames_this_step[cam] for cam in active_cams]
                    results = shared_model.predict(
                        source=frames_list, conf=args.conf_thresh, classes=[PERSON_CLS],
                        verbose=False, stream=False, imgsz=640, half=use_half
                    )

                    # Update trackers and project to world coords
                    world_dets = []
                    for idx, cam_id in enumerate(active_cams):
                        r = results[idx]
                        frame = frames_this_step[cam_id]
                        pipeline_state["last_frames"][cam_id] = frame

                        if r.boxes is not None and len(r.boxes) > 0:
                            xyxy = r.boxes.xyxy.cpu().numpy()
                            conf = r.boxes.conf.cpu().numpy()
                            cls_ = r.boxes.cls.cpu().numpy().astype(int)
                            mask = cls_ == PERSON_CLS
                            xyxy, conf = xyxy[mask], conf[mask]
                        else:
                            xyxy = np.empty((0, 4), dtype=np.float32)
                            conf = np.empty((0,), dtype=np.float32)

                        dets = sv.Detections(
                            xyxy=xyxy, confidence=conf,
                            class_id=np.zeros(len(xyxy), dtype=int),
                        )
                        tracked = trackers[cam_id].update_with_detections(dets)

                        cam_dets = []
                        if tracked is not None and len(tracked) > 0 and tracked.tracker_id is not None:
                            for j in range(len(tracked)):
                                x1, y1, x2, y2 = tracked.xyxy[j]
                                tid = int(tracked.tracker_id[j])
                                cam_dets.append((tid, float(x1), float(y1), float(x2), float(y2)))

                        pipeline_state["last_dets"][cam_id] = cam_dets

                        # Project to world space
                        H = homographies.get(cam_id)
                        if H is not None:
                            for (lid, x1, y1, x2, y2) in cam_dets:
                                fu = (x1 + x2) / 2.0
                                fv = float(y2)
                                try:
                                    wx, wy = _project(H, fu, fv)
                                    if -400 < wx < 1600 and -1200 < wy < 4800:
                                        world_dets.append((cam_id, lid, wx, wy))
                                except Exception:
                                    pass

                    pipeline_state["last_gid_map"] = g_tracker.update(world_dets)

                    elapsed = time.perf_counter() - t0
                    fps_hist.append(1.0 / max(elapsed, 1e-4))
                    avg_fps = sum(fps_hist) / max(len(fps_hist), 1)

                    canvas = _render(ann_idx, fps_hist)
                    if video_writer is not None:
                        video_writer.write(canvas)

                    # Push rendered canvas to display queue (blocks if display falls behind)
                    while not gui_state["stopped"]:
                        try:
                            display_queue.put(canvas.copy(), timeout=0.1)
                            break
                        except queue.Full:
                            continue

                    if ann_idx % 20 == 0:
                        logger.info(
                            "ann_frame=%05d  global_tracks=%2d  fps=%.1f",
                            ann_idx * WILDTRACK_STEP, g_tracker.active_count, avg_fps,
                        )

                    ann_idx += 1

            except Exception as e:
                logger.error("Error in pipeline thread: %s", e, exc_info=True)
            finally:
                # Push None sentinel to display queue to signal EOF
                try:
                    display_queue.put(None, timeout=1.0)
                except Exception:
                    pass

        # ── Start Pipeline Thread ─────────────────────────────────────────────
        pipeline_thread = threading.Thread(target=run_pipeline, name="PipelineWorker", daemon=True)
        pipeline_thread.start()

        # ── GUI Main Loop ─────────────────────────────────────────────────────
        last_canvas = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        cv2.putText(last_canvas, "Initializing pipeline...", (WIN_W // 2 - 100, WIN_H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        cv2.imshow(args.window, last_canvas)

        while not gui_state["stopped"]:
            wait_time = 50 if gui_state["paused"] else gui_state["delay_ms"]
            key = cv2.waitKey(wait_time) & 0xFF

            if key in (ord('q'), 27):
                logger.info("Quit requested by user.")
                gui_state["stopped"] = True
                break
            elif key == ord('p'):
                gui_state["paused"] = not gui_state["paused"]
                logger.info("Paused=%s", gui_state["paused"])
            elif key == ord('s'):
                fname = f"live_screenshot_{screenshot_n:04d}.png"
                cv2.imwrite(fname, last_canvas)
                logger.info("Screenshot saved: %s", fname)
                screenshot_n += 1
            elif key == ord('+') or key == ord('='):
                gui_state["delay_ms"] = max(1, gui_state["delay_ms"] - 10)
            elif key == ord('-') or key == ord('_'):
                gui_state["delay_ms"] = min(500, gui_state["delay_ms"] + 10)

            try:
                canvas = display_queue.get(timeout=0.01)
                if canvas is None:
                    logger.info("Pipeline processing thread finished.")
                    break
                last_canvas = canvas
            except queue.Empty:
                pass

            cv2.imshow(args.window, last_canvas)

    except KeyboardInterrupt:
        logger.info("Demo interrupted by user.")
    except Exception as exc:
        logger.error("Demo failed with exception: %s", exc, exc_info=True)
    finally:
        # ── Cleanup ───────────────────────────────────────────────────────────
        gui_state["stopped"] = True
        
        # Stop and join pipeline thread
        if pipeline_thread is not None and pipeline_thread.is_alive():
            pipeline_thread.join(timeout=2.0)

        # Stop camera readers
        for reader in readers.values():
            reader.stop()

        # Release video capture handles
        for cap in caps.values():
            cap.release()

        # Release video writer
        if video_writer is not None:
            video_writer.release()
            logger.info("Live video writer released.")

        cv2.destroyAllWindows()
        logger.info("Live demo complete.")


if __name__ == "__main__":
    main()
