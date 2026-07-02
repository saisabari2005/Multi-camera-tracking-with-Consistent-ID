"""
visualization.py — Color mapping and drawing helpers for bird's-eye view rendering.

Provides reusable primitives used by both visualize.py (video output) and
any debug tooling that overlays tracks on the floor plan canvas.
"""

from __future__ import annotations

import colorsys
import logging
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# WildTrack world extent in cm (matches calibration.py constants)
WORLD_X_MAX: float = 1200.0   # cm
WORLD_Y_MAX: float = 3600.0   # cm


# ---------------------------------------------------------------------------
# Color utilities
# ---------------------------------------------------------------------------

def id_to_color(global_id: int) -> Tuple[int, int, int]:
    """Map an integer global ID to a visually distinct BGR colour.

    Uses the golden-ratio hue spacing method so that consecutive IDs
    produce maximally separated hues.

    Args:
        global_id: Integer global track ID (zero-based or arbitrary).

    Returns:
        ``(B, G, R)`` tuple with values in ``[0, 255]``.
    """
    golden_ratio = 0.6180339887
    hue = (global_id * golden_ratio) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)   # OpenCV BGR


# ---------------------------------------------------------------------------
# Canvas coordinate transform
# ---------------------------------------------------------------------------

def world_to_canvas(
    world_xy: Tuple[float, float],
    canvas_w: int,
    canvas_h: int,
) -> Tuple[int, int]:
    """Map world (X, Y) in cm to canvas pixel coordinates.

    The world X-axis maps to canvas width and the Y-axis maps to canvas
    height.  Y is flipped so that increasing world-Y goes upward on canvas.

    Args:
        world_xy: ``(X, Y)`` in centimetres.
        canvas_w: Canvas width in pixels.
        canvas_h: Canvas height in pixels.

    Returns:
        ``(col, row)`` integer pixel coordinates on the canvas.
    """
    x, y = world_xy
    col = int(x / WORLD_X_MAX * canvas_w)
    # Flip Y so origin is bottom-left (natural for floor plans)
    row = int((1.0 - y / WORLD_Y_MAX) * canvas_h)

    col = max(0, min(canvas_w - 1, col))
    row = max(0, min(canvas_h - 1, row))
    return col, row


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------

def draw_trails(
    canvas: np.ndarray,
    trail_buffer: Dict[int, Deque[Tuple[int, int]]],
    trail_length: int = 30,
) -> None:
    """Draw trailing path lines for all active tracks in-place.

    Args:
        canvas: BGR canvas to draw on (modified in-place).
        trail_buffer: ``{global_id: deque of canvas (col, row) points}``.
        trail_length: Maximum number of past positions to draw.
    """
    for gid, pts in trail_buffer.items():
        if len(pts) < 2:
            continue
        color = id_to_color(gid)
        pts_list = list(pts)[-trail_length:]
        for i in range(1, len(pts_list)):
            alpha = i / len(pts_list)          # fade older segments
            faded = tuple(int(c * alpha) for c in color)
            cv2.line(canvas, pts_list[i - 1], pts_list[i], faded, thickness=2)


def draw_detections(
    canvas: np.ndarray,
    observations: List[Dict],
    canvas_w: int,
    canvas_h: int,
    radius: int = 8,
    font_scale: float = 0.55,
) -> None:
    """Draw circle + label for each active observation on the canvas.

    Args:
        canvas: BGR canvas to draw on (modified in-place).
        observations: List of observation dicts with keys
                      ``"global_id"``, ``"world_xy"``, ``"cam_id"``.
        canvas_w: Canvas width in pixels.
        canvas_h: Canvas height in pixels.
        radius: Circle radius in pixels.
        font_scale: OpenCV font scale for ID labels.
    """
    for obs in observations:
        gid = obs["global_id"]
        color = id_to_color(gid)
        pt = world_to_canvas(obs["world_xy"], canvas_w, canvas_h)

        # Filled circle
        cv2.circle(canvas, pt, radius, color, thickness=-1)
        # Outline for visibility
        cv2.circle(canvas, pt, radius, (255, 255, 255), thickness=1)

        # Label: "G{id}" above circle
        label = f"G{gid}"
        text_pos = (pt[0] + radius + 2, pt[1] - radius)
        cv2.putText(
            canvas,
            label,
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness=1,
            lineType=cv2.LINE_AA,
        )


def make_canvas(
    canvas_w: int = 480,
    canvas_h: int = 720,
    floor_plan_path: Optional[str] = None,
) -> np.ndarray:
    """Create the base canvas for bird's-eye rendering.

    If a floor plan image path is provided and the file exists, it is
    resized to ``(canvas_w, canvas_h)`` and used as the background.
    Otherwise a dark-grey canvas is created.

    Args:
        canvas_w: Canvas width in pixels.
        canvas_h: Canvas height in pixels.
        floor_plan_path: Optional path to a floor plan image.

    Returns:
        BGR NumPy array of shape ``(canvas_h, canvas_w, 3)``.
    """
    if floor_plan_path is not None:
        import os
        if os.path.exists(floor_plan_path):
            bg = cv2.imread(floor_plan_path)
            if bg is not None:
                bg = cv2.resize(bg, (canvas_w, canvas_h))
                logger.info("Using floor plan image: %s", floor_plan_path)
                return bg
            logger.warning("Could not read floor plan image: %s", floor_plan_path)

    canvas = np.full((canvas_h, canvas_w, 3), fill_value=30, dtype=np.uint8)
    # Draw a subtle grid
    grid_lines_x = 6   # every 200 cm on X axis
    grid_lines_y = 18  # every 200 cm on Y axis
    grid_color = (55, 55, 55)
    for i in range(1, grid_lines_x):
        x = int(i / grid_lines_x * canvas_w)
        cv2.line(canvas, (x, 0), (x, canvas_h), grid_color, 1)
    for j in range(1, grid_lines_y):
        y = int(j / grid_lines_y * canvas_h)
        cv2.line(canvas, (0, y), (canvas_w, y), grid_color, 1)
    return canvas


def draw_frame_info(
    canvas: np.ndarray,
    frame_id: int,
    n_active: int,
) -> None:
    """Overlay frame number and active track count on the canvas (in-place).

    Args:
        canvas: BGR canvas to annotate.
        frame_id: Current frame index.
        n_active: Number of currently active global tracks.
    """
    text = f"Frame {frame_id:06d}  |  Active: {n_active}"
    cv2.putText(
        canvas,
        text,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        thickness=2,
        lineType=cv2.LINE_AA,
    )
