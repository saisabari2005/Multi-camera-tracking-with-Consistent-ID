"""
visualize.py — Bird's-eye view rendering of global trajectories on floor plan.

Renders all global tracks onto a top-down world coordinate canvas.
Each track gets:
  - A unique colour (golden-ratio hue spacing)
  - A filled circle at current world position
  - A fading trail showing the last 30 positions
  - A ``G{id}`` label

Output:
  - ``output/output_birdseye.mp4``  — video of all annotated frames
  - ``output/viz_frames/``          — PNG snapshot every 10 frames
"""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from utils.io_utils import load_json
from utils.visualization import (
    draw_detections,
    draw_frame_info,
    draw_trails,
    id_to_color,
    make_canvas,
    world_to_canvas,
)

logger = logging.getLogger(__name__)

# Canvas dimensions — aspect ratio matches WildTrack world (1200 cm × 3600 cm)
CANVAS_W: int = 400     # pixels  (1200 cm / 3.0)
CANVAS_H: int = 720     # pixels  (3600 cm / 5.0)  — portrait orientation

TRAIL_LENGTH: int = 30  # number of past positions to draw as trail
SNAPSHOT_EVERY: int = 10  # save PNG every N frames

# Video codec
FOURCC: int = cv2.VideoWriter_fourcc(*"mp4v")
VIDEO_FPS: float = 4.0     # slow enough to follow individual tracks


# ---------------------------------------------------------------------------
# Trajectory → per-frame lookup
# ---------------------------------------------------------------------------

def _build_frame_lookup(
    global_trajectories: List[Dict],
) -> Tuple[List[int], Dict[int, List[Dict]]]:
    """Build sorted frame list and per-frame observation lookup.

    Args:
        global_trajectories: Global trajectory list from
                              ``global_trajectories.json``.

    Returns:
        Tuple of:
          - ``sorted_frames``: sorted list of unique frame IDs.
          - ``frame_obs``: ``{frame_id: [obs_dict_with_global_id]}``
    """
    from collections import defaultdict

    frame_obs: Dict[int, List[Dict]] = defaultdict(list)
    for traj in global_trajectories:
        gid = traj["global_id"]
        for obs in traj.get("observations", []):
            fid = obs.get("frame_id")
            if fid is not None and "world_xy" in obs:
                frame_obs[fid].append({
                    "global_id": gid,
                    "world_xy": obs["world_xy"],
                    "cam_id": obs.get("cam_id", "?"),
                    "local_track_id": obs.get("local_track_id", -1),
                })

    sorted_frames = sorted(frame_obs.keys())
    return sorted_frames, frame_obs


# ---------------------------------------------------------------------------
# Main visualizer
# ---------------------------------------------------------------------------

def run_visualization(
    trajectories_path: Path,
    output_dir: Path,
    floor_plan_path: Optional[str] = None,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    trail_length: int = TRAIL_LENGTH,
    snapshot_every: int = SNAPSHOT_EVERY,
    video_fps: float = VIDEO_FPS,
) -> None:
    """Render global trajectories as a bird's-eye view video.

    Args:
        trajectories_path: Path to ``global_trajectories.json``.
        output_dir: Directory to write video and PNG snapshots.
        floor_plan_path: Optional path to a floor plan image for background.
        canvas_w: Canvas width in pixels.
        canvas_h: Canvas height in pixels.
        trail_length: Number of past positions to draw as trail.
        snapshot_every: Save PNG snapshot every N annotated frames.
        video_fps: Frame rate of output video.
    """
    trajectories_path = Path(trajectories_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = output_dir / "viz_frames"
    viz_dir.mkdir(parents=True, exist_ok=True)

    if not trajectories_path.exists():
        logger.error("Global trajectories file not found: %s", trajectories_path)
        return

    logger.info("Loading global trajectories for visualization...")
    global_trajectories = load_json(trajectories_path)

    if not global_trajectories:
        logger.warning("Empty trajectories — nothing to visualise")
        return

    sorted_frames, frame_obs = _build_frame_lookup(global_trajectories)
    logger.info(
        "Rendering %d frames, %d global tracks",
        len(sorted_frames),
        len(global_trajectories),
    )

    # Video writer
    video_path = output_dir / "output_birdseye.mp4"
    writer = cv2.VideoWriter(
        str(video_path), FOURCC, video_fps, (canvas_w, canvas_h)
    )
    if not writer.isOpened():
        logger.warning(
            "VideoWriter could not open — video will not be saved. "
            "Check codec availability."
        )
        writer = None

    # Per-track trail buffer: deque of canvas (col, row) pixel coords
    trail_buffer: Dict[int, Deque[Tuple[int, int]]] = {}

    base_canvas = make_canvas(canvas_w, canvas_h, floor_plan_path)

    for frame_idx, frame_id in enumerate(
        tqdm(sorted_frames, desc="Rendering frames", unit="frame")
    ):
        # Fresh canvas from base
        canvas = base_canvas.copy()

        observations = frame_obs[frame_id]

        # Update trail buffer with current positions
        for obs in observations:
            gid = obs["global_id"]
            pt = world_to_canvas(obs["world_xy"], canvas_w, canvas_h)
            if gid not in trail_buffer:
                trail_buffer[gid] = deque(maxlen=trail_length)
            trail_buffer[gid].append(pt)

        # Draw trails (faded path lines)
        active_gids = {obs["global_id"] for obs in observations}
        active_trails = {gid: trail_buffer[gid] for gid in active_gids if gid in trail_buffer}
        draw_trails(canvas, active_trails, trail_length)

        # Draw current positions
        draw_detections(canvas, observations, canvas_w, canvas_h)

        # Frame info overlay
        draw_frame_info(canvas, frame_id, len(active_gids))

        # Write to video
        if writer is not None:
            writer.write(canvas)

        # Save PNG snapshot
        if frame_idx % snapshot_every == 0:
            snap_path = viz_dir / f"frame_{frame_id:08d}.png"
            cv2.imwrite(str(snap_path), canvas)
            logger.debug("Saved snapshot → %s", snap_path)

    if writer is not None:
        writer.release()
        logger.info("Bird's-eye video saved → %s", video_path)

    # Final frame snapshot regardless of interval
    if sorted_frames:
        last_frame_id = sorted_frames[-1]
        canvas = base_canvas.copy()
        for obs in frame_obs[last_frame_id]:
            gid = obs["global_id"]
            if gid in trail_buffer:
                draw_trails(canvas, {gid: trail_buffer[gid]}, trail_length)
        draw_detections(canvas, frame_obs[last_frame_id], canvas_w, canvas_h)
        draw_frame_info(canvas, last_frame_id, len(frame_obs[last_frame_id]))
        final_path = viz_dir / f"frame_{last_frame_id:08d}_final.png"
        cv2.imwrite(str(final_path), canvas)

    n_snapshots = len(list(viz_dir.glob("*.png")))
    logger.info(
        "Visualization complete: %d PNG snapshots in %s", n_snapshots, viz_dir
    )
    print(f"\n[visualize] Bird's-eye video → {video_path}")
    print(f"[visualize] PNG snapshots   → {viz_dir}  ({n_snapshots} files)")
