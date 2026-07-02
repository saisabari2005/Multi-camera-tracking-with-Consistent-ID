"""
project.py — Load calibration and project foot-points to world coordinates.

Reads ``output/tracklets_C{N}.json`` files, applies the per-camera
image-to-world homography (computed from K, rvec, tvec), and outputs
``output/world_tracklets_C{N}.json`` with a ``world_xy`` field added to
each tracklet dict.

WildTrack world space:
  X ∈ [0, 1200] cm  (480 grid cols × 2.5 cm)
  Y ∈ [0, 3600] cm  (1440 grid rows × 2.5 cm)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

from utils.calibration import load_all_homographies, project_to_world
from utils.io_utils import load_json, save_json

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-camera projection
# ---------------------------------------------------------------------------

def project_camera_tracklets(
    tracklets: List[Dict],
    H: np.ndarray,
    cam_id: str,
) -> List[Dict]:
    """Add ``world_xy`` field to each tracklet by projecting its foot-point.

    Args:
        tracklets: List of tracklet dicts from ``detect_track.py``.
        H: 3×3 image-to-world homography for this camera.
        cam_id: Camera ID (used for debug logging only).

    Returns:
        New list of dicts with ``world_xy: [X, Y]`` added.
        Tracklets where projection fails are skipped with a warning.
    """
    projected: List[Dict] = []
    n_skip = 0

    for tkl in tracklets:
        foot = tkl.get("foot_point")
        if foot is None or len(foot) != 2:
            logger.debug("Skipping tracklet with missing foot_point in cam %s", cam_id)
            n_skip += 1
            continue

        try:
            world_xy = project_to_world(foot, H)
        except Exception as exc:
            logger.warning(
                "Projection failed for cam %s frame %d track %d: %s",
                cam_id, tkl.get("frame_id", -1), tkl.get("track_id", -1), exc,
            )
            n_skip += 1
            continue

        new_tkl = dict(tkl)
        new_tkl["world_xy"] = [float(world_xy[0]), float(world_xy[1])]
        projected.append(new_tkl)

    if n_skip > 0:
        logger.warning("Camera %s: skipped %d tracklets during projection", cam_id, n_skip)

    logger.debug(
        "Camera %s: projected %d / %d tracklets", cam_id, len(projected), len(tracklets)
    )
    return projected


# ---------------------------------------------------------------------------
# Main projection runner
# ---------------------------------------------------------------------------

def run_projection(
    data_root: Path,
    cameras: List[str],
    input_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> Dict[str, List[Dict]]:
    """Project tracklets from pixel space to world coordinates for all cameras.

    Reads ``{input_dir}/tracklets_{cam_id}.json``, applies homography,
    writes ``{output_dir}/world_tracklets_{cam_id}.json``.

    Args:
        data_root: Root of the WildTrack dataset (for calibration files).
        cameras: List of camera IDs to process.
        input_dir: Directory containing raw tracklet JSON files.
        output_dir: Directory to write world-coordinate tracklet JSON files.
        overwrite: Re-project even if output files already exist.

    Returns:
        ``{cam_id: world_tracklets}`` for all cameras.
    """
    data_root = Path(data_root)
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all homographies upfront
    logger.info("Loading homographies for cameras: %s", cameras)
    homographies = load_all_homographies(data_root, cameras)

    all_results: Dict[str, List[Dict]] = {}

    for cam_id in tqdm(cameras, desc="Project cameras", unit="cam"):
        out_path = output_dir / f"world_tracklets_{cam_id}.json"

        if out_path.exists() and not overwrite:
            logger.info(
                "Skipping projection for %s — output exists: %s", cam_id, out_path
            )
            try:
                all_results[cam_id] = load_json(out_path)
            except Exception as exc:
                logger.error("Failed to load existing %s: %s", out_path, exc)
                all_results[cam_id] = []
            continue

        # Retrieve homography
        H: Optional[np.ndarray] = homographies.get(cam_id)
        if H is None:
            logger.warning(
                "No homography for camera %s — skipping projection", cam_id
            )
            all_results[cam_id] = []
            continue

        # Load raw tracklets
        in_path = input_dir / f"tracklets_{cam_id}.json"
        if not in_path.exists():
            logger.warning(
                "Tracklet file not found for %s: %s — skipping", cam_id, in_path
            )
            all_results[cam_id] = []
            continue

        try:
            raw_tracklets = load_json(in_path)
        except Exception as exc:
            logger.error("Failed to load tracklets for %s: %s", cam_id, exc)
            all_results[cam_id] = []
            continue

        logger.info(
            "Projecting %d tracklets for camera %s", len(raw_tracklets), cam_id
        )

        world_tracklets = project_camera_tracklets(raw_tracklets, H, cam_id)
        all_results[cam_id] = world_tracklets

        save_json(world_tracklets, out_path)
        logger.info(
            "Saved world tracklets → %s (%d entries)", out_path, len(world_tracklets)
        )

    # Summary statistics
    total = sum(len(v) for v in all_results.values())
    logger.info(
        "Projection complete: %d total world tracklets across %d cameras",
        total, len(cameras),
    )
    return all_results
