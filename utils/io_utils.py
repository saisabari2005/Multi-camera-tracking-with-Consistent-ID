"""
io_utils.py — JSON read/write helpers, frame enumeration, annotation loading.

Provides the shared I/O layer used by all pipeline modules.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def save_json(data: Any, path: Path) -> None:
    """Serialize *data* to a JSON file, creating parent directories as needed.

    Args:
        data: JSON-serialisable Python object.
        path: Destination file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    logger.debug("Saved JSON → %s", path)


def load_json(path: Path) -> Any:
    """Load and parse a JSON file.

    Args:
        path: Source file path.

    Returns:
        Parsed Python object (list, dict, etc.).

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Frame enumeration
# ---------------------------------------------------------------------------

def enumerate_frames(cam_dir: Path) -> List[Tuple[int, Path]]:
    """Return sorted (frame_id, image_path) pairs from a camera folder.

    Frame IDs are parsed from filenames of the form ``XXXXXXXX.png``.

    Args:
        cam_dir: Path to one camera's image directory (e.g. ``Image_subsets/C1/``).

    Returns:
        Sorted list of ``(frame_id, image_path)`` tuples.

    Raises:
        FileNotFoundError: If *cam_dir* does not exist.
    """
    cam_dir = Path(cam_dir)
    if not cam_dir.exists():
        raise FileNotFoundError(f"Camera directory not found: {cam_dir}")

    pairs: List[Tuple[int, Path]] = []
    for img_path in cam_dir.iterdir():
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        try:
            frame_id = int(img_path.stem)
        except ValueError:
            logger.warning("Skipping non-numeric image filename: %s", img_path.name)
            continue
        pairs.append((frame_id, img_path))

    pairs.sort(key=lambda x: x[0])
    logger.debug("Found %d frames in %s", len(pairs), cam_dir)
    return pairs


# ---------------------------------------------------------------------------
# Annotation loading
# ---------------------------------------------------------------------------

def load_annotations(ann_dir: Path) -> Dict[int, List[Dict]]:
    """Load all WildTrack annotation JSONs into a frame-indexed dictionary.

    Each annotation file is named ``XXXXXXXX.json`` where the stem is the
    frame ID.  The returned dict maps ``frame_id → list[person_dict]``.

    The function *does not* decode ``positionID`` — that is handled by
    ``calibration.decode_position_id``.

    Args:
        ann_dir: Path to ``annotations_positions/`` directory.

    Returns:
        ``{frame_id: [{"personID": int, "positionID": int, "views": [...]}]}``

    Raises:
        FileNotFoundError: If *ann_dir* does not exist.
    """
    ann_dir = Path(ann_dir)
    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {ann_dir}")

    annotations: Dict[int, List[Dict]] = {}
    json_files = sorted(ann_dir.glob("*.json"), key=lambda p: int(p.stem))

    if not json_files:
        logger.warning("No annotation JSON files found in %s", ann_dir)
        return annotations

    for json_path in json_files:
        try:
            frame_id = int(json_path.stem)
        except ValueError:
            logger.warning("Skipping non-numeric annotation file: %s", json_path.name)
            continue

        try:
            frame_data = load_json(json_path)
            annotations[frame_id] = frame_data
        except Exception as exc:
            logger.error("Failed to parse annotation %s: %s", json_path.name, exc)

    logger.info("Loaded annotations for %d frames from %s", len(annotations), ann_dir)
    return annotations


# ---------------------------------------------------------------------------
# Tracklet helpers
# ---------------------------------------------------------------------------

def merge_world_tracklets(cameras: List[str], input_dir: Path) -> List[Dict]:
    """Load all ``world_tracklets_C*.json`` files and return a flat list.

    Args:
        cameras: List of camera IDs, e.g. ``["C1", "C2", ...]``.
        input_dir: Directory containing the world tracklet JSON files.

    Returns:
        Flat list of all tracklet dicts across cameras and frames.
    """
    all_tracklets: List[Dict] = []
    for cam_id in cameras:
        path = Path(input_dir) / f"world_tracklets_{cam_id}.json"
        if not path.exists():
            logger.warning("World tracklet file not found: %s — skipping", path)
            continue
        tracklets = load_json(path)
        all_tracklets.extend(tracklets)
        logger.info("Loaded %d tracklets from %s", len(tracklets), path.name)
    return all_tracklets
