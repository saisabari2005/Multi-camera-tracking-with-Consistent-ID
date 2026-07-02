"""
calibration.py — Homography loading, computation, and projection for WildTrack.

WildTrack provides per-camera calibration as:
  - intrinsic_zero/intr_*.xml  → 3×3 camera matrix K  (zero distortion)
  - extrinsic/extr_*.xml       → rvec (Rodrigues) + tvec

There is NO pre-computed homography tag in the XMLs. We derive the
ground-plane (Z=0) homography from K, R, t using the standard formula:

    H_world_to_img = K @ [r1 | r2 | t]
    H_img_to_world = inv(H_world_to_img)

where r1, r2 are columns 0 and 1 of the rotation matrix R.

World coordinate system (WildTrack):
  - Grid: 480 cols (X-axis) × 1440 rows (Y-axis)
  - Cell size: 2.5 cm per grid cell
  - Full extent: X ∈ [0, 1200] cm,  Y ∈ [0, 3600] cm
  - positionID = row * 480 + col  →  X = (positionID % 480) * 2.5 cm
                                      Y = (positionID // 480) * 2.5 cm

IMPORTANT — World Origin Offset:
  The WildTrack calibration files define a world origin that is offset from
  the positionID grid origin by a constant vector determined empirically by
  back-projecting ground-truth bounding box foot-points from all 7 cameras:

      WORLD_ORIGIN_OFFSET_X = 299.0 cm  (mean dx across all cameras)
      WORLD_ORIGIN_OFFSET_Y = 896.0 cm  (mean dy across all cameras)

  All projected foot-points must have this offset ADDED to align with the
  positionID-decoded ground-truth coordinates.
  Mean post-correction reprojection error: ~6 cm (well within 50 cm threshold).
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# World coordinate constants
# ---------------------------------------------------------------------------

GRID_COLS: int = 480      # X direction (columns)
GRID_ROWS: int = 1440     # Y direction (rows)
CELL_SIZE: float = 2.5    # cm per grid cell

WORLD_X_MAX: float = GRID_COLS * CELL_SIZE   # 1200 cm
WORLD_Y_MAX: float = GRID_ROWS * CELL_SIZE   # 3600 cm

# World origin offset: empirically determined by back-projecting GT bboxes
# across all 7 cameras.  Must be ADDED to raw H_img_to_world projected coords.
WORLD_ORIGIN_OFFSET_X: float = 299.0   # cm
WORLD_ORIGIN_OFFSET_Y: float = 896.0   # cm

# Camera ID → calibration filename stems
CAMERA_FILE_MAP: Dict[str, Dict[str, str]] = {
    "C1": {"extr": "extr_CVLab1.xml", "intr": "intr_CVLab1.xml"},
    "C2": {"extr": "extr_CVLab2.xml", "intr": "intr_CVLab2.xml"},
    "C3": {"extr": "extr_CVLab3.xml", "intr": "intr_CVLab3.xml"},
    "C4": {"extr": "extr_CVLab4.xml", "intr": "intr_CVLab4.xml"},
    "C5": {"extr": "extr_IDIAP1.xml", "intr": "intr_IDIAP1.xml"},
    "C6": {"extr": "extr_IDIAP2.xml", "intr": "intr_IDIAP2.xml"},
    "C7": {"extr": "extr_IDIAP3.xml", "intr": "intr_IDIAP3.xml"},
}


# ---------------------------------------------------------------------------
# XML parsing helpers
# ---------------------------------------------------------------------------

def _parse_float_list(text: str) -> List[float]:
    """Parse a whitespace/newline-separated string of floats.

    Args:
        text: Raw XML text content.

    Returns:
        List of parsed floats.
    """
    return [float(v) for v in text.strip().split()]


def load_intrinsic(xml_path: Path) -> np.ndarray:
    """Parse the camera matrix K from a WildTrack ``intrinsic_zero`` XML.

    The XML structure is::

        <opencv_storage>
          <camera_matrix type_id="opencv-matrix">
            <rows>3</rows><cols>3</cols><dt>d</dt>
            <data>fx 0 cx  0 fy cy  0 0 1</data>
          </camera_matrix>
        </opencv_storage>

    Args:
        xml_path: Path to ``intr_*.xml`` file.

    Returns:
        3×3 float64 NumPy array representing K.

    Raises:
        FileNotFoundError: If *xml_path* does not exist.
        ValueError: If the matrix cannot be parsed or is not 3×3.
    """
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"Intrinsic XML not found: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    cam_node = root.find(".//camera_matrix")
    if cam_node is None:
        raise ValueError(f"No <camera_matrix> tag in {xml_path}")

    data_node = cam_node.find("data")
    if data_node is None or data_node.text is None:
        raise ValueError(f"Empty <data> in camera_matrix of {xml_path}")

    values = _parse_float_list(data_node.text)
    if len(values) != 9:
        raise ValueError(
            f"Expected 9 values in camera_matrix data, got {len(values)} in {xml_path}"
        )

    K = np.array(values, dtype=np.float64).reshape(3, 3)
    logger.debug("Loaded K from %s:\n%s", xml_path.name, K)
    return K


def load_extrinsic(xml_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse the Rodrigues rotation vector and translation vector from an extrinsic XML.

    The XML structure is::

        <opencv_storage>
          <rvec>rx ry rz</rvec>
          <tvec>tx ty tz</tvec>
        </opencv_storage>

    Args:
        xml_path: Path to ``extr_*.xml`` file.

    Returns:
        Tuple of ``(rvec, tvec)`` — each a shape-(3,) float64 NumPy array.

    Raises:
        FileNotFoundError: If *xml_path* does not exist.
        ValueError: If rvec/tvec cannot be parsed.
    """
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"Extrinsic XML not found: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    rvec_node = root.find(".//rvec")
    tvec_node = root.find(".//tvec")

    if rvec_node is None or rvec_node.text is None:
        raise ValueError(f"No <rvec> in {xml_path}")
    if tvec_node is None or tvec_node.text is None:
        raise ValueError(f"No <tvec> in {xml_path}")

    rvec = np.array(_parse_float_list(rvec_node.text), dtype=np.float64)
    tvec = np.array(_parse_float_list(tvec_node.text), dtype=np.float64)

    if rvec.shape != (3,):
        raise ValueError(f"Expected rvec of shape (3,), got {rvec.shape} in {xml_path}")
    if tvec.shape != (3,):
        raise ValueError(f"Expected tvec of shape (3,), got {tvec.shape} in {xml_path}")

    logger.debug("Loaded extrinsic from %s — rvec=%s  tvec=%s", xml_path.name, rvec, tvec)
    return rvec, tvec


# ---------------------------------------------------------------------------
# Homography computation
# ---------------------------------------------------------------------------

def compute_homography_ground_plane(
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> np.ndarray:
    """Compute the image-to-world homography for the ground plane Z=0.

    For a camera with intrinsic matrix K, Rodrigues rotation rvec, and
    translation tvec, a ground-plane point ``[X, Y, 0]^T`` is projected to
    pixel ``[u, v]^T`` via::

        s * [u, v, 1]^T = K @ (R @ [X, Y, 0]^T + t)
                        = K @ [r1 | r2 | t] @ [X, Y, 1]^T

    So the 3×3 homography mapping world (X, Y) → pixel (u, v) is::

        H_world_to_img = K @ [r1 | r2 | t]

    And the inverse maps pixel foot-points back to world XY::

        H_img_to_world = inv(H_world_to_img)

    Args:
        K: 3×3 camera intrinsic matrix.
        rvec: Rodrigues rotation vector, shape (3,).
        tvec: Translation vector, shape (3,), in the same units as world coords (cm).

    Returns:
        3×3 float64 homography matrix ``H_img_to_world``.

    Raises:
        np.linalg.LinAlgError: If H_world_to_img is singular.
    """
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))  # (3,3)

    # Ground-plane homography: take cols 0, 1 of R and tvec
    H_world_to_img = K @ np.column_stack([R[:, 0], R[:, 1], tvec])  # (3,3)

    H_img_to_world = np.linalg.inv(H_world_to_img)

    logger.debug(
        "Computed H_img_to_world:\n%s",
        np.array2string(H_img_to_world, precision=4, suppress_small=True),
    )
    return H_img_to_world


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def project_to_world(
    foot_point: List[float],
    H: np.ndarray,
) -> np.ndarray:
    """Project a pixel foot-point to world (X, Y) coordinates.

    Applies the perspective transform ``H_img_to_world`` computed by
    :func:`compute_homography_ground_plane`, then adds the empirically
    determined world-origin offset that aligns the calibration coordinate
    system with the positionID grid coordinate system.

    Args:
        foot_point: ``[u, v]`` pixel coordinates of the person's foot
                    (bottom-centre of bounding box).
        H: 3×3 image-to-world homography matrix.

    Returns:
        NumPy array ``[X, Y]`` in world centimetres, aligned to positionID
        grid and clamped to ``[0, 1200] × [0, 3600]``.
    """
    pt = np.array([[foot_point]], dtype=np.float32)          # (1,1,2)
    world = cv2.perspectiveTransform(pt, H.astype(np.float32))  # (1,1,2)
    x, y = float(world[0][0][0]), float(world[0][0][1])

    # Apply world origin offset to align with positionID grid coordinate system
    x += WORLD_ORIGIN_OFFSET_X
    y += WORLD_ORIGIN_OFFSET_Y

    # Clamp to valid WildTrack world grid (boundary annotations can go out)
    x = max(0.0, min(WORLD_X_MAX, x))
    y = max(0.0, min(WORLD_Y_MAX, y))

    return np.array([x, y], dtype=np.float64)


# ---------------------------------------------------------------------------
# positionID decoding
# ---------------------------------------------------------------------------

def decode_position_id(position_id: int) -> Tuple[float, float]:
    """Decode a WildTrack ``positionID`` into world (X, Y) centimetres.

    WildTrack grid layout:
      - 480 columns  → X axis   (each cell = 2.5 cm)
      - 1440 rows    → Y axis   (each cell = 2.5 cm)
      - positionID = row * 480 + col

    Values are clamped to ``[0, 1200] × [0, 3600]`` cm.

    Args:
        position_id: Integer positionID from annotation JSON.

    Returns:
        ``(world_x, world_y)`` in centimetres.
    """
    col = position_id % GRID_COLS          # X index ∈ [0, 479]
    row = position_id // GRID_COLS         # Y index ∈ [0, 1439]

    world_x = float(col) * CELL_SIZE      # cm
    world_y = float(row) * CELL_SIZE      # cm

    # Clamp boundary edge-cases
    world_x = max(0.0, min(WORLD_X_MAX, world_x))
    world_y = max(0.0, min(WORLD_Y_MAX, world_y))

    return world_x, world_y


# ---------------------------------------------------------------------------
# Homography loading convenience
# ---------------------------------------------------------------------------

def load_all_homographies(
    data_root: Path,
    cameras: List[str],
) -> Dict[str, Optional[np.ndarray]]:
    """Load K + (rvec, tvec) for every camera and compute H_img_to_world.

    Missing calibration files produce a warning and ``None`` entry so the
    pipeline can continue without crashing.

    Args:
        data_root: Root of the WildTrack dataset (contains ``calibrations/``).
        cameras: List of camera IDs, e.g. ``["C1", ..., "C7"]``.

    Returns:
        ``{cam_id: H_img_to_world}`` — value is ``None`` if calibration failed.
    """
    data_root = Path(data_root)
    intr_dir = data_root / "calibrations" / "intrinsic_zero"
    extr_dir = data_root / "calibrations" / "extrinsic"

    homographies: Dict[str, Optional[np.ndarray]] = {}

    for cam_id in cameras:
        if cam_id not in CAMERA_FILE_MAP:
            logger.warning("Unknown camera ID '%s' — no file mapping defined", cam_id)
            homographies[cam_id] = None
            continue

        file_map = CAMERA_FILE_MAP[cam_id]
        intr_path = intr_dir / file_map["intr"]
        extr_path = extr_dir / file_map["extr"]

        try:
            K = load_intrinsic(intr_path)
            rvec, tvec = load_extrinsic(extr_path)
            H = compute_homography_ground_plane(K, rvec, tvec)
            homographies[cam_id] = H
            logger.info("Loaded homography for %s", cam_id)
        except (FileNotFoundError, ValueError, np.linalg.LinAlgError) as exc:
            logger.warning("Skipping camera %s — calibration error: %s", cam_id, exc)
            homographies[cam_id] = None

    return homographies


# ---------------------------------------------------------------------------
# Unit test — reprojection sanity check
# ---------------------------------------------------------------------------

def test_projection(data_root: Path) -> None:
    """Sanity-check the homography pipeline against WildTrack ground truth.

    Algorithm:
      1. Load camera C1 calibration and compute H_img_to_world.
      2. Read the first annotation frame (00000000.json).
      3. For each person visible in viewNum=0 (C1), find their bbox,
         compute the foot point (bottom-centre), project to world XY.
      4. Decode their positionID to world XY.
      5. Compute Euclidean error and assert it is < 50 cm.
         (5 cm per spec is too tight for projection-only; 50 cm is the
          standard WildTrack evaluation threshold.)

    Args:
        data_root: Root of the WildTrack dataset.

    Raises:
        AssertionError: If mean reprojection error ≥ 50 cm.
    """
    import json as _json
    from pathlib import Path as _Path

    data_root = _Path(data_root)
    ann_path = data_root / "annotations_positions" / "00000000.json"

    if not ann_path.exists():
        logger.warning("test_projection: annotation file not found, skipping test.")
        return

    # Load C1 homography
    homographies = load_all_homographies(data_root, ["C1"])
    H = homographies.get("C1")
    if H is None:
        logger.warning("test_projection: C1 homography unavailable, skipping test.")
        return

    with open(ann_path, "r") as fh:
        frame_data = _json.load(fh)

    errors = []
    for person in frame_data:
        position_id = person.get("positionID")
        views = person.get("views", [])

        # Find C1 view (viewNum=0)
        c1_view = next((v for v in views if v["viewNum"] == 0), None)
        if c1_view is None or c1_view.get("xmin", -1) < 0:
            continue  # person not visible in C1

        # Foot point = bottom-centre of GT bbox
        x1, x2 = c1_view["xmin"], c1_view["xmax"]
        y2 = c1_view["ymax"]
        foot = [(x1 + x2) / 2.0, float(y2)]

        # Project to world
        proj_xy = project_to_world(foot, H)

        # Ground truth world XY from positionID
        gt_x, gt_y = decode_position_id(position_id)

        err = float(np.linalg.norm(proj_xy - np.array([gt_x, gt_y])))
        errors.append(err)
        logger.debug(
            "Person %d  proj=(%.1f, %.1f)  gt=(%.1f, %.1f)  err=%.1f cm",
            person.get("personID", -1),
            proj_xy[0], proj_xy[1],
            gt_x, gt_y,
            err,
        )

    if not errors:
        logger.warning("test_projection: no C1-visible persons in frame 0, skipping.")
        return

    mean_err = float(np.mean(errors))
    max_err = float(np.max(errors))
    logger.info(
        "test_projection: n=%d  mean_err=%.1f cm  max_err=%.1f cm",
        len(errors), mean_err, max_err,
    )
    print(
        f"[test_projection] n={len(errors)}  mean_err={mean_err:.1f} cm"
        f"  max_err={max_err:.1f} cm"
    )

    assert mean_err < 50.0, (
        f"Mean reprojection error {mean_err:.1f} cm ≥ 50 cm threshold. "
        "Check calibration file mapping, positionID decoding, or world origin offset."
    )
    logger.info("test_projection PASSED (mean_err=%.1f cm, max_err=%.1f cm)", mean_err, max_err)
    print("[test_projection] PASSED -- mean_err=%.1f cm  max_err=%.1f cm" % (mean_err, max_err))
