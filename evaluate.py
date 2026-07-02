"""
evaluate.py — Compare global trajectories against WildTrack ground truth.

Computes standard multi-object tracking metrics using the ``motmetrics`` library:
  - MOTA  (Multi-Object Tracking Accuracy)
  - IDF1  (ID F1 Score)
  - MOTP  (Multi-Object Tracking Precision)
  - FP, FN, ID Switches

Ground truth is decoded from annotation JSON files in ``annotations_positions/``.
The ``positionID`` field encodes each person's world (X, Y) position.

Evaluation protocol follows the standard WildTrack benchmark:
  - Distance metric: Euclidean in world XY (cm)
  - Match threshold: 50 cm (corresponds to max_d2 = 2500 cm²)
  - Only annotated frames (every 5th frame) are evaluated
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from utils.calibration import decode_position_id
from utils.io_utils import load_annotations, load_json, save_json

logger = logging.getLogger(__name__)

# Standard WildTrack evaluation threshold
MATCH_THRESHOLD_CM: float = 50.0      # cm
MATCH_THRESHOLD_CM2: float = MATCH_THRESHOLD_CM ** 2   # cm² (for motmetrics)


# ---------------------------------------------------------------------------
# Ground truth helpers
# ---------------------------------------------------------------------------

def load_gt_frame(
    frame_data: List[Dict],
) -> Tuple[List[int], List[List[float]]]:
    """Extract ground-truth IDs and world positions from one annotation frame.

    Args:
        frame_data: List of person dicts from one ``annotations_positions/*.json``
                    file.  Each dict must have ``personID`` and ``positionID``.

    Returns:
        Tuple of:
          - ``gt_ids``: list of integer person IDs.
          - ``gt_positions``: list of ``[X, Y]`` world positions in cm.
    """
    gt_ids: List[int] = []
    gt_positions: List[List[float]] = []

    for person in frame_data:
        pid = person.get("personID")
        position_id = person.get("positionID")

        if pid is None or position_id is None:
            logger.debug("Skipping person with missing personID or positionID")
            continue

        world_x, world_y = decode_position_id(int(position_id))
        gt_ids.append(int(pid))
        gt_positions.append([world_x, world_y])

    return gt_ids, gt_positions


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def build_pred_index(
    global_trajectories: List[Dict],
) -> Dict[int, List[Tuple[int, List[float]]]]:
    """Build a frame-indexed lookup of predicted positions from trajectories.

    Args:
        global_trajectories: List of global trajectory dicts, each with
                             ``global_id`` and ``observations`` list.

    Returns:
        ``{frame_id: [(global_id, [X, Y]), ...]}``
    """
    index: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)

    for traj in global_trajectories:
        gid = traj["global_id"]
        for obs in traj.get("observations", []):
            fid = obs.get("frame_id")
            xy = obs.get("world_xy")
            if fid is not None and xy is not None:
                index[fid].append((gid, xy))

    # Deduplicate: one entry per global_id per frame (take first occurrence)
    deduped: Dict[int, List[Tuple[int, List[float]]]] = {}
    for fid, entries in index.items():
        seen_gids: set = set()
        unique_entries = []
        for gid, xy in entries:
            if gid not in seen_gids:
                unique_entries.append((gid, xy))
                seen_gids.add(gid)
        deduped[fid] = unique_entries

    return deduped


def load_pred_frame(
    pred_index: Dict[int, List[Tuple[int, List[float]]]],
    frame_id: int,
) -> Tuple[List[int], List[List[float]]]:
    """Extract predicted IDs and positions for one frame.

    Args:
        pred_index: Frame-indexed prediction lookup built by
                    :func:`build_pred_index`.
        frame_id: Frame index to query.

    Returns:
        Tuple of:
          - ``pred_ids``: list of global track IDs.
          - ``pred_positions``: list of ``[X, Y]`` world positions in cm.
    """
    entries = pred_index.get(frame_id, [])
    pred_ids = [e[0] for e in entries]
    pred_positions = [e[1] for e in entries]
    return pred_ids, pred_positions


# ---------------------------------------------------------------------------
# Main evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(
    ann_dir: Path,
    trajectories_path: Path,
    output_dir: Path,
    match_threshold_cm: float = MATCH_THRESHOLD_CM,
) -> Optional[object]:
    """Evaluate global trajectories against WildTrack ground truth.

    Uses ``motmetrics`` to compute MOTA, IDF1, MOTP, FP, FN, ID switches.

    Args:
        ann_dir: Path to ``annotations_positions/`` directory.
        trajectories_path: Path to ``global_trajectories.json``.
        output_dir: Directory to write ``evaluation_results.txt``.
        match_threshold_cm: Euclidean distance threshold in cm for GT/pred matching.

    Returns:
        The ``pandas.DataFrame`` summary from motmetrics, or ``None`` if
        evaluation could not be completed.
    """
    try:
        import motmetrics as mm  # type: ignore
    except ImportError:
        logger.error(
            "motmetrics not installed. Run: pip install motmetrics"
        )
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_txt = output_dir / "evaluation_results.txt"

    # Load ground truth
    logger.info("Loading ground truth annotations from %s", ann_dir)
    annotations = load_annotations(Path(ann_dir))
    if not annotations:
        logger.error("No annotations found — cannot evaluate")
        return None

    # Load predictions
    trajectories_path = Path(trajectories_path)
    if not trajectories_path.exists():
        logger.error("Global trajectories file not found: %s", trajectories_path)
        return None

    logger.info("Loading global trajectories from %s", trajectories_path)
    global_trajectories = load_json(trajectories_path)

    if not global_trajectories:
        logger.warning("Empty global trajectories — metrics will be zero")

    pred_index = build_pred_index(global_trajectories)

    # Build motmetrics accumulator
    acc = mm.MOTAccumulator(auto_id=True)
    max_d2 = match_threshold_cm ** 2  # squared for norm2squared_matrix

    sorted_frame_ids = sorted(annotations.keys())
    logger.info("Evaluating %d annotated frames", len(sorted_frame_ids))

    n_gt_total = 0
    n_pred_total = 0

    for frame_id in tqdm(sorted_frame_ids, desc="Evaluating frames", unit="frame"):
        frame_data = annotations[frame_id]

        gt_ids, gt_positions = load_gt_frame(frame_data)
        pred_ids, pred_positions = load_pred_frame(pred_index, frame_id)

        n_gt_total += len(gt_ids)
        n_pred_total += len(pred_ids)

        # Build distance matrix (squared Euclidean, capped at max_d2)
        if gt_positions and pred_positions:
            distances = mm.distances.norm2squared_matrix(
                gt_positions,
                pred_positions,
                max_d2=max_d2,
            )
        elif gt_positions:
            distances = np.full((len(gt_ids), 0), np.nan)
        elif pred_positions:
            distances = np.full((0, len(pred_ids)), np.nan)
        else:
            distances = np.empty((0, 0))

        acc.update(gt_ids, pred_ids, distances)

        logger.debug(
            "Frame %d: %d GT, %d pred",
            frame_id, len(gt_ids), len(pred_ids),
        )

    # Compute metrics
    mh = mm.metrics.create()
    metrics_to_compute = [
        "mota", "idf1", "motp",
        "num_switches", "num_false_positives", "num_misses",
        "num_detections", "num_objects", "mostly_tracked",
        "mostly_lost", "partially_tracked",
    ]

    logger.info("Computing MOT metrics...")
    try:
        summary = mh.compute(
            acc,
            metrics=metrics_to_compute,
            name="WildTrack",
        )
    except Exception as exc:
        logger.error("motmetrics.compute failed: %s", exc, exc_info=True)
        return None

    # Render and print
    rendered = mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap=mm.io.motchallenge_metric_names,
    )

    print("\n" + "=" * 70)
    print("WILDTRACK EVALUATION RESULTS")
    print("=" * 70)
    print(rendered)

    # Extract key values for quick reference
    try:
        mota = float(summary["mota"].iloc[0]) * 100
        idf1 = float(summary["idf1"].iloc[0]) * 100
        motp = float(summary["motp"].iloc[0])
        id_sw = int(summary["num_switches"].iloc[0])
        fp = int(summary["num_false_positives"].iloc[0])
        fn = int(summary["num_misses"].iloc[0])
    except (KeyError, IndexError, ValueError):
        mota = idf1 = motp = float("nan")
        id_sw = fp = fn = -1

    target_status = {
        "MOTA": ("✓ PASS" if mota > 60 else "✗ BELOW TARGET", f"{mota:.1f}% (target >60%)"),
        "IDF1": ("✓ PASS" if idf1 > 65 else "✗ BELOW TARGET", f"{idf1:.1f}% (target >65%)"),
        "ID Sw": ("✓ PASS" if id_sw < 200 else "✗ ABOVE TARGET", f"{id_sw} (target <200)"),
    }

    print("\nPERFORMANCE vs TARGETS:")
    for metric, (status, value) in target_status.items():
        print(f"  {metric:8s}: {status:20s}  {value}")

    print(f"\nTotal GT detections : {n_gt_total}")
    print(f"Total predictions   : {n_pred_total}")
    print(f"False positives     : {fp}")
    print(f"False negatives     : {fn}")
    print("=" * 70 + "\n")

    # Save to file
    lines = [
        "WILDTRACK MULTI-CAMERA TRACKING EVALUATION",
        "=" * 70,
        rendered,
        "",
        "PERFORMANCE vs TARGETS:",
    ]
    for metric, (status, value) in target_status.items():
        lines.append(f"  {metric}: {status}  {value}")
    lines += [
        f"\nTotal GT detections: {n_gt_total}",
        f"Total predictions  : {n_pred_total}",
        f"False positives    : {fp}",
        f"False negatives    : {fn}",
    ]

    out_txt.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Evaluation results saved → %s", out_txt)

    return summary
