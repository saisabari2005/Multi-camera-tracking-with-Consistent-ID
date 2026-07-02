"""
main.py — End-to-end orchestrator for WildTrack multi-camera tracking.

Usage
-----
Full pipeline:
    python main.py --data_root ./Wildtrack --visualize

Skip detection (load existing tracklets):
    python main.py --data_root ./Wildtrack --skip_detection --visualize

Specific cameras only:
    python main.py --data_root ./Wildtrack --cameras C1,C2 --visualize

Pipeline stages:
  1. detect_track  — YOLOv8 + ByteTrack per camera  → tracklets_C*.json
  2. project       — Homography projection            → world_tracklets_C*.json
  3. associate     — Cross-camera global IDs          → global_trajectories.json
  4. evaluate      — MOTA / IDF1 vs ground truth      → evaluation_results.txt
  5. visualize     — Bird's-eye view video + PNGs     → output_birdseye.mp4
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
random.seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_level: str = "INFO") -> None:
    """Configure root logger with a clean format.

    Args:
        log_level: Logging level string (``"DEBUG"``, ``"INFO"``, etc.).
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """
    parser = argparse.ArgumentParser(
        description="WildTrack Multi-Camera People Tracking",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Path to Wildtrack/ root folder (must contain Image_subsets/, "
             "calibrations/, annotations_positions/).",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="C1,C2,C3,C4,C5,C6,C7",
        help="Comma-separated list of camera IDs to process.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Directory for all output files (created if needed).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 model weights file (e.g. yolov8n.pt, yolov8m.pt).",
    )
    parser.add_argument(
        "--conf_thresh",
        type=float,
        default=0.4,
        help="YOLO detection confidence threshold.",
    )
    parser.add_argument(
        "--d_thresh",
        type=float,
        default=100.0,
        help="Spatial gate (cm) for cross-camera association.",
    )
    parser.add_argument(
        "--t_thresh",
        type=int,
        default=30,
        help="Temporal gap (frames) before killing a global track.",
    )
    parser.add_argument(
        "--skip_detection",
        action="store_true",
        help="Load existing tracklets_C*.json instead of re-running YOLO.",
    )
    parser.add_argument(
        "--skip_projection",
        action="store_true",
        help="Load existing world_tracklets_C*.json instead of re-projecting.",
    )
    parser.add_argument(
        "--skip_association",
        action="store_true",
        help="Load existing global_trajectories.json instead of re-associating.",
    )
    parser.add_argument(
        "--skip_evaluation",
        action="store_true",
        help="Skip MOTA/IDF1 evaluation.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Render bird's-eye view video and PNG snapshots.",
    )
    parser.add_argument(
        "--floor_plan",
        type=str,
        default=None,
        help="Optional floor plan image path to use as background in visualization.",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=4,
        help="Maximum parallel workers for detection (ThreadPoolExecutor).",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Maximum number of frames to process (null/None for entire video).",
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        default=None,
        help="Use raw video files (cam1.mp4–cam7.mp4) from this directory instead "
             "of Image_subsets/ PNG frames.  Useful for testing on new footage.",
    )
    parser.add_argument(
        "--video_step",
        type=int,
        default=None,
        help="Frame sampling interval for video mode. Auto-detected as "
             "round(video_fps / ann_fps) if not set (e.g. 30 for WildTrack 60fps / 2fps).",
    )
    parser.add_argument(
        "--ann_fps",
        type=float,
        default=2.0,
        help="Annotation cadence in Hz used to auto-compute video_step. "
             "Default 2.0 matches WildTrack (one annotation every 0.5 s).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force re-run all stages even if outputs already exist.",
    )
    parser.add_argument(
        "--test_calibration",
        action="store_true",
        help="Run the homography reprojection unit test and exit.",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )

    return parser


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def stage_detect(
    data_root: Path,
    cameras: List[str],
    output_dir: Path,
    model_name: str,
    conf_thresh: float,
    max_workers: int,
    overwrite: bool,
    video_dir: Optional[Path] = None,
    video_step: Optional[int] = None,
    ann_fps: float = 2.0,
    max_frames: Optional[int] = None,
) -> None:
    """Stage 1: Person detection + single-camera tracking."""
    from detect_track import run_detection_parallel

    logger.info("=" * 60)
    logger.info("STAGE 1 — Detection + Tracking")
    logger.info("=" * 60)
    t0 = time.perf_counter()

    run_detection_parallel(
        data_root=data_root,
        cameras=cameras,
        output_dir=output_dir,
        model_name=model_name,
        conf_thresh=conf_thresh,
        max_workers=max_workers,
        overwrite=overwrite,
        video_dir=video_dir,
        video_step=video_step,
        ann_fps=ann_fps,
        max_frames=max_frames,
    )

    logger.info("Stage 1 complete in %.1fs", time.perf_counter() - t0)


def stage_project(
    data_root: Path,
    cameras: List[str],
    output_dir: Path,
    overwrite: bool,
) -> None:
    """Stage 2: Homography projection to world coordinates."""
    from project import run_projection

    logger.info("=" * 60)
    logger.info("STAGE 2 — Projection to World Coordinates")
    logger.info("=" * 60)
    t0 = time.perf_counter()

    run_projection(
        data_root=data_root,
        cameras=cameras,
        input_dir=output_dir,
        output_dir=output_dir,
        overwrite=overwrite,
    )

    logger.info("Stage 2 complete in %.1fs", time.perf_counter() - t0)


def stage_associate(
    cameras: List[str],
    output_dir: Path,
    d_thresh: float,
    t_thresh: int,
    overwrite: bool,
) -> None:
    """Stage 3: Cross-camera global ID assignment."""
    from associate import run_association

    logger.info("=" * 60)
    logger.info("STAGE 3 — Cross-Camera Association")
    logger.info("=" * 60)
    t0 = time.perf_counter()

    run_association(
        cameras=cameras,
        input_dir=output_dir,
        output_dir=output_dir,
        d_thresh=d_thresh,
        t_thresh=t_thresh,
        overwrite=overwrite,
    )

    logger.info("Stage 3 complete in %.1fs", time.perf_counter() - t0)


def stage_evaluate(
    data_root: Path,
    output_dir: Path,
) -> None:
    """Stage 4: MOTA + IDF1 evaluation."""
    from evaluate import run_evaluation

    logger.info("=" * 60)
    logger.info("STAGE 4 — Evaluation (MOTA / IDF1)")
    logger.info("=" * 60)
    t0 = time.perf_counter()

    run_evaluation(
        ann_dir=data_root / "annotations_positions",
        trajectories_path=output_dir / "global_trajectories.json",
        output_dir=output_dir,
    )

    logger.info("Stage 4 complete in %.1fs", time.perf_counter() - t0)


def stage_visualize(
    output_dir: Path,
    floor_plan: Optional[str],
) -> None:
    """Stage 5: Bird's-eye view rendering."""
    from visualize import run_visualization

    logger.info("=" * 60)
    logger.info("STAGE 5 — Visualization")
    logger.info("=" * 60)
    t0 = time.perf_counter()

    run_visualization(
        trajectories_path=output_dir / "global_trajectories.json",
        output_dir=output_dir,
        floor_plan_path=floor_plan,
    )

    logger.info("Stage 5 complete in %.1fs", time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def normalize_camera_names(cam_input: Any) -> List[str]:
    from typing import Any
    if not cam_input:
        return []
    if isinstance(cam_input, str):
        parts = [c.strip() for c in cam_input.split(",") if c.strip()]
    elif isinstance(cam_input, list):
        parts = [str(c).strip() for c in cam_input if str(c).strip()]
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


def main() -> int:
    """Parse arguments and execute the tracking pipeline.

    Returns:
        Exit code (0 = success, 1 = error).
    """
    # 1. Pre-parse configuration file
    from typing import Any
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default="default.yaml",
                            help="Path to a YAML configuration file.")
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

    # 2. Main parser
    parser = build_parser()
    parser.add_argument("--config", type=str, default="default.yaml",
                        help="Path to a YAML configuration file.")

    if config_dict:
        parser.set_defaults(**config_dict)

    args = parser.parse_args()

    setup_logging(args.log_level)

    data_root = Path(args.data_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    cameras = normalize_camera_names(args.cameras)

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("WildTrack Multi-Camera Tracking Pipeline")
    logger.info("  data_root  : %s", data_root)
    logger.info("  output_dir : %s", output_dir)
    logger.info("  cameras    : %s", cameras)
    logger.info("  model      : %s", args.model)

    # Validate data root
    if not data_root.exists():
        logger.error("data_root does not exist: %s", data_root)
        return 1

    for required in ["Image_subsets", "calibrations", "annotations_positions"]:
        p = data_root / required
        if not p.exists():
            logger.error("Required directory missing: %s", p)
            return 1

    # Optional calibration test
    if args.test_calibration:
        from utils.calibration import test_projection
        try:
            test_projection(data_root)
        except AssertionError as exc:
            logger.error("Calibration test FAILED: %s", exc)
            return 1
        return 0

    # -----------------------------------------------------------------------
    # Pipeline execution
    # -----------------------------------------------------------------------
    t_total = time.perf_counter()

    try:
        # Stage 1
        if not args.skip_detection:
            stage_detect(
                data_root=data_root,
                cameras=cameras,
                output_dir=output_dir,
                model_name=args.model,
                conf_thresh=args.conf_thresh,
                max_workers=args.max_workers,
                overwrite=args.overwrite,
                video_dir=Path(args.video_dir) if args.video_dir else None,
                video_step=args.video_step,
                ann_fps=args.ann_fps,
                max_frames=args.max_frames,
            )
        else:
            logger.info("Stage 1 SKIPPED (--skip_detection)")

        # Stage 2
        if not args.skip_projection:
            stage_project(
                data_root=data_root,
                cameras=cameras,
                output_dir=output_dir,
                overwrite=args.overwrite,
            )
        else:
            logger.info("Stage 2 SKIPPED (--skip_projection)")

        # Stage 3
        if not args.skip_association:
            stage_associate(
                cameras=cameras,
                output_dir=output_dir,
                d_thresh=args.d_thresh,
                t_thresh=args.t_thresh,
                overwrite=args.overwrite,
            )
        else:
            logger.info("Stage 3 SKIPPED (--skip_association)")

        # Stage 4
        if not args.skip_evaluation:
            stage_evaluate(
                data_root=data_root,
                output_dir=output_dir,
            )
        else:
            logger.info("Stage 4 SKIPPED (--skip_evaluation)")

        # Stage 5
        if args.visualize:
            stage_visualize(
                output_dir=output_dir,
                floor_plan=args.floor_plan,
            )
        else:
            logger.info("Stage 5 SKIPPED (use --visualize to enable)")

    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        return 1
    except Exception as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        return 1

    total_elapsed = time.perf_counter() - t_total
    logger.info("=" * 60)
    logger.info("Pipeline complete in %.1fs", total_elapsed)
    logger.info("Output directory: %s", output_dir)
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
