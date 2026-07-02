"""
detect_track.py — YOLOv8 person detection + ByteTrack single-camera tracking.
C
Supports two input modes:

1. **Image folder mode** (default):
   Reads pre-extracted PNG frames from ``Image_subsets/C{N}/``.
   Frame IDs are taken directly from the filename (e.g. 00000000.png → 0).

2. **Video mode** (``--video_dir``):
   Reads raw ``cam{N}.mp4`` video files.
   Samples frames at ``video_step``-frame intervals to match the annotation
   cadence.  Frame IDs are mapped to WildTrack annotation IDs (0, 5, 10, …).

Output: ``output/tracklets_C{N}.json`` per camera.
Cameras are processed in parallel using ThreadPoolExecutor.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

# COCO person class index
PERSON_CLASS_ID: int = 0

# Default ByteTrack parameters
DEFAULT_CONF_THRESH: float = 0.4
DEFAULT_TRACK_THRESH: float = 0.5
DEFAULT_MATCH_THRESH: float = 0.8
DEFAULT_TRACK_BUFFER: int = 30

# WildTrack annotation step: frame IDs 0, 5, 10, … 2000  (401 annotations)
WILDTRACK_ANN_STEP: int = 5
WILDTRACK_ANN_COUNT: int = 401
WILDTRACK_ANN_FPS: float = 2.0   # annotations at 2 Hz (every 0.5 s)

# Camera ID → video filename stem mapping
CAMERA_VIDEO_MAP: Dict[str, str] = {
    "C1": "cam1.mp4",
    "C2": "cam2.mp4",
    "C3": "cam3.mp4",
    "C4": "cam4.mp4",
    "C5": "cam5.mp4",
    "C6": "cam6.mp4",
    "C7": "cam7.mp4",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_tracker(track_thresh: float, match_thresh: float, track_buffer: int) -> Any:
    """Instantiate a ByteTrack tracker from the ``supervision`` library.

    Compatible with supervision >= 0.22 which renamed ``ByteTracker`` → ``ByteTrack``
    and changed the constructor signature.

    Args:
        track_thresh: Minimum detection confidence to initialise a track
                      (mapped to ``track_activation_threshold``).
        match_thresh: IoU threshold for box matching
                      (mapped to ``minimum_matching_threshold``).
        track_buffer: Number of frames a track can be lost before deletion
                      (mapped to ``lost_track_buffer``).

    Returns:
        A supervision ``ByteTrack`` instance.
    """
    import warnings
    import supervision as sv  # type: ignore

    # ByteTrack emits a FutureWarning in sv 0.28 (deprecated for v0.30).
    # Suppress it here since it is still the correct API for this version.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        tracker = sv.ByteTrack(
            track_activation_threshold=track_thresh,
            lost_track_buffer=track_buffer,
            minimum_matching_threshold=match_thresh,
            frame_rate=2,          # WildTrack annotation cadence (~2 fps effective)
            minimum_consecutive_frames=1,
        )
    logger.debug("Built sv.ByteTrack v%s (track_thresh=%.2f)", sv.__version__, track_thresh)
    return tracker


def _load_yolo_model(model_name: str):
    """Load a YOLOv8 model via the ultralytics library.

    Args:
        model_name: Model weights filename, e.g. ``"yolov8n.pt"``.

    Returns:
        ultralytics YOLO model instance.
    """
    from ultralytics import YOLO  # type: ignore

    model = YOLO(model_name)
    logger.info("Loaded YOLO model: %s", model_name)
    return model


# ---------------------------------------------------------------------------
# Per-camera processing
# ---------------------------------------------------------------------------

def process_camera(
    cam_id: str,
    cam_dir: Path,
    output_dir: Path,
    model_name: str = "yolo26n.pt",
    conf_thresh: float = DEFAULT_CONF_THRESH,
    track_thresh: float = DEFAULT_TRACK_THRESH,
    match_thresh: float = DEFAULT_MATCH_THRESH,
    track_buffer: int = DEFAULT_TRACK_BUFFER,
    overwrite: bool = False,
) -> List[Dict]:
    """Run YOLOv8 + ByteTrack on all frames of one camera.

    Args:
        cam_id: Camera identifier string, e.g. ``"C1"``.
        cam_dir: Directory containing the camera's PNG frames.
        output_dir: Directory to write ``tracklets_{cam_id}.json``.
        model_name: YOLOv8 weights filename.
        conf_thresh: Minimum detection confidence threshold.
        track_thresh: ByteTrack track activation threshold.
        match_thresh: ByteTrack minimum IoU matching threshold.
        track_buffer: ByteTrack lost track buffer length (frames).
        overwrite: If ``False``, skip processing if output file already exists.

    Returns:
        List of tracklet dicts for all frames of this camera.
    """
    from utils.io_utils import enumerate_frames, save_json  # local import

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"tracklets_{cam_id}.json"

    if out_path.exists() and not overwrite:
        logger.info("Skipping %s — tracklet file already exists: %s", cam_id, out_path)
        from utils.io_utils import load_json
        return load_json(out_path)

    cam_dir = Path(cam_dir)
    if not cam_dir.exists():
        logger.error("Camera directory not found: %s", cam_dir)
        return []

    try:
        frame_pairs = enumerate_frames(cam_dir)
    except FileNotFoundError as exc:
        logger.error("enumerate_frames failed for %s: %s", cam_id, exc)
        return []

    if not frame_pairs:
        logger.warning("No frames found for camera %s in %s", cam_id, cam_dir)
        return []

    logger.info(
        "Processing camera %s — %d frames — model=%s", cam_id, len(frame_pairs), model_name
    )

    model = _load_yolo_model(model_name)
    tracker = _build_tracker(track_thresh, match_thresh, track_buffer)

    all_tracklets: List[Dict] = []
    t0 = time.perf_counter()

    with tqdm(
        frame_pairs,
        desc=f"[{cam_id}] Detect+Track",
        unit="frame",
        leave=False,
    ) as pbar:
        for frame_id, img_path in pbar:
            frame = cv2.imread(str(img_path))
            if frame is None:
                logger.warning("Could not read image: %s", img_path)
                continue

            frame_tracklets = _process_single_frame(
                frame=frame,
                frame_id=frame_id,
                cam_id=cam_id,
                model=model,
                tracker=tracker,
                conf_thresh=conf_thresh,
            )
            all_tracklets.extend(frame_tracklets)

            pbar.set_postfix({"tracks": len(frame_tracklets)})

    elapsed = time.perf_counter() - t0
    logger.info(
        "Camera %s done: %d tracklets across %d frames in %.1fs",
        cam_id, len(all_tracklets), len(frame_pairs), elapsed,
    )

    save_json(all_tracklets, out_path)
    logger.info("Saved tracklets → %s", out_path)
    return all_tracklets


def _process_single_frame(
    frame: np.ndarray,
    frame_id: int,
    cam_id: str,
    model: Any,
    tracker: Any,
    conf_thresh: float,
) -> List[Dict]:
    """Run detection and tracking on one frame.

    Args:
        frame: BGR image array.
        frame_id: Integer frame index.
        cam_id: Camera ID string.
        model: YOLOv8 model instance.
        tracker: supervision ByteTrack instance.
        conf_thresh: Detection confidence threshold.

    Returns:
        List of tracklet dicts for this frame.
    """
    import supervision as sv  # type: ignore

    # Run YOLOv8 inference — filter person class only
    results = model.predict(
        source=frame,
        conf=conf_thresh,
        classes=[PERSON_CLASS_ID],
        verbose=False,
        stream=False,
    )

    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return []

    result = results[0]
    boxes_xyxy = result.boxes.xyxy.cpu().numpy()          # (N, 4)
    confidences = result.boxes.conf.cpu().numpy()          # (N,)
    class_ids = result.boxes.cls.cpu().numpy().astype(int) # (N,)

    # Filter to persons only (should already be filtered by classes=[0])
    person_mask = class_ids == PERSON_CLASS_ID
    boxes_xyxy = boxes_xyxy[person_mask]
    confidences = confidences[person_mask]

    if len(boxes_xyxy) == 0:
        return []

    # Build supervision Detections object
    detections = sv.Detections(
        xyxy=boxes_xyxy,
        confidence=confidences,
        class_id=np.zeros(len(boxes_xyxy), dtype=int),
    )

    # Update ByteTrack — supervision 0.22+ API
    try:
        tracked = tracker.update_with_detections(detections)
    except Exception as exc:
        logger.error("Tracker update_with_detections failed at frame %d cam %s: %s", frame_id, cam_id, exc)
        return []

    if tracked is None or len(tracked) == 0:
        return []

    # tracker_id may be None on the very first frame (no prior state)
    if tracked.tracker_id is None:
        return []

    frame_tracklets: List[Dict] = []
    for i in range(len(tracked)):
        try:
            bbox = tracked.xyxy[i].tolist()
            track_id = int(tracked.tracker_id[i])
        except (IndexError, AttributeError, TypeError) as exc:
            logger.debug("Skipping malformed track at frame %d: %s", frame_id, exc)
            continue

        x1, y1, x2, y2 = bbox
        foot_u = (x1 + x2) / 2.0
        foot_v = float(y2)

        conf_val = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0

        tracklet: Dict = {
            "frame_id": frame_id,
            "cam_id": cam_id,
            "track_id": track_id,
            "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "foot_point": [foot_u, foot_v],
            "confidence": conf_val,
        }
        frame_tracklets.append(tracklet)

    logger.debug("Frame %d cam %s: %d tracks", frame_id, cam_id, len(frame_tracklets))
    return frame_tracklets


# ---------------------------------------------------------------------------
# Video-mode helpers
# ---------------------------------------------------------------------------

def _infer_video_step(video_path: Path, annotation_fps: float = WILDTRACK_ANN_FPS) -> int:
    """Compute the frame sampling interval so that one sample = one annotation.

    The correct step is ``round(video_fps / annotation_fps)``.
    For WildTrack: 60 fps video / 2 fps annotations = **step 30**.
    (Annotations cover frames 0, 30, 60, … 12 000 = first 200 s of the video.)

    Args:
        video_path: Path to the ``.mp4`` file.
        annotation_fps: Annotation cadence in Hz (default 2.0 for WildTrack).

    Returns:
        Integer frame step.
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or total <= 0:
        logger.warning("Could not read metadata from %s; defaulting step=30", video_path)
        return 30

    step = max(1, round(fps / annotation_fps))
    duration_s = total / fps
    n_possible = total // step
    logger.info(
        "Video %s: %d frames @ %.1f fps (%.0fs)  ->  step=%d @ %.1f ann/s  (%d possible samples)",
        video_path.name, total, fps, duration_s, step, annotation_fps, n_possible,
    )
    return step


def process_camera_video(
    cam_id: str,
    video_path: Path,
    output_dir: Path,
    model_name: str = "yolo26n.pt",
    conf_thresh: float = DEFAULT_CONF_THRESH,
    track_thresh: float = DEFAULT_TRACK_THRESH,
    match_thresh: float = DEFAULT_MATCH_THRESH,
    track_buffer: int = 60,
    video_step: Optional[int] = None,
    ann_fps: float = WILDTRACK_ANN_FPS,
    overwrite: bool = False,
    max_frames: Optional[int] = None,
) -> List[Dict]:
    """Run YOLOv8 + ByteTrack on sampled frames from a raw video file.

    Samples every ``video_step`` frames from the video (auto-detected as
    ``round(video_fps / ann_fps)`` if not supplied), assigning annotation-
    compatible frame IDs (``ann_idx * WILDTRACK_ANN_STEP``) so that downstream
    stages and evaluation work identically to image-folder mode.

    Args:
        cam_id: Camera ID string (e.g. ``"C1"``).
        video_path: Path to the ``.mp4`` video file.
        output_dir: Directory to write ``tracklets_{cam_id}.json``.
        model_name: YOLOv8 weights filename.
        conf_thresh: Detection confidence threshold.
        track_thresh: ByteTrack track activation threshold.
        match_thresh: ByteTrack minimum IoU matching threshold.
        track_buffer: ByteTrack lost track buffer.
        video_step: Override frame sampling interval (auto-detected if None).
        ann_fps: Annotation cadence in Hz used for auto-detecting video_step.
        overwrite: Skip if output already exists.

    Returns:
        List of tracklet dicts, frame IDs mapped to annotation-compatible values.
    """
    from utils.io_utils import save_json  # local import

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"tracklets_{cam_id}.json"

    if out_path.exists() and not overwrite:
        logger.info("Skipping %s — tracklet file already exists: %s", cam_id, out_path)
        from utils.io_utils import load_json
        return load_json(out_path)

    video_path = Path(video_path)
    if not video_path.exists():
        logger.error("Video file not found: %s", video_path)
        return []

    # Auto-detect or use supplied step
    step = video_step if video_step else _infer_video_step(video_path, annotation_fps=ann_fps)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error("Could not open video: %s", video_path)
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Cap at max_frames if provided, otherwise process full video
    if max_frames is not None:
        n_samples = min(max_frames, total_frames // step + 1)
    else:
        if video_step is None and ann_fps == 2.0:
            n_samples = min(WILDTRACK_ANN_COUNT, total_frames // step + 1)
        else:
            n_samples = total_frames // step + 1

    logger.info(
        "Processing camera %s from video %s — %d samples (step=%d) — model=%s",
        cam_id, video_path.name, n_samples, step, model_name,
    )

    model = _load_yolo_model(model_name)
    tracker = _build_tracker(track_thresh, match_thresh, track_buffer)

    all_tracklets: List[Dict] = []
    t0 = time.perf_counter()

    # Use direct frame seeking — read only 401 frames instead of 125,874.
    target_video_indices = [
        ann_idx * step
        for ann_idx in range(n_samples)
        if ann_idx * step < total_frames
    ]

    with tqdm(
        total=len(target_video_indices),
        desc=f"[{cam_id}] Video Detect+Track",
        unit="frame",
        leave=False,
    ) as pbar:
        for ann_idx, vid_frame_pos in enumerate(target_video_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(vid_frame_pos))
            ret, frame = cap.read()
            if not ret:
                logger.warning(
                    "Cam %s: seek failed at video frame %d — stopping early",
                    cam_id, vid_frame_pos,
                )
                break

            ann_frame_id = ann_idx * WILDTRACK_ANN_STEP

            frame_tracklets = _process_single_frame(
                frame=frame,
                frame_id=ann_frame_id,
                cam_id=cam_id,
                model=model,
                tracker=tracker,
                conf_thresh=conf_thresh,
            )
            all_tracklets.extend(frame_tracklets)
            pbar.update(1)
            pbar.set_postfix({"ann_frame": ann_frame_id, "tracks": len(frame_tracklets)})

    cap.release()

    elapsed = time.perf_counter() - t0
    logger.info(
        "Camera %s video done: %d tracklets across %d samples in %.1fs",
        cam_id, len(all_tracklets), len(target_video_indices), elapsed,
    )


    save_json(all_tracklets, out_path)
    logger.info("Saved tracklets -> %s", out_path)
    return all_tracklets


def run_detection_parallel(
    data_root: Path,
    cameras: List[str],
    output_dir: Path,
    model_name: str = "yolov8n.pt",
    conf_thresh: float = DEFAULT_CONF_THRESH,
    max_workers: Optional[int] = None,
    overwrite: bool = False,
    video_dir: Optional[Path] = None,
    video_step: Optional[int] = None,
    ann_fps: float = WILDTRACK_ANN_FPS,
    max_frames: Optional[int] = None,
) -> Dict[str, List[Dict]]:
    """Run per-camera detection+tracking in parallel using a thread pool.

    Supports two input modes:
    - **Image folder** (default): reads ``Image_subsets/C{N}/`` PNG frames.
    - **Video mode**: set ``video_dir`` to the directory containing
      ``cam1.mp4``–``cam7.mp4`` files.

    Args:
        data_root: Root of WildTrack dataset (used for image-folder mode).
        cameras: List of camera IDs to process.
        output_dir: Directory to write output JSON files.
        model_name: YOLOv8 weights filename.
        conf_thresh: Detection confidence threshold.
        max_workers: Thread pool size. Defaults to ``min(len(cameras), 4)``.
        overwrite: Re-run even if output files already exist.
        video_dir: If set, use video files from this directory instead of
                   image folders. Expects files named ``cam1.mp4``–``cam7.mp4``.
        video_step: Frame sampling interval for video mode (auto-detected
                    if not provided).

    Returns:
        ``{cam_id: tracklets_list}`` for all cameras.
    """
    data_root = Path(data_root)
    n_workers = max_workers or min(len(cameras), 4)
    results: Dict[str, List[Dict]] = {}
    use_video = video_dir is not None

    if use_video:
        video_dir = Path(video_dir)
        logger.info(
            "Starting parallel VIDEO detection for %d cameras with %d workers (dir=%s)",
            len(cameras), n_workers, video_dir,
        )
    else:
        logger.info(
            "Starting parallel detection for %d cameras with %d workers",
            len(cameras), n_workers,
        )

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        if use_video:
            future_to_cam = {
                executor.submit(
                    process_camera_video,
                    cam_id=cam_id,
                    video_path=video_dir / CAMERA_VIDEO_MAP[cam_id],
                    output_dir=output_dir,
                    model_name=model_name,
                    conf_thresh=conf_thresh,
                    video_step=video_step,
                    ann_fps=ann_fps,
                    overwrite=overwrite,
                    max_frames=max_frames,
                ): cam_id
                for cam_id in cameras
                if cam_id in CAMERA_VIDEO_MAP
            }
        else:
            image_root = data_root / "Image_subsets"
            future_to_cam = {
                executor.submit(
                    process_camera,
                    cam_id=cam_id,
                    cam_dir=image_root / cam_id,
                    output_dir=output_dir,
                    model_name=model_name,
                    conf_thresh=conf_thresh,
                    overwrite=overwrite,
                ): cam_id
                for cam_id in cameras
            }

        overall_pbar = tqdm(
            as_completed(future_to_cam),
            total=len(future_to_cam),
            desc="Cameras processed",
            unit="cam",
        )
        for future in overall_pbar:
            cam_id = future_to_cam[future]
            try:
                cam_tracklets = future.result()
                results[cam_id] = cam_tracklets
                overall_pbar.set_postfix({"last": cam_id, "n": len(cam_tracklets)})
                logger.info("Camera %s complete: %d tracklets", cam_id, len(cam_tracklets))
            except Exception as exc:
                logger.error("Camera %s failed: %s", cam_id, exc, exc_info=True)
                results[cam_id] = []

    return results
