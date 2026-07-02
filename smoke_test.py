"""Quick smoke test: video seeking mode on first 5 frames of cam1."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from detect_track import (
    _infer_video_step, _build_tracker, _load_yolo_model,
    _process_single_frame, WILDTRACK_ANN_STEP
)
import cv2
from pathlib import Path

video_path = Path("../Wildtrack/cam1.mp4")
step = _infer_video_step(video_path)
print(f"step={step}")

cap = cv2.VideoCapture(str(video_path))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"total_frames={total}")

model = _load_yolo_model("yolov8n.pt")
tracker = _build_tracker(0.5, 0.8, 60)

results = []
for ann_idx in range(5):
    vid_pos = ann_idx * step
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(vid_pos))
    ret, frame = cap.read()
    assert ret, f"Seek failed at {vid_pos}"
    ann_frame_id = ann_idx * WILDTRACK_ANN_STEP
    tkls = _process_single_frame(frame, ann_frame_id, "C1", model, tracker, 0.4)
    print(f"  ann_frame={ann_frame_id:05d} (vid_pos={vid_pos:6d}): {len(tkls)} tracklets")
    results.append(len(tkls))

cap.release()
total_tkls = sum(results)
print(f"\nTotal tracklets across 5 sampled frames: {total_tkls}")
if total_tkls > 0:
    print("VIDEO SEEK MODE: PASS")
else:
    print("WARNING: zero tracklets (check conf_thresh or video content)")
