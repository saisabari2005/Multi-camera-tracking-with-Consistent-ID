# WildTrack Multi-Camera Tracking System

A complete, end-to-end pipeline for multi-camera people tracking using the **WildTrack** dataset. The system detects and tracks people in each camera independently, projects tracked foot-points onto a shared world coordinate system via homography, associates tracks across all 7 cameras into globally consistent IDs, and evaluates against ground truth using MOTA and IDF1.

---

## Live Demo

![Live Demo](demo/live_demo.gif)

*Note: For the full 21-minute video demo, view [demo/live_demo.mp4](demo/live_demo.mp4).*

---

## Architecture Overview

```
Camera Frames (Image_subsets/)
        ↓
[Module 1] detect_track.py     — YOLOv8 detection + ByteTrack single-camera tracking
        ↓ tracklets_C*.json
[Module 2] project.py          — Compute homography from K + rvec + tvec, project foot-points
        ↓ world_tracklets_C*.json
[Module 3] associate.py        — Spatial clustering + Hungarian assignment → global IDs
        ↓ global_trajectories.json
[Module 4] evaluate.py         — MOTA + IDF1 vs annotations_positions/
[Module 5] visualize.py        — Bird's-eye view on floor plan → output_birdseye.mp4
[Module 6] main.py             — End-to-end orchestration
```

---

## Dataset Layout Expected

```
Wildtrack/
├── Image_subsets/
│   ├── C1/  00000000.png  00000005.png  ...  00002000.png
│   ├── C2/ … C7/
├── annotations_positions/
│   ├── 00000000.json  00000005.json  ...  00001995.json
├── calibrations/
│   ├── extrinsic/
│   │   ├── extr_CVLab1.xml  (C1) … extr_IDIAP3.xml  (C7)
│   └── intrinsic_zero/
│       ├── intr_CVLab1.xml  (C1) … intr_IDIAP3.xml  (C7)
```


---

## Git Repository & Ignored Files

To keep the repository clean and lightweight, the following files are excluded from Git via `.gitignore`:
- **YOLO/Ultralytics weights (`*.pt`)**: These are large binary files. Ultralytics automatically downloads the required models (e.g., `yolov8n.pt`) on the first run, or you can place them manually in the repository.
- **`Wildtrack/` dataset folder**: Keep this folder outside the repository directory or locally on your system.
- **Output directories (`output/`, `viz_frames/`, `*.mp4`)**: Generated tracking outputs and videos.
- **Python cache (`__pycache__/`)** and **Virtual environments (`venv/`, `.venv/`)**.

---

## Installation

### 1. Clone the repository and navigate into it
```bash
git clone <your-repository-url>
cd multicam_tracking
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/macOS
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** If you have a CUDA-capable GPU, install PyTorch with CUDA support first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 4. Verify calibration (optional but recommended)
Place the `Wildtrack/` dataset outside of the repository directory (e.g., at the same level as the repository folder) and run:
```bash
python main.py --data_root ../Wildtrack --test_calibration
```

Expected output: `[test_projection] PASSED ✓` with mean error < 50 cm.

---

## Running the Full Pipeline

Specify the path to the `Wildtrack/` dataset using the `--data_root` flag (e.g., `../Wildtrack` if it is in the parent directory).

### Basic run (all 7 cameras, all stages)
```bash
python main.py --data_root ../Wildtrack --visualize
```

### With a custom output directory
```bash
python main.py --data_root ../Wildtrack --output_dir ./results --visualize
```

### Use a more accurate YOLO model
```bash
python main.py --data_root ../Wildtrack --model yolov8m.pt --visualize
```

### Skip detection stage (re-use existing tracklets)
```bash
python main.py --data_root ../Wildtrack --skip_detection --visualize
```

### Process only specific cameras
```bash
python main.py --data_root ../Wildtrack --cameras C1,C2,C3
```

### Tune association thresholds
```bash
python main.py --data_root ../Wildtrack \
               --d_thresh 80 \
               --t_thresh 20 \
               --visualize
```

### All CLI options

```
python main.py --help

  --data_root PATH       Path to Wildtrack/ root folder  [required]
  --cameras              Comma-separated camera IDs (default: C1,...,C7)
  --output_dir PATH      Output directory (default: ./output)
  --model NAME           YOLOv8 weights (default: yolov8n.pt)
  --conf_thresh FLOAT    Detection confidence threshold (default: 0.4)
  --d_thresh FLOAT       Spatial gate in cm for association (default: 100.0)
  --t_thresh INT         Frame gap before track killed (default: 30)
  --skip_detection       Load existing tracklets instead of re-running YOLO
  --skip_projection      Load existing world tracklets
  --skip_association     Load existing global_trajectories.json
  --skip_evaluation      Skip MOTA/IDF1 evaluation
  --visualize            Render bird's-eye view video and snapshots
  --floor_plan PATH      Optional floor plan image for visualization background
  --max_workers INT      Parallel threads for detection (default: 4)
  --overwrite            Force re-run all stages
  --test_calibration     Run homography reprojection unit test and exit
  --log_level            DEBUG / INFO / WARNING / ERROR (default: INFO)
```

---

## Expected Outputs

After a complete run, `output/` contains:

| File | Description |
|------|-------------|
| `tracklets_C1.json` … `tracklets_C7.json` | Per-camera tracklets with pixel bbox and foot-point |
| `world_tracklets_C1.json` … `world_tracklets_C7.json` | Tracklets with `world_xy` in cm |
| `global_trajectories.json` | Globally associated tracks with `global_id` |
| `evaluation_results.txt` | MOTA, IDF1, MOTP, FP, FN, ID switches |
| `output_birdseye.mp4` | Bird's-eye video of all tracks (if `--visualize`) |
| `viz_frames/frame_*.png` | PNG snapshots every 10 frames (if `--visualize`) |

### Tracklet format (`tracklets_C1.json`)

```json
[
  {
    "frame_id": 0,
    "cam_id": "C1",
    "track_id": 3,
    "bbox_xyxy": [1274.5, 128.2, 1319.8, 281.6],
    "foot_point": [1297.15, 281.6],
    "confidence": 0.87
  }
]
```

### World tracklet format (`world_tracklets_C1.json`)

```json
[
  {
    "frame_id": 0,
    "cam_id": "C1",
    "track_id": 3,
    "bbox_xyxy": [...],
    "foot_point": [...],
    "confidence": 0.87,
    "world_xy": [847.3, 1125.6]
  }
]
```

### Global trajectory format (`global_trajectories.json`)

```json
[
  {
    "global_id": 0,
    "observations": [
      {
        "frame_id": 0,
        "cam_id": "C1",
        "world_xy": [847.3, 1125.6],
        "local_track_id": 3
      }
    ]
  }
]
```

---

## Module Descriptions

### `detect_track.py`
Runs YOLOv8 (COCO-pretrained) on each camera's frames filtered to `class=0` (person). ByteTrack from the `supervision` library provides frame-to-frame track ID consistency. Cameras are processed in parallel via `ThreadPoolExecutor`. The foot-point is the bottom-centre of each bounding box.

### `project.py`
WildTrack calibration uses `rvec` (Rodrigues) + `tvec` + camera matrix `K`. The ground-plane homography is computed as:
```
H_img→world = inv(K @ [r1 | r2 | t])
```
where `r1, r2` are the first two columns of `R = Rodrigues(rvec)`. The `intrinsic_zero` variant (zero distortion) is used because `Image_subsets/` frames are already undistorted.

### `associate.py`
For each annotated frame: (1) collects detections from all cameras in world space, (2) clusters detections within 100 cm using single-linkage merging to handle the same person seen by multiple cameras, (3) runs the Hungarian algorithm to match cluster centroids to active global tracks, and (4) ages out tracks absent for > 30 frames.

### `evaluate.py`
Uses `motmetrics` to compute MOTA, IDF1, MOTP, FP, FN, and ID switches. Ground truth `positionID` is decoded as: `X = (positionID % 480) * 2.5 cm`, `Y = (positionID // 480) * 2.5 cm`, clamped to `[0, 1200] × [0, 3600]` cm. The match threshold is 50 cm (Euclidean distance), matching the standard WildTrack evaluation protocol.

### `visualize.py`
Renders a top-down canvas (400×720 px, mapping the 1200×3600 cm world grid) for each annotated frame. Each global track gets a unique colour (golden-ratio hue spacing), a filled circle, and a fading 30-frame trail. Saves a video and PNG snapshots.

### `utils/calibration.py`
Contains: `load_intrinsic`, `load_extrinsic`, `compute_homography_ground_plane`, `project_to_world`, `decode_position_id`, `load_all_homographies`, and the `test_projection()` unit test.

---

## Expected Performance Targets (WildTrack)

| Metric | Target | Notes |
|--------|--------|-------|
| MOTA | > 60% | Multi-Object Tracking Accuracy |
| IDF1 | > 65% | ID F1-Score |
| MOTP | < 50 cm | Mean position error on matched pairs |
| ID Switches | < 200 | Per full sequence |

> These are baseline targets using spatial-only association. Published state-of-the-art (ModTrack) achieves 95.5% IDF1 using deep appearance features.

---

## Known Limitations

1. **No appearance re-ID** — Association is purely spatial. The same person re-entering after occlusion may get a new global ID if their world position jumps > 100 cm.

2. **ByteTrack gap fragmentation** — WildTrack frames are annotated every 5 time steps. Within those gaps, ByteTrack may fragment tracks, producing spurious ID switches.

3. **No velocity prediction** — The tracker uses only the last known position (no Kalman filter). Fast-moving pedestrians near the association threshold may be missed.

4. **Single-linkage clustering sensitivity** — The 100 cm D_THRESH was chosen conservatively. Dense crowds can merge separate individuals into one cluster.

---

## Next Steps for Improved Accuracy

1. **Add appearance embeddings (OSNet / FastReID)**  
   Extract a 512-dim re-ID feature vector per detected person. Replace pure spatial cost with `α × spatial_distance + (1-α) × cosine_distance`. Expected IDF1 improvement: +10–15%.

2. **Add a Kalman filter for motion prediction**  
   Replace the last-known-position with a constant-velocity Kalman state. This enables matching across the 5-frame annotation gaps and significantly reduces ID switches.

3. **Per-camera ByteTrack parameter tuning**  
   Cameras at different heights and angles have different occlusion patterns. Tune `track_thresh`, `match_thresh`, and `track_buffer` independently per camera using the per-camera GT visibility data from the annotation `views` array.

---

## Citation

Dataset: **WildTrack** — Chavdarova et al., *WildTrack: A Benchmark for Dense Unscripted Pedestrian Detection*, ECCV 2018.

```bibtex
@inproceedings{wildtrack2018,
  title={WildTrack: A Benchmark for Dense Unscripted Pedestrian Detection},
  author={Chavdarova, Tatjana and Baqué, Pierre and Bouquet, Stéphane and 
          Maksai, Andrii and Jose, Cijo and Bagautdinov, Timur and 
          Lettry, Louis and Fua, Pascal and Van Gool, Luc and Fleuret, François},
  booktitle={ECCV},
  year={2018}
}
```
