# WildTrack Multi-Camera Tracking System — System Summary & Architecture

This document provides a detailed overview of the system architecture, codebase structure, component contributions, mathematical formulations, and step-by-step workflows of the multiclass-ready multi-camera tracking system.

---

## 1. System Architecture Overview

The system is designed to support two distinct pipelines:
1. **Offline Batch processing pipeline**: Runs sequentially in stages, caching data to disk, evaluating tracking performance (MOTA/IDF1) against ground truth, and rendering top-down visualization videos.
2. **Online Real-Time streaming pipeline**: Runs concurrently in multiple threads, using single-model batch GPU inference, asynchronous frame pre-fetching queues, and a decoupled GUI rendering loop to achieve high-frequency playback (20+ FPS) on laptop GPUs.

### 1.1 Offline Batch Pipeline Architecture
```mermaid
graph TD
    A[Camera Videos / Frames] --> B[Stage 1: YOLOv8 + ByteTrack per Cam]
    B -->|Cache JSON| C[Stage 2: Homography Projection Z=0]
    C -->|Cache JSON| D[Stage 3: Bipartite Hungarian Association]
    D -->|Global Tracks JSON| E[Stage 4: CLEAR MOT Evaluation]
    D -->|Global Tracks JSON| F[Stage 5: Floor Plan Video Render]
```

### 1.2 Online Real-Time Streaming Architecture (`live_demo.py`)
```mermaid
graph TD
    subgraph Background Reader Threads
        R1[Reader C1]
        R2[Reader C2]
        R3[Reader C3]
    end

    subgraph Pipeline Worker Thread
        Q[Camera Frame Queues]
        Y[Single-Model Batch YOLOv8 Inference]
        BT[ByteTrack per Cam]
        Proj[Homography Projection]
        Clust[Spatial Clustering with Same-Cam Exclusion]
        Hungarian[Hungarian Global Matcher]
        Render[Canvas Renderer]
    end

    subgraph GUI Main Thread
        DQ[Display Queue]
        GUI[cv2.imshow + cv2.waitKey Keyboard Listener]
    end

    R1 & R2 & R3 -->|Sequence of (idx, frame)| Q
    Q -->|Synchronized Frame List| Y
    Y -->|Stacked Predictions| BT
    BT -->|Local Bounding Boxes| Proj
    Proj -->|World coordinates in cm| Clust
    Clust -->|Centroids & Exclusions| Hungarian
    Hungarian -->|Global IDs & Trails| Render
    Render -->|Fully Rendered Canvas| DQ
    DQ -->|BGR Image canvas| GUI
```

---

## 2. What We Implemented (Key Features & Optimizations)

*   **Same-Camera Exclusion Constraint**: Solved the identity-sharing issue where nearby pedestrians were erroneously grouped into a single track by enforcing that two separate detections from the *same camera* can never join the same spatial cluster.
*   **SciPy Hungarian Matcher**: Swapped the greedy matching algorithm for a robust linear sum assignment solver (`linear_sum_assignment`) with temporal memory buffers to dramatically reduce identity switches.
*   **YOLO Batch Inference**: Replaced the sequential execution of $N$ YOLO models with a single shared model instance, performing inference on all camera frames stacked into a single list in a single forward pass on the GPU.
*   **Asynchronous Frame Decoders**: Offloaded the slow sequential frame reading (`cap.read()` and `cap.set()`) to separate threads. Reader threads grab frames sequentially and skip frames via `cap.grab()` rather than using slow seek operations.
*   **Decoupled Display Thread**: Offloaded frame rendering and tracking computation to a background pipeline thread, leaving the main thread to handle window drawing and keyboard events exclusively.

---

## 3. Codebase Structure & Component Breakdown

### 3.1 Orchestration and Visualizers
*   `main.py`: The entry point for the offline batch pipeline. Coordinates the execution of Stages 1 through 5, loading configurations and saving JSON checkpoints.
*   `live_demo.py`: The interactive real-time visualizer. Integrates asynchronous readers, batch YOLO inference, spatial clustering, Hungarian matching, and decoupled GUI rendering. Saves the output to `output/live_demo.mp4`.
*   `default.yaml`: Central configuration containing paths, active camera lists, model thresholds, ByteTrack tuning parameters, and speed variables.

### 3.2 Core Algorithms & Pipelines
*   `detect_track.py`: Contains the logic for detection (YOLOv8) and local tracking (ByteTrack) for Stage 1 of the batch pipeline.
*   `project.py`: Handles Stage 2 of the batch pipeline, projecting foot-point pixels to world coordinate centimeters using calibration homographies.
*   `associate.py`: Performs Stage 3 cross-camera tracking, clustering detections, and matching them across time using the Hungarian algorithm.
*   `evaluate.py`: Calculates standard MOT metrics (MOTA, MOTP, IDF1, IDs) against WildTrack ground truth annotations for Stage 4.
*   `visualize.py`: Renders the offline top-down visualization video for Stage 5.

### 3.3 Calibrations and Utilities
*   `utils/calibration.py`: Handles camera calibration parameters (intrinsics $K$, extrinsics $rvec$, $tvec$) and computes homographies to project pixels to the ground plane $Z=0$ in world centimeters.
*   `utils/io_utils.py`: Shared functions for handling files, directories, and JSON input/output.
*   `utils/visualization.py`: Shared rendering utilities (color schemes, trails, grid lines, stats overlays).

---

## 4. Detailed Workflows

### 4.1 Offline Batch Workflow
```mermaid
sequenceDiagram
    autonumber
    participant main as main.py
    participant dt as detect_track.py
    participant pr as project.py
    participant ass as associate.py
    participant ev as evaluate.py
    participant vis as visualize.py

    main->>dt: Run Stage 1 (YOLO + ByteTrack per camera)
    dt-->>main: Save local tracklet detections to detection cache JSONs
    main->>pr: Run Stage 2 (Foot-point Pixel → World centimeter projection)
    pr-->>main: Save projected world-space tracklets to projection cache JSONs
    main->>ass: Run Stage 3 (Clustering + Hungarian cross-camera tracking)
    ass-->>main: Save associated global tracks database to global tracks JSON
    main->>ev: Run Stage 4 (Compute MOTA/IDF1 metrics vs Ground Truth)
    ev-->>main: Print evaluation summary report
    main->>vis: Run Stage 5 (Generate top-down visualization video)
    vis-->>main: Save output video to disk
```

### 4.2 Online Streaming Workflow (`live_demo.py`)
1.  **Initialization**:
    *   Load YAML parameters from `default.yaml`.
    *   Load a single YOLOv8 model on the GPU and set up intrinsic/extrinsic calibrations.
    *   Initialize one ByteTrack tracker instance and one video capture handle (`cv2.VideoCapture`) per camera.
2.  **Thread Activation**:
    *   Start one `CameraFrameReader` daemon thread for each camera. The thread continuously decodes frames sequentially (using `cap.grab()` and `cap.read()`) and pushes them to a local queue.
    *   Start the `PipelineWorker` thread to handle tracking computations.
3.  **Pipeline Processing**:
    *   The `PipelineWorker` pops synchronized frames from all camera queues.
    *   It stacks the frames into a batch list and passes them to the single YOLOv8 model for inference.
    *   For each camera, YOLO detections are run through its ByteTrack instance.
    *   Local foot-points are projected to world coordinates ($X, Y$ in cm).
    *   Cross-camera detections are clustered using a spatial threshold ($D_{thresh} = 100\text{ cm}$) and a strict same-camera exclusion filter.
    *   Centroids are associated with active global tracks using Hungarian linear assignment.
    *   The complete display canvas (mosaic + bird's-eye view + stats) is rendered, written to `output/live_demo.mp4`, and pushed to the `display_queue`.
4.  **GUI Rendering**:
    *   The main thread polls key interactions (`q` for quit, `p` for pause, `s` for screenshot, `+/-` for speed).
    *   It pulls the latest canvas from `display_queue` and renders it via `cv2.imshow()`.
5.  **Shutdown**:
    *   If a stop is triggered (EOF or quit), the `stopped` flag is set.
    *   The pipeline thread and reader threads are joined and terminated.
    *   Video writers and capture handles are closed, and window instances are destroyed.

---

## 5. Mathematical & Algorithmic Formulations

### 5.1 Ground-Plane Homography Derivation
For a point on the ground plane ($Z = 0$) in world coordinates:
$$
\mathbf{X}_w = \begin{bmatrix} X & Y & 0 & 1 \end{bmatrix}^T
$$

The projection to the image coordinates $\mathbf{x} = [u, v, 1]^T$ is:
$$
s \cdot \mathbf{x} = K \cdot \left[ R \cdot \begin{bmatrix} X \\ Y \\ 0 \end{bmatrix} + \mathbf{t} \right] = K \cdot \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & \mathbf{t} \end{bmatrix} \cdot \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix}
$$

Thus, the homography matrix mapping world $XY$ to image pixels is:
$$
H_{w \to i} = K \cdot \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & \mathbf{t} \end{bmatrix}
$$

We compute the inverse homography $H_{i \to w} = H_{w \to i}^{-1}$ to map foot-points $[u, v]^T$ back to world coordinates, adding the empirical translation offset to align with the WildTrack grid:
$$
\begin{bmatrix} X_{raw} \\ Y_{raw} \\ s \end{bmatrix} = H_{i \to w} \cdot \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
$$
$$
X = \frac{X_{raw}}{s} + 299.0 \text{ cm}, \quad Y = \frac{Y_{raw}}{s} + 896.0 \text{ cm}
$$

### 5.2 Spatial Clustering with Same-Camera Exclusion
To group multi-camera detections belonging to the same physical person, we perform within-frame greedy clustering. Detections are grouped into a cluster if their distance is less than $D_{thresh} = 100.0$ cm. 
**Identity Constraint**: Detections from the *same* camera are prohibited from joining the same cluster (ensuring separate physical individuals remain separate):
$$
\forall d_a, d_b \in \mathcal{C}_k, \quad \text{cam}(d_a) \neq \text{cam}(d_b)
$$

### 5.3 Linear Sum Assignment
Active tracks are matched to the current frame's cluster centroids by solving the bipartite matching problem using the Hungarian algorithm (via `scipy.optimize.linear_sum_assignment`):
$$
\min \sum_{i} \sum_{j} C_{i,j} X_{i,j}
$$
where $C_{i,j}$ is the Euclidean distance in world centimetres between track $i$ and centroid $j$. Matches exceeding $D_{thresh}$ are rejected.

---

## 6. Track ID Consistency & Re-association Behavior

### 6.1 Consistent ID Matching
The tracker attempts to preserve the unique global ID of each tracked pedestrian from the moment they enter the scene until they leave:
* **Spatial Matching**: In each new frame, if the Hungarian algorithm successfully matches a cluster centroid to an active track, that cluster is assigned the **existing global ID** of the track.
* **Trail History**: Active IDs retain their color and historical walking trail (up to 40 steps) drawn on the bird's-eye canvas.

### 6.2 Key Constraints & ID Resets (Limitations)
Because this system is purely **spatial-temporal** and does not use visual appearance Re-ID models (such as deep learning feature embeddings from ResNet/OSNet), it is subject to the following rules:

1. **Occlusion & Disappearance (`t_thresh` Limit)**:
   * If a person is hidden or walks out of the camera coverage for more than `t_thresh` (default 30) frames, their track is retired and deleted from memory.
   * If they reappear later, they will be treated as a new track and assigned a **new global ID**.
2. **Speed & Frame Skipping (`d_thresh` Limit)**:
   * If a person moves faster than $100\text{ cm}$ between consecutive processed frames (or if a huge frame skip occurs), the Euclidean cost matrix value will exceed `d_thresh`. The Hungarian solver will reject the match, resulting in a **new global ID**.
3. **Identity Swaps (Crowds)**:
   * When two people walk very close together (within $1\text{ meter}$), their spatial proximity can cause the Hungarian matching cost to become ambiguous, potentially leading to an ID swap.
