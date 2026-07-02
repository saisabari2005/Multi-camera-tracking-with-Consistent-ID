"""
associate.py — Cross-camera data association to produce globally consistent track IDs.

Algorithm per frame:
  1. Collect all world-coordinate detections from all cameras for frame F.
  2. Within-frame spatial clustering: group detections within D_THRESH=100 cm
     (same person seen by multiple cameras).  Uses single-linkage merging.
  3. Two-stage Hungarian assignment:
       Stage 1 — strict D_THRESH gate for fresh tracks (miss_count == 0).
       Stage 2 — 3× relaxed gate for coasting tracks (0 < miss_count <= T_THRESH)
       using velocity-predicted positions.
  4. Create new global tracks for unmatched clusters.
  5. Age out tracks absent for > T_THRESH=60 annotated frames.

Output: ``output/global_trajectories.json``
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from utils.io_utils import load_json, merge_world_tracklets, save_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

D_THRESH: float = 100.0   # cm — spatial gate for within-frame clustering and assignment
T_THRESH: int   = 60      # annotated frames — max gap before a track is killed (was 30)


# ---------------------------------------------------------------------------
# Within-frame spatial clustering
# ---------------------------------------------------------------------------

def _cluster_detections(
    dets: List[Dict],
    d_thresh: float,
) -> List[List[Dict]]:
    """Group detections that are within *d_thresh* cm of each other.

    Enforces a same-camera exclusion constraint: two detections from the same
    camera can never belong to the same cluster, since a single-camera view
    would not detect the same physical person as multiple separate boxes.

    Args:
        dets: List of detection dicts with ``world_xy: [X, Y]``.
        d_thresh: Maximum inter-detection distance to merge into one cluster.

    Returns:
        List of clusters, each cluster being a list of detection dicts.
    """
    clusters: List[List[Dict]] = []
    centroids: List[np.ndarray] = []

    for det in dets:
        cam_id = det.get("cam_id", "?")
        xy = np.array(det["world_xy"], dtype=np.float64)

        if not centroids:
            clusters.append([det])
            centroids.append(xy.copy())
            continue

        # Find nearest existing cluster centroid that does not contain this camera
        best_idx = -1
        best_dist = d_thresh

        for idx, cluster in enumerate(clusters):
            cams_in_cluster = {d.get("cam_id", "?") for d in cluster}
            if cam_id != "?" and cam_id in cams_in_cluster:
                continue  # Skip merging if this camera is already represented

            d = np.linalg.norm(xy - centroids[idx])
            if d < best_dist:
                best_dist = d
                best_idx = idx

        if best_idx != -1:
            clusters[best_idx].append(det)
            # Update running centroid
            n = len(clusters[best_idx])
            centroids[best_idx] = (centroids[best_idx] * (n - 1) + xy) / n
        else:
            clusters.append([det])
            centroids.append(xy.copy())

    return clusters


def _cluster_centroid(cluster: List[Dict]) -> np.ndarray:
    """Compute the mean world XY of a cluster.

    Args:
        cluster: List of detection dicts.

    Returns:
        Shape-(2,) float64 array ``[X, Y]`` centroid.
    """
    positions = np.array([d["world_xy"] for d in cluster], dtype=np.float64)
    return positions.mean(axis=0)


# ---------------------------------------------------------------------------
# Hungarian assignment
# ---------------------------------------------------------------------------

def _predicted_xy(track: Dict) -> np.ndarray:
    """Velocity-predicted world position for a coasting track.

    Args:
        track: Active track dict, must contain ``last_world_xy`` and optionally
               ``velocity`` (EMA-smoothed cm/frame vector).

    Returns:
        Shape-(2,) float64 array of predicted world XY.
    """
    xy  = np.array(track["last_world_xy"], dtype=np.float64)
    vel = np.array(track.get("velocity", [0.0, 0.0]), dtype=np.float64)
    miss = int(track.get("miss_count", 0))
    return xy + vel * min(miss, 5)  # cap lookahead at 5 frames


def _ema_velocity(old_vel: List[float], disp: np.ndarray, alpha: float = 0.4) -> List[float]:
    """Update EMA velocity with new per-frame displacement.

    Args:
        old_vel: Previous velocity ``[vx, vy]``.
        disp: Frame-to-frame displacement vector (shape 2).
        alpha: EMA smoothing factor (higher = more reactive).

    Returns:
        Updated velocity as a 2-element list.
    """
    old = np.array(old_vel, dtype=np.float64)
    return (alpha * disp + (1.0 - alpha) * old).tolist()


def associate_frame(
    active_tracks: List[Dict],
    clusters: List[List[Dict]],
    d_thresh: float = D_THRESH,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Two-stage Hungarian match of active global tracks to detection clusters.

    Stage 1 uses positions directly from ``last_world_xy`` with a strict gate
    (``d_thresh``) only for *fresh* tracks (``miss_count == 0``).
    Stage 2 uses velocity-predicted positions with a relaxed 3× gate for
    *coasting* tracks (``0 < miss_count <= t_thresh``).

    Args:
        active_tracks: List of active global track state dicts.
        clusters: List of detection clusters for the current frame.
        d_thresh: Base distance gate in cm.

    Returns:
        Tuple of:
          - ``matches``: list of ``(track_idx, cluster_idx)`` pairs.
          - ``unmatched_tracks``: indices of tracks with no matched cluster.
          - ``unmatched_clusters``: indices of clusters with no matched track.
    """
    n_tracks  = len(active_tracks)
    n_clusters = len(clusters)

    if n_tracks == 0:
        return [], [], list(range(n_clusters))
    if n_clusters == 0:
        return [], list(range(n_tracks)), []

    centroids = [_cluster_centroid(cl) for cl in clusters]

    def _hungarian_gate(track_indices, cluster_indices, gate):
        """Run Hungarian assignment for a subset of tracks/clusters."""
        if not track_indices or not cluster_indices:
            return [], track_indices, cluster_indices
        sub_tracks = [active_tracks[i] for i in track_indices]
        sub_cents  = [centroids[j] for j in cluster_indices]
        cost = np.zeros((len(sub_tracks), len(sub_cents)), dtype=np.float64)
        for i, t in enumerate(sub_tracks):
            t_xy = _predicted_xy(t) if t.get("miss_count", 0) > 0 else np.array(t["last_world_xy"])
            for j, c_xy in enumerate(sub_cents):
                cost[i, j] = np.linalg.norm(t_xy - c_xy)
        row_ind, col_ind = linear_sum_assignment(cost)
        m_t, m_c, matches = set(), set(), []
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < gate:
                matches.append((track_indices[r], cluster_indices[c]))
                m_t.add(r); m_c.add(c)
        unmatched_t = [track_indices[i] for i in range(len(sub_tracks)) if i not in m_t]
        unmatched_c = [cluster_indices[j] for j in range(len(sub_cents)) if j not in m_c]
        return matches, unmatched_t, unmatched_c

    # Stage 1: fresh tracks, strict gate
    fresh_idxs    = [i for i in range(n_tracks) if active_tracks[i].get("miss_count", 0) == 0]
    coasting_idxs = [i for i in range(n_tracks) if active_tracks[i].get("miss_count", 0) >  0]
    all_cluster_idxs = list(range(n_clusters))

    s1_matches, _, unmatched_c1 = _hungarian_gate(fresh_idxs, all_cluster_idxs, d_thresh)
    matched_c_set = {c for _, c in s1_matches}

    # Stage 2: coasting tracks, relaxed 3× gate, only unmatched clusters
    remaining_c = [j for j in all_cluster_idxs if j not in matched_c_set]
    s2_matches, unmatched_t2, unmatched_c2 = _hungarian_gate(coasting_idxs, remaining_c, d_thresh * 3.0)

    all_matches = s1_matches + s2_matches
    matched_t_set = {t for t, _ in all_matches}
    unmatched_tracks   = [i for i in range(n_tracks)  if i not in matched_t_set]
    matched_c_final    = {c for _, c in all_matches}
    unmatched_clusters = [j for j in range(n_clusters) if j not in matched_c_final]

    return all_matches, unmatched_tracks, unmatched_clusters


# ---------------------------------------------------------------------------
# Global tracker state machine
# ---------------------------------------------------------------------------

class GlobalTracker:
    """Maintains a pool of global tracks across frames and cameras.

    Uses two-stage Hungarian matching with velocity prediction:
    Stage 1: Strict d_thresh gate for fresh active tracks (miss_count == 0).
    Stage 2: Relaxed 3x gate for coasting tracks using velocity prediction.

    Every unmatched detection cluster gets a brand-new, guaranteed-unique
    global ID. No two people can share the same ID.
    """

    def __init__(self, d_thresh: float = D_THRESH, t_thresh: int = T_THRESH) -> None:
        """Initialise the tracker with spatial and temporal thresholds.

        Args:
            d_thresh: Maximum assignment distance in cm.
            t_thresh: Frames without observation before a track is deleted.
        """
        self.d_thresh = d_thresh
        self.t_thresh = t_thresh
        self._next_id: int = 0
        self._active_tracks: List[Dict] = []
        self._observations: Dict[int, List[Dict]] = defaultdict(list)
        self._last_frame: int = -1

    def update(self, frame_id: int, detections: List[Dict]) -> None:
        """Process detections for one frame using two-stage matching.

        Args:
            frame_id: Current frame index.
            detections: All world-coordinate detections for this frame.
        """
        if not detections:
            for t in self._active_tracks:
                t["miss_count"] += 1
            self._age_out_tracks(frame_id)
            return

        # Step 1: Cluster detections within this frame
        clusters = _cluster_detections(detections, self.d_thresh)

        # Step 2: Two-stage Hungarian assignment
        matches, unmatched_tracks, unmatched_clusters = associate_frame(
            self._active_tracks, clusters, self.d_thresh
        )

        # Step 3: Update matched tracks
        for track_idx, cluster_idx in matches:
            cluster  = clusters[cluster_idx]
            centroid = _cluster_centroid(cluster)
            track    = self._active_tracks[track_idx]
            gid      = track["global_id"]

            old_xy = np.array(track["last_world_xy"], dtype=np.float64)
            disp   = centroid - old_xy

            track["velocity"]      = _ema_velocity(track.get("velocity", [0.0, 0.0]), disp)
            track["last_world_xy"] = centroid.tolist()
            track["last_frame"]    = frame_id
            track["miss_count"]    = 0

            seen_cams: set = set()
            for det in cluster:
                cam = det.get("cam_id", "?")
                if cam not in seen_cams:
                    self._observations[gid].append({
                        "frame_id": frame_id,
                        "cam_id": cam,
                        "world_xy": det["world_xy"],
                        "local_track_id": det.get("track_id", -1),
                    })
                    seen_cams.add(cam)

        # Step 4: Brand-new unique global ID for every unmatched cluster
        for cluster_idx in unmatched_clusters:
            cluster  = clusters[cluster_idx]
            centroid = _cluster_centroid(cluster)
            gid      = self._next_id
            self._next_id += 1

            self._active_tracks.append({
                "global_id":     gid,
                "last_world_xy": centroid.tolist(),
                "velocity":      [0.0, 0.0],
                "last_frame":    frame_id,
                "miss_count":    0,
            })

            seen_cams: set = set()
            for det in cluster:
                cam = det.get("cam_id", "?")
                if cam not in seen_cams:
                    self._observations[gid].append({
                        "frame_id": frame_id,
                        "cam_id": cam,
                        "world_xy": det["world_xy"],
                        "local_track_id": det.get("track_id", -1),
                    })
                    seen_cams.add(cam)

        # Step 5: Increment miss counter for unmatched active tracks
        for track_idx in unmatched_tracks:
            self._active_tracks[track_idx]["miss_count"] += 1

        # Step 6: Remove tracks that have been lost too long
        self._age_out_tracks(frame_id)
        self._last_frame = frame_id

    def _age_out_tracks(self, frame_id: int) -> None:
        """Delete tracks that have exceeded the temporal gap threshold."""
        surviving = []
        for track in self._active_tracks:
            if track["miss_count"] <= self.t_thresh:
                surviving.append(track)
            else:
                logger.debug(
                    "Track G%d aged out at frame %d (miss_count=%d)",
                    track["global_id"], frame_id, track["miss_count"],
                )
        self._active_tracks = surviving

    def get_trajectories(self) -> List[Dict]:
        """Return the complete list of global trajectories.

        Returns:
            List of dicts with ``global_id`` and ``observations`` list.
            Tracks with zero observations are excluded.
        """
        trajectories = []
        for gid, obs_list in self._observations.items():
            if obs_list:
                trajectories.append({
                    "global_id": gid,
                    "observations": obs_list,
                })
        trajectories.sort(key=lambda t: t["global_id"])
        return trajectories

    @property
    def n_active(self) -> int:
        """Number of currently active global tracks."""
        return len(self._active_tracks)

# ---------------------------------------------------------------------------
# Main association runner
# ---------------------------------------------------------------------------

def run_association(
    cameras: List[str],
    input_dir: Path,
    output_dir: Path,
    d_thresh: float = D_THRESH,
    t_thresh: int = T_THRESH,
    overwrite: bool = False,
) -> List[Dict]:
    """Merge world tracklets from all cameras into global trajectories.

    Reads ``world_tracklets_C{N}.json`` from *input_dir*, runs frame-by-frame
    global association, and saves ``global_trajectories.json`` to *output_dir*.

    Args:
        cameras: Camera IDs to include (order does not matter).
        input_dir: Directory containing world tracklet JSON files.
        output_dir: Directory to write ``global_trajectories.json``.
        d_thresh: Spatial gate in cm for within-frame clustering and assignment.
        t_thresh: Track gap threshold (frames) before a track is killed.
        overwrite: Re-run even if ``global_trajectories.json`` already exists.

    Returns:
        List of global trajectory dicts.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_path = output_dir / "global_trajectories.json"
    if out_path.exists() and not overwrite:
        logger.info("Loading existing global trajectories from %s", out_path)
        return load_json(out_path)

    # Load and merge all world tracklets
    logger.info("Loading world tracklets for cameras: %s", cameras)
    all_tracklets = merge_world_tracklets(cameras, input_dir)

    if not all_tracklets:
        logger.error("No world tracklets found — cannot run association")
        return []

    # Build frame-indexed lookup
    frame_to_dets: Dict[int, List[Dict]] = defaultdict(list)
    for tkl in all_tracklets:
        fid = tkl.get("frame_id")
        if fid is not None and "world_xy" in tkl:
            frame_to_dets[fid].append(tkl)

    sorted_frame_ids = sorted(frame_to_dets.keys())
    logger.info(
        "Running association over %d frames, %d total detections",
        len(sorted_frame_ids), len(all_tracklets),
    )

    tracker = GlobalTracker(d_thresh=d_thresh, t_thresh=t_thresh)

    for frame_id in tqdm(sorted_frame_ids, desc="Associating frames", unit="frame"):
        dets = frame_to_dets[frame_id]
        tracker.update(frame_id, dets)

        logger.debug(
            "Frame %d: %d dets → %d active global tracks",
            frame_id, len(dets), tracker.n_active,
        )

    trajectories = tracker.get_trajectories()

    logger.info(
        "Association complete: %d global trajectories", len(trajectories)
    )

    save_json(trajectories, out_path)
    logger.info("Saved global trajectories → %s", out_path)
    return trajectories
