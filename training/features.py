"""Observation preprocessing: raw simulator observation -> the numbers the brain reads.

THIS FILE IS COPIED VERBATIM INTO agent.py (step 8). Rules:
  - import nothing but numpy (the tournament checker allows only numpy, onnxruntime, os);
  - no imports of our own files;
  - change it here only, then regenerate agent.py, so training and tournament never differ.

One frame = 55 numbers, all roughly in [-1, 1]:
  [0:50]  LiDAR: 100 rays -> 50 by keeping the CLOSEST of each neighbouring pair, / 15 m
  [50]    speed / 10 m/s
  [51]    steering / 0.4189 rad
  [52]    grip: 0.7 (rain) -> 0, 1.0 (dry) -> 1
  [53:55] previous action (speed, steering), already in [-1, 1]
The brain gets the last 3 frames, oldest first: 165 numbers.
"""
import numpy as np

LIDAR_RAYS = 100
LIDAR_GROUP = 2
LIDAR_FEATURES = LIDAR_RAYS // LIDAR_GROUP   # 50
LIDAR_MAX_M = 15.0
SPEED_MAX = 10.0          # m/s
STEER_MAX = 0.4189        # rad
FRICTION_WET, FRICTION_DRY = 0.7, 1.0
FRAME_SIZE = LIDAR_FEATURES + 5               # 55
N_FRAMES = 3
OBS_SIZE = FRAME_SIZE * N_FRAMES              # 165


class FeatureBuilder:
    """Builds the stacked observation. Call reset() at the start of every race."""

    def __init__(self):
        self._frames = None

    def reset(self):
        self._frames = None

    def build(self, obs, info, prev_action):
        frame = np.zeros(FRAME_SIZE, dtype=np.float32)
        lidar = np.asarray(obs["lidar"], dtype=np.float32).reshape(LIDAR_FEATURES, LIDAR_GROUP)
        frame[:LIDAR_FEATURES] = np.clip(lidar.min(axis=1) / LIDAR_MAX_M, 0.0, 1.0)
        frame[50] = np.clip(float(obs["velocity"]) / SPEED_MAX, -1.0, 1.0)
        frame[51] = np.clip(float(obs["steering"]) / STEER_MAX, -1.0, 1.0)
        grip = (float(info["friction_current"]) - FRICTION_WET) / (FRICTION_DRY - FRICTION_WET)
        frame[52] = np.clip(grip, 0.0, 1.0)
        frame[53:55] = np.clip(np.asarray(prev_action, dtype=np.float32), -1.0, 1.0)
        if self._frames is None:
            self._frames = [frame] * N_FRAMES
        else:
            self._frames = self._frames[1:] + [frame]
        return np.concatenate(self._frames).astype(np.float32)
