"""features.py — turn the raw simulator data into the vector the neural network sees.

PURE NUMPY ON PURPOSE. This exact code must also run inside agent.py at tournament
time, where only `os`, `numpy` and `onnxruntime` may be imported. verify_submission.py
rejects any other import in agent.py (even `import features` or `import collections`),
so the code below is copied verbatim into agent.py. Training (env.py) and racing
(agent.py) therefore preprocess identically: same numbers in, same decisions out.

Per step, one FRAME of 46 numbers:
    [ 0..35]  LiDAR, 100 rays -> 36 sectors (min-pooled), 0 = touching, 1 = 15 m or more
    [36]      speed      / 10            -> -0.2 .. 1
    [37]      steering   / 0.4189        -> -1 .. 1
    [38]      friction   (0.7..1.0)      -> 0 .. 1
    [39]      progress along the track this step x 300 -> + right way, - wrong way (v2)
    [40..43]  RAW centre rays 48..51 (+-5.4 deg around straight ahead) / 15, NOT pooled (v3)
    [44..45]  previous action (policy output, already in -1 .. 1)
The network input is the last 3 frames, oldest first: 3 x 46 = 138 numbers.

Version 3 (driver1 v3) added [40..43]: the min-pooled front sectors (10 deg wide) report
the side walls at ~7 m on every straight, hiding how far the road ahead is really clear
(analysis of the v2 failures, docs/part1_training.md).
Version 2 (driver1 v2) added [39] and allowed a small reverse (speed -2 .. 10 m/s).
driver1 v1 used 41-number frames and speed 1 .. 10 m/s (git tag driver1-v1).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Constants (change here only; env.py and agent.py both read them)
# ---------------------------------------------------------------------------
LIDAR_RAYS_IN = 100          # rays produced by the simulator (360°, ray 0 and 99 point backwards)
LIDAR_RAYS_OUT = 36          # sectors kept after pooling (~10° each)
LIDAR_MAX_M = 15.0           # simulator clips distances to [0.1, 15] m

SPEED_SCALE = 10.0           # m/s, top of the action range
SPEED_OBS_MIN, SPEED_OBS_MAX = -2.0, 10.0
STEER_MAX = 0.4189           # rad, physical steering limit
FRICTION_MIN, FRICTION_MAX = 0.7, 1.0
# progress_delta is the fraction of a lap driven this step (negative = backwards along the
# track). A FIXED scale, not the track length, so the input never tells the network which
# track it is on. 10 m/s = 0.5 m/step: x300 gives 0.92 on the shortest track (164 m) and
# 0.27 on the longest (554 m). Driving the wrong way at speed gives the same values, negative.
PROGRESS_SCALE = 300.0

ACTION_DIM = 2               # (speed command, steering command), both in [-1, 1]
SPEED_MIN_CMD = -2.0         # m/s, small reverse to back away from a wall (simulator limit: -2)
SPEED_MAX_CMD = 10.0         # m/s

# Raw rays kept unpooled, for the look-ahead (v3). Ray i points at -178.2 + 3.6*i deg, so
# rays 49/50 are +-1.8 deg (they see the whole straight) and 48/51 are +-5.4 deg.
CENTRE_RAYS = (48, 49, 50, 51)

STACK_SIZE = 3               # frames remembered (current + 2 previous)
FRAME_SIZE = LIDAR_RAYS_OUT + 4 + len(CENTRE_RAYS) + ACTION_DIM   # 46
OBS_SIZE = FRAME_SIZE * STACK_SIZE                                # 138

# Sector boundaries for min-pooling 100 rays into 36 sectors (2 or 3 rays each).
# Rays are symmetric around straight ahead (between rays 49 and 50): ray i mirrors ray 99-i.
# These boundaries are symmetric too, so the left and right halves are pooled identically
# and sector 17 / sector 18 are the two "straight ahead" sectors.
_SECTOR_STARTS = np.round(np.linspace(0, LIDAR_RAYS_IN, LIDAR_RAYS_OUT + 1)).astype(np.int64)[:-1]


# ---------------------------------------------------------------------------
# Observation: raw obs/info -> one frame
# ---------------------------------------------------------------------------
def lidar_features(scan) -> np.ndarray:
    """100 distances in metres -> 36 values in [0, 1] (closest obstacle per sector)."""
    s = np.asarray(scan, dtype=np.float32).reshape(-1)
    if s.shape[0] != LIDAR_RAYS_IN:
        raise ValueError(f"expected {LIDAR_RAYS_IN} LiDAR rays, got {s.shape[0]}")
    # Defensive: a NaN/inf would poison the whole network output.
    s = np.nan_to_num(s, nan=LIDAR_MAX_M, posinf=LIDAR_MAX_M, neginf=0.0)
    s = np.clip(s, 0.0, LIDAR_MAX_M)
    # MIN-pooling: keep the CLOSEST reading of each sector. Averaging could hide a
    # thin wall corner between two far readings; the minimum never hides danger.
    pooled = np.minimum.reduceat(s, _SECTOR_STARTS)
    return (pooled / LIDAR_MAX_M).astype(np.float32)


def centre_features(scan) -> np.ndarray:
    """The 4 rays around straight ahead, raw (not pooled), in [0, 1]: how far the road is clear.

    Min-pooling keeps the closest ray of each 10-degree sector: on a straight, the edge ray of
    the front sectors hits the SIDE wall ~7 m away, so the pooled value says "wall at 7 m" on
    every straight. These raw rays read 15 m (1.0) on a straight and drop as a corner comes.
    """
    s = np.asarray(scan, dtype=np.float32).reshape(-1)
    c = s[list(CENTRE_RAYS)]
    c = np.nan_to_num(c, nan=LIDAR_MAX_M, posinf=LIDAR_MAX_M, neginf=0.0)
    return (np.clip(c, 0.0, LIDAR_MAX_M) / LIDAR_MAX_M).astype(np.float32)


def progress_feature(obs: dict, info: dict) -> float:
    """OUR car's progress this step, scaled to about [-1, 1]: + right way, - wrong way.

    info["progress_delta"] holds every car of the race ({car id: delta}). In the
    tournament our car is not always car 0, so we look up obs["agent_id"].
    """
    deltas = info.get("progress_delta") if info else None
    if not isinstance(deltas, dict):
        return 0.0
    delta = deltas.get(int(obs.get("agent_id", 0)), 0.0)
    delta = float(np.nan_to_num(float(delta), nan=0.0, posinf=0.0, neginf=0.0))
    return float(np.clip(delta * PROGRESS_SCALE, -1.0, 1.0))


def build_frame(obs: dict, info: dict, prev_action) -> np.ndarray:
    """One time step -> 46 float32 numbers, all roughly in [-1, 1]."""
    lidar = lidar_features(obs["lidar"])

    speed = float(np.clip(obs["velocity"], SPEED_OBS_MIN, SPEED_OBS_MAX)) / SPEED_SCALE
    steer = float(np.clip(obs["steering"], -STEER_MAX, STEER_MAX)) / STEER_MAX

    friction = float(info.get("friction_current", FRICTION_MAX)) if info else FRICTION_MAX
    friction = (friction - FRICTION_MIN) / (FRICTION_MAX - FRICTION_MIN)
    friction = float(np.clip(friction, 0.0, 1.0))

    prev = np.clip(np.asarray(prev_action, dtype=np.float32).reshape(ACTION_DIM), -1.0, 1.0)

    frame = np.empty(FRAME_SIZE, dtype=np.float32)
    frame[:LIDAR_RAYS_OUT] = lidar
    frame[LIDAR_RAYS_OUT + 0] = speed
    frame[LIDAR_RAYS_OUT + 1] = steer
    frame[LIDAR_RAYS_OUT + 2] = friction
    frame[LIDAR_RAYS_OUT + 3] = progress_feature(obs, info)
    c0 = LIDAR_RAYS_OUT + 4
    frame[c0:c0 + len(CENTRE_RAYS)] = centre_features(obs["lidar"])
    frame[c0 + len(CENTRE_RAYS):] = prev
    return frame


# ---------------------------------------------------------------------------
# Memory: the last STACK_SIZE frames
# ---------------------------------------------------------------------------
class FrameStack:
    """Keeps the last N frames, returns them as one flat vector (oldest first).

    A single frame is a photo; three frames are a tiny video. From the difference
    between them the network can tell whether a wall is getting closer and how fast
    the car is turning. This replaces a recurrent network (GRU/LSTM), which the
    subject forbids. Implemented with a plain numpy array (no collections.deque,
    because agent.py may not import collections).
    """

    def __init__(self, size: int = STACK_SIZE, frame_size: int = FRAME_SIZE):
        self.size = size
        self.frame_size = frame_size
        self._frames = np.zeros((size, frame_size), dtype=np.float32)

    def reset(self, first_frame: np.ndarray) -> np.ndarray:
        # Fill EVERY slot with the first frame. Zeros would mean "walls at 0 m,
        # speed 0" — a fake emergency at the start of every race.
        self._frames[:] = first_frame
        return self.get()

    def push(self, frame: np.ndarray) -> np.ndarray:
        self._frames[:-1] = self._frames[1:]   # drop the oldest, shift the others
        self._frames[-1] = frame                # newest goes last
        return self.get()

    def get(self) -> np.ndarray:
        return self._frames.reshape(-1).copy()


# ---------------------------------------------------------------------------
# Convenience: the full observation pipeline, identical for env.py and agent.py
# ---------------------------------------------------------------------------
class ObservationBuilder:
    """Remembers the previous action and the frame stack, so callers can't get it wrong.

        builder.reset(obs, info)                 # start of a race  -> 123 floats
        builder.step(obs, info, last_action)     # every next step  -> 123 floats
    """

    def __init__(self):
        self.stack = FrameStack()
        self.prev_action = np.zeros(ACTION_DIM, dtype=np.float32)

    def reset(self, obs: dict, info: dict) -> np.ndarray:
        self.prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        return self.stack.reset(build_frame(obs, info, self.prev_action))

    def step(self, obs: dict, info: dict, last_action) -> np.ndarray:
        self.prev_action = np.clip(np.asarray(last_action, dtype=np.float32).reshape(ACTION_DIM), -1.0, 1.0)
        return self.stack.push(build_frame(obs, info, self.prev_action))


# ---------------------------------------------------------------------------
# Action: network output in [-1, 1] -> physical commands (also shared)
# ---------------------------------------------------------------------------
def action_to_controls(action) -> tuple:
    """[a_speed, a_steer] in [-1, 1] -> (target_speed m/s, steering rad).

    speed:    -1 -> -2 m/s (reverse), -2/3 -> 0 m/s, +1 -> 10 m/s. The small reverse lets
              the car back away from a wall it is stuck against (v1 could only push
              forward into it until the 10 s stagnation DNF).
    steering: -1 -> -0.4189 rad (right), +1 -> +0.4189 rad (left).
    """
    a = np.clip(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM), -1.0, 1.0)
    target_speed = SPEED_MIN_CMD + (float(a[0]) + 1.0) * 0.5 * (SPEED_MAX_CMD - SPEED_MIN_CMD)
    steering = float(a[1]) * STEER_MAX
    return float(target_speed), float(steering)
