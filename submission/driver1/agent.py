"""agent.py — driver1: the PPO driver trained in training/ (run ppo4, final_model).

Tournament contract: the loader creates Agent() once, then calls
    predict(obs, info) -> (target_speed m/s, steering rad)
every simulator step (20 Hz). Only os, numpy and onnxruntime may be imported.

How one call works
  1. obs/info -> 41-number frame -> 3-frame stack = 123 numbers   (features.py, copied below)
  2. model.onnx: 123 numbers -> 2 actions in [-1, 1]               (deterministic PPO actor)
  3. actions -> (speed 1..10 m/s, steering +-0.4189 rad)           (action_to_controls, copied below)
The agent remembers its own last action (it is part of the next frame) and resets
its memory when a new race starts (detected from info["step_count"] going back).

The block between the BEGIN/END markers is training/features.py copied VERBATIM
(training/check_agent.py fails if the two ever differ), so the car sees exactly
the same numbers it saw during training.
"""

import os

import numpy as np
import onnxruntime as ort

# ======================= BEGIN features.py (verbatim) =======================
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

ACTION_DIM = 2               # (speed command, steering command), both in [-1, 1]
SPEED_MIN_CMD = 1.0          # m/s, slowest the policy may ask for (never reverse, never stop)
SPEED_MAX_CMD = 10.0         # m/s

STACK_SIZE = 3               # frames remembered (current + 2 previous)
FRAME_SIZE = LIDAR_RAYS_OUT + 3 + ACTION_DIM          # 41
OBS_SIZE = FRAME_SIZE * STACK_SIZE                    # 123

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


def build_frame(obs: dict, info: dict, prev_action) -> np.ndarray:
    """One time step -> 41 float32 numbers, all roughly in [-1, 1]."""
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
    frame[LIDAR_RAYS_OUT + 3:] = prev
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

    speed:    -1 -> 1 m/s, +1 -> 10 m/s. Never reverse, never a full stop: stopping
              triggers the 10 s stagnation DNF, and reversing never helps a lap.
    steering: -1 -> -0.4189 rad (right), +1 -> +0.4189 rad (left).
    """
    a = np.clip(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM), -1.0, 1.0)
    target_speed = SPEED_MIN_CMD + (float(a[0]) + 1.0) * 0.5 * (SPEED_MAX_CMD - SPEED_MIN_CMD)
    steering = float(a[1]) * STEER_MAX
    return float(target_speed), float(steering)
# ======================== END features.py (verbatim) ========================


class Agent:
    """Deterministic PPO driver: same preprocessing as training, ONNX policy, own memory."""

    def __init__(self):
        here = os.path.dirname(os.path.abspath(__file__))
        options = ort.SessionOptions()
        # The network is tiny (~0.1 M weights): one thread is fastest and leaves the
        # other CPU cores to the simulator and to the other drivers in the race.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            os.path.join(here, "model.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.builder = ObservationBuilder()
        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.last_input = None        # the 123 numbers of the last call (used by the tests)
        self._started = False
        self._last_step_count = None

    def reset(self):
        """Forget the current race. Not called by the tournament; predict() detects new races itself."""
        self._started = False
        self._last_step_count = None

    def _new_race(self, info) -> bool:
        """A race starts on the first call, when step_count goes back, or at step_count 0/1.

        Why also 0/1: agent_loader makes a dry-run call with a fake obs at step_count 0,
        and sim_recorder's first real call comes at step_count 1 (step 0 has no decision).
        Without this rule the fake frame would stay in the memory of the real race.
        """
        step = info.get("step_count") if isinstance(info, dict) else None
        new = (not self._started) or (step is not None and (
            step <= 1 or (self._last_step_count is not None and step <= self._last_step_count)))
        self._started = True
        if step is not None:
            self._last_step_count = step
        return new

    def predict(self, obs, info):
        info = info if isinstance(info, dict) else {}
        if self._new_race(info):
            # Same as RacingEnv.reset(): previous action = 0, every slot of the stack = this frame.
            x = self.builder.reset(obs, info)
        else:
            # Same as RacingEnv.step(): the action we chose last time is part of the new frame.
            x = self.builder.step(obs, info, self.last_action)
        self.last_input = x

        action = self.session.run(None, {self.input_name: x.reshape(1, OBS_SIZE)})[0].reshape(ACTION_DIM)
        # Defensive: a NaN would crash nothing but steer randomly; 0 = mid speed, straight.
        action = np.clip(np.nan_to_num(action, nan=0.0), -1.0, 1.0).astype(np.float32)
        self.last_action = action

        target_speed, steering = action_to_controls(action)
        return float(target_speed), float(steering)
