"""agent.py — PPO driver trained in training/ (see docs/part1_training.md).

Tournament contract: the loader creates Agent() once, then calls
    predict(obs, info) -> (target_speed m/s, steering rad)
every simulator step (20 Hz). Only os, numpy and onnxruntime may be imported.

How one call works
  1. obs/info -> one frame (LiDAR, speed, steering, friction, progress, previous action)
     -> last 3 frames stacked                                       (features.py, copied below)
  2. model.onnx: frames -> 2 actions in [-1, 1]                      (deterministic PPO actor)
  3. actions -> (speed -2..10 m/s, steering +-0.4189 rad)            (action_to_controls, copied below)
The agent remembers its own last action (it is part of the next frame) and resets
its memory when a new race starts (detected from info["step_count"]).

The block between the BEGIN/END markers is training/features.py copied VERBATIM by
training/make_agent.py (training/check_agent.py fails if the two ever differ), so the
car sees exactly the same numbers it saw during training.
"""
# GENERATED FILE in submission folders: edit training/agent_template.py or
# training/features.py, then run training/make_agent.py. (This template itself is not
# runnable: the features.py code is inserted at the marker below.)

import os

import numpy as np
import onnxruntime as ort

# ======================= BEGIN features.py (verbatim) =======================
# @@FEATURES_PY@@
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
        self.last_input = None        # the network input of the last call (used by the tests)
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
