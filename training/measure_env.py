"""Two measurements for the report (ticket 03). Not pass/fail tests.

1. Wall escape: on each training track, drive straight from the grid until the first
   wall hit, then try to escape with a simple "follow the gap" driver (steer towards
   the most open direction ahead). Two variants:
     - no reverse: forward at 1 m/s only (what env.py allows);
     - reverse first: back up 1 s at -2 m/s, then the same forward driver
       (measurement only, straight through the simulator).
   "Escaped" = 5 m of forward progress after the hit, without a DNF, within 20 s.
2. Speed: env steps per second with random actions (resets included), and the time
   1 million training steps would take on this machine.

Run:  python training/measure_env.py
"""
from __future__ import annotations

import os
import time

import numpy as np

import sim_path  # noqa: F401  (puts simulation/ on sys.path)
import env_simulation as es
from env import STEER_MAX, TRAIN_MAPS, CrashLearnEnv, EnvConfig
from weather import WeatherConfig

ESCAPE_STEPS = 400          # 20 s: longer than the 10 s stagnation window
ESCAPE_METRES = 5.0
RAY_ANGLES = -np.pi + np.pi / 100 + np.arange(100) * 2 * np.pi / 100   # ~ ray i heading (rad, + = left)
FRONT = slice(25, 75)       # rays within about +-90 degrees of straight ahead


def gap_steer(lidar) -> float:
    """Steering (rad) towards the most open direction ahead."""
    i = 25 + int(np.argmax(np.asarray(lidar)[FRONT]))
    return float(np.clip(RAY_ANGLES[i], -STEER_MAX, STEER_MAX))


def wall_escape(map_name: str, reverse: bool) -> str:
    env = CrashLearnEnv(EnvConfig(train_maps=(map_name,), random_start_prob=0.0, mirror_prob=0.0,
                                  max_steps=10_000, weather=WeatherConfig(severity=0.0)))
    env.reset(seed=0)
    for _ in range(2000):                               # straight at ~4 m/s until a wall
        _, _, term, _, info = env.step(np.array((-0.33, 0.0), dtype=np.float32))
        if term:
            return "DNF before any wall hit"
        if info["wall_hit"]:
            break
    else:
        return "never hit a wall"
    lap = env._lap_length
    gained = 0.0
    plan = ([-2.0] * 20 if reverse else []) + [1.0] * ESCAPE_STEPS
    for speed in plan:
        steer = gap_steer(es.get_obs(0)["lidar"])
        es.apply_action(0, speed, -steer if speed < 0 else steer)  # reversing: wheel the other way
        es.simulation_step()
        info = es.get_step_info()
        gained += info["progress_delta"][0] * lap
        if gained >= ESCAPE_METRES:
            return "escaped"
        if info["agent_status"][0] != 1:
            return "DNF (stagnation)" if info["stagnation"][0] else "DNF (offtrack)"
    return "stuck"


def speed(n_steps: int = 3000) -> float:
    env = CrashLearnEnv(EnvConfig())
    env.action_space.seed(0)
    env.reset(seed=0)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    return n_steps / (time.perf_counter() - t0)


if __name__ == "__main__":
    print("== Wall escape after the first wall hit (follow-the-gap driver) ==")
    counts = {False: 0, True: 0}
    for m in TRAIN_MAPS:
        no_rev, rev = wall_escape(m, False), wall_escape(m, True)
        counts[False] += no_rev == "escaped"
        counts[True] += rev == "escaped"
        print(f"{m:14s} no reverse: {no_rev:20s} reverse first: {rev}")
    print(f"escaped without reverse: {counts[False]}/{len(TRAIN_MAPS)} tracks; "
          f"with reverse: {counts[True]}/{len(TRAIN_MAPS)}")

    print("\n== Speed ==")
    sps = speed()
    cores = os.cpu_count() or 1
    print(f"one env: {sps:.0f} steps/s; CPU threads: {cores}")
    for n in (4, 8):
        print(f"1M steps with {n} envs (if they scale linearly): {1e6 / (sps * n) / 3600:.2f} h")
