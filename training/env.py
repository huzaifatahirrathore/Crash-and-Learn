"""Training environment: the school simulator wrapped as a standard gymnasium.Env.

This is where we decide (spec: .scratch/part1-env/spec.md):
  - what the car sees      -> features.FeatureBuilder (165 numbers)
  - what the car can do    -> 2 numbers in [-1, 1] mapped to speed 1..10 m/s and steering
  - the reward             -> metres of progress, minus wall hits, jerky steering and DNF
  - when an episode ends   -> DNF or 3 laps (terminated), time limit (truncated)
  - variety                -> random track (hard ones twice as often), random weather,
                              random start point, mirrored tracks

Never edits simulation/: the weather and the random start are added by replacing
simulator methods from our own files (monkey-patching).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

import sim_path  # noqa: F401  (puts simulation/ on sys.path)
import env_simulation as es
import weather
from features import OBS_SIZE, FeatureBuilder
from weather import WeatherConfig

SPEED_MIN, SPEED_MAX = 1.0, 10.0   # m/s: no reverse (team decision), never parked
STEER_MAX = 0.4189                 # rad

TEST_MAPS = ("Spa", "YasMarina", "BrandsHatch", "Sochi", "Budapest")
TRAIN_MAPS = tuple(m for m in es.get_available_maps() if m not in TEST_MAPS)
HARD_MAPS = ("Montreal", "Hockenheim", "MoscowRaceway", "MexicoCity",
             "Oschersleben", "Austin", "example")


def to_controls(action) -> tuple[float, float]:
    """Brain output (2 numbers in [-1, 1]) -> (target_speed m/s, steering rad).
    agent.py must use exactly the same mapping."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    speed = SPEED_MIN + (a[0] + 1.0) / 2.0 * (SPEED_MAX - SPEED_MIN)
    return float(speed), float(a[1] * STEER_MAX)


# ---------------------------------------------------------------------------
# Random start: replace the simulator's start-pose function from here (the school
# file is never edited). When an override pose is set, car 0 starts there.
# ---------------------------------------------------------------------------
_original_start_poses = es._Sim._start_poses
_start_override: np.ndarray | None = None


def _start_poses(self, n: int) -> np.ndarray:
    poses = _original_start_poses(self, n)
    if _start_override is not None:
        poses[0] = _start_override
    return poses


es._Sim._start_poses = _start_poses


def _random_centerline_pose(rng) -> np.ndarray:
    """A random point on the centre line, facing the next waypoint (the direction
    in which the simulator counts progress)."""
    wp = np.asarray(es._get_sim()._waypoints)[:, :2]
    i = int(rng.integers(len(wp) - 1))
    dx, dy = wp[i + 1] - wp[i]
    return np.array([wp[i, 0], wp[i, 1], np.arctan2(dy, dx)])


def map_probabilities(config: "EnvConfig") -> dict:
    """How often each training map is picked: hard maps count `hard_map_weight` times."""
    w = {m: (config.hard_map_weight if m in HARD_MAPS else 1.0) for m in config.train_maps}
    total = sum(w.values())
    return {m: v / total for m, v in w.items()}


def mirror_obs(obs: dict) -> dict:
    """Mirror image of the world: ray i <-> ray 99-i is an exact left/right flip
    (rays are symmetric around straight ahead), and steering changes sign."""
    out = dict(obs)
    out["lidar"] = np.asarray(obs["lidar"])[::-1].copy()
    out["steering"] = -float(obs["steering"])
    return out


@dataclass(frozen=True)
class EnvConfig:
    """Every setting a driver may want to change. One config per driver (step 7)."""
    train_maps: tuple = TRAIN_MAPS
    hard_map_weight: float = 2.0      # hard maps picked this many times more often
    random_start_prob: float = 0.5    # start at a random point instead of the grid
    mirror_prob: float = 0.5          # show a mirror image of the track
    max_steps: int = 3000             # time limit: 150 s (truncation, not failure)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    # reward weights
    k_progress: float = 1.0           # per metre of progress along the track
    k_wall: float = 0.5               # per wall hit
    k_steer: float = 0.1              # per unit of steering change (in [-1, 1] units)
    k_lap: float = 10.0               # per completed lap
    k_dnf: float = 20.0               # once, on DNF (off-track or too slow)


class CrashLearnEnv(gym.Env):
    """One car on one track. Only one simulator per process: use SubprocVecEnv for parallel envs."""

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None):
        super().__init__()
        self.config = config or EnvConfig()
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        weather.install(self.config.weather)
        self._features = FeatureBuilder()
        self._map = None
        self._mirrored = False
        self._start = "grid"
        self._lap_length = 1.0
        self._steps = 0
        self._prev_action = np.zeros(2, dtype=np.float32)

    # -- gymnasium API -------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        global _start_override
        super().reset(seed=seed)
        rng, c = self.np_random, self.config
        # Always draw in the same order (map, sim seed, start, mirror) so that one
        # setting never shifts the random numbers used by the others.
        probs = map_probabilities(c)
        names = list(probs)
        self._map = names[int(rng.choice(len(names), p=list(probs.values())))]
        sim_seed = int(rng.integers(2**31 - 1))
        random_start = bool(rng.random() < c.random_start_prob)
        self._mirrored = bool(rng.random() < c.mirror_prob)

        es.set_map(self._map)
        _start_override = _random_centerline_pose(rng) if random_start else None
        try:
            # The simulator's own random source (weather, LiDAR noise) is seeded from
            # ours, so one env seed replays the whole episode.
            es.reset(num_cars=1, seed=sim_seed)
        finally:
            _start_override = None
        self._start = "random" if random_start else "grid"
        self._lap_length = float(es._get_sim()._total_arc)
        self._steps = 0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._wall_hits = 0
        self._speed_sum = 0.0
        self._steer_change_sum = 0.0
        self._features.reset()
        return self._observe(), {"map": self._map, "start": self._start, "mirrored": self._mirrored}

    def step(self, action):
        c = self.config
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        speed, steer = to_controls(action)
        if self._mirrored:                   # the brain drives a mirror world:
            steer = -steer                   # its "left" is the real car's right
        es.apply_action(0, speed, steer)
        es.simulation_step()
        info = es.get_step_info()
        self._steps += 1

        status = info["agent_status"][0]
        wall_hit = bool(info["collisions"]["wall"][0])
        steer_change = float(abs(action[1] - self._prev_action[1]))
        self._prev_action = action

        # ---- reward -----------------------------------------------------------
        reward = c.k_progress * info["progress_delta"][0] * self._lap_length  # metres
        reward -= c.k_wall * wall_hit
        reward -= c.k_steer * steer_change
        reward += c.k_lap * bool(info["lap_complete"][0])
        if status == 0:                      # DNF: off-track or too slow
            reward -= c.k_dnf

        # ---- end of episode ---------------------------------------------------
        terminated = status in (0, 2)        # DNF or finished the 3 laps
        truncated = (not terminated) and self._steps >= c.max_steps

        obs = self._observe(info)
        self._wall_hits += wall_hit
        self._speed_sum += float(es.get_obs(0)["velocity"])
        self._steer_change_sum += steer_change
        step_info = {"map": self._map, "wall_hit": wall_hit}
        if terminated or truncated:
            step_info["episode_stats"] = self._episode_stats(status, info, truncated)
        return obs, float(reward), terminated, truncated, step_info

    def set_weather(self, config: WeatherConfig) -> None:
        """Change the weather settings (e.g. more rain as training goes on).
        Applies from the next weather change; fully from the next reset."""
        weather.set_config(config)

    # -- helpers -------------------------------------------------------------
    def _episode_stats(self, status, info, truncated) -> dict:
        if status == 2:
            reason = "finished"
        elif status == 0:
            reason = "stagnation" if info["stagnation"][0] else "offtrack"
        else:
            reason = "time_limit"
        n = max(self._steps, 1)
        return {
            "map": self._map,
            "laps": int(es.get_obs(0)["lap_count"]),
            "end_reason": reason,
            "wall_hits": int(self._wall_hits),
            "mean_speed": self._speed_sum / n,
            "mean_abs_steer_change": self._steer_change_sum / n,
        }

    def _observe(self, info=None):
        info = info if info is not None else es.get_step_info()
        obs = es.get_obs(0)
        if self._mirrored:
            obs = mirror_obs(obs)
        return self._features.build(obs, info, self._prev_action)
