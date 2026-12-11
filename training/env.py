"""env.py — the "driving school": a Gymnasium environment around the school simulator.

The AI (policy) and this environment talk in a loop, 20 times per simulated second:
    obs              = env.reset()            # start a race
    obs, reward, ... = env.step(action)       # "here is what I do" -> "here is what happened"

This file decides:
  * WHAT the AI sees      -> features.py (138 numbers, shared with agent.py)
  * WHAT the AI can do    -> 2 numbers in [-1, 1]: speed (-2..10 m/s) and steering (features.action_to_controls)
  * WHAT counts as good   -> the reward (REWARD_WEIGHTS)
  * WHEN a race stops     -> terminated (crash / DNF / finished) or truncated (time limit)

IMPORTANT: env_simulation is a module with ONE global simulator per Python process.
So: one RacingEnv per process. For parallel training use SubprocVecEnv (one process
per env), never DummyVecEnv with several envs.
"""

from __future__ import annotations

import os

import gymnasium as gym
import numpy as np

import sim_path  # noqa: F401  (makes env_simulation importable)
import env_simulation as E
import features as F
import weather

# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------
# Instructor's guidance: train on only 4 tracks, test on tracks never seen.
# The 4 are chosen to be as DIFFERENT as possible (numbers: training/track_stats.py,
# reasons: docs/part1_track_selection.md):
#   Montreal       very narrow      1.44 m wide (next narrowest: 1.95 m)        clockwise
#   Monza          long and fast    446 m, 95 m straight, then tight chicanes    clockwise
#   YasMarina      very twisty      16 tight corners, the most of all tracks     anticlockwise
#   MoscowRaceway  short + tight    323 m, 12 tight corners, 513 deg/100 m       anticlockwise
ALL_MAPS = tuple(E.get_available_maps())                         # 24 tracks (incl. "example")
TRAIN_MAPS = ("Montreal", "Monza", "YasMarina", "MoscowRaceway")
UNSEEN_MAPS = tuple(m for m in ALL_MAPS if m not in TRAIN_MAPS)  # 20 tracks never trained on
# Evaluated DURING training (same 4 every time, so the curves are comparable):
# the widest track, the oval, the longest track, and a short twisty one.
EVAL_MAPS = ("BrandsHatch", "IMS", "Spa", "Oschersleben")
assert set(TRAIN_MAPS) <= set(ALL_MAPS) and set(EVAL_MAPS) <= set(UNSEEN_MAPS)

# ---------------------------------------------------------------------------
# Reward: all weights in one place so we can tune them
# ---------------------------------------------------------------------------
REWARD_WEIGHTS = {
    "progress_per_m": 1.0,    # + per metre driven forward along the track (negative if backwards)
    "wall_hit": -1.0,         # per step where the car hits a wall
    "steer_change": -0.1,     # x |steering command now - steering command before|  (smooth driving)
    "lap": 5.0,               # bonus per completed lap
    "dnf": -10.0,             # off track or stuck for 10 s: race over
}

MAX_EPISODE_STEPS = 4000      # 200 s of race time (20 steps per second)

# ---------------------------------------------------------------------------
# Behaviour measurements (v2): logged only, they do NOT change the reward
# ---------------------------------------------------------------------------
# "Reversing when free": a reverse command while the nearest obstacle straight ahead
# (rays 45..54, about +-18 deg) is farther than FRONT_FREE_M. Reversing with a free road
# ahead is never useful, so this share should stay close to 0.
FRONT_RAYS = slice(45, 55)
FRONT_FREE_M = 1.0
# "Wrong-way event": at least WRONG_WAY_MIN_STEPS steps in a row (1 s) where the car moves
# FORWARD (velocity > 0.5 m/s) but its progress along the track goes DOWN. Backing away
# from a wall (velocity < 0) is not counted: that is the reverse doing its job.
WRONG_WAY_MIN_STEPS = 20
WRONG_WAY_MIN_SPEED = 0.5


def _track_length_m(csv_path: str) -> float:
    """Length of the centerline in metres, computed like the simulator does.

    progress_delta is "fraction of a lap"; times this length it becomes metres.
    Same closing rule as env_simulation._Sim._set_waypoints: the CSV is an open
    polyline whose last point sits one step before the first, so the closing
    segment counts as part of the lap.
    """
    wpts = E._parse_centerline_csv(csv_path)  # the simulator's own CSV parser
    if wpts.shape[0] >= 3:
        gap = float(np.hypot(*(wpts[0] - wpts[-1])))
        first_seg = float(np.hypot(*(wpts[1] - wpts[0])))
        if 0.0 < gap <= 2.0 * max(first_seg, 1e-9):
            wpts = np.vstack([wpts, wpts[0]])
    return float(np.sum(np.hypot(*np.diff(wpts, axis=0).T)))


def centerline_csv(name: str) -> str:
    """Path of a track's centerline CSV (same files the simulator loads)."""
    if name == "example":
        return os.path.join(E._EXAMPLES_DIR, "example_centerline.csv")
    return os.path.join(sim_path.MAPS_DIR, name, f"{name}_centerline.csv")


_LENGTH_CACHE: dict[str, float] = {}


def track_length(name: str) -> float:
    """Lap length of a track in metres (without loading the track in the simulator)."""
    if name not in _LENGTH_CACHE:
        _LENGTH_CACHE[name] = _track_length_m(centerline_csv(name))
    return _LENGTH_CACHE[name]


class RacingEnv(gym.Env):
    """One car, alone on a random track, under changing weather."""

    metadata = {"render_modes": []}
    _instances_in_process = 0   # guard: the simulator is a per-process singleton

    def __init__(self, maps=TRAIN_MAPS, weather_config: weather.WeatherConfig | None = None,
                 steps_per_map: int = 50_000, max_steps: int = MAX_EPISODE_STEPS,
                 reward_weights: dict | None = None, first_map: str | None = None):
        super().__init__()
        if RacingEnv._instances_in_process > 0:
            raise RuntimeError("Only one RacingEnv per process (env_simulation is a global "
                               "singleton). Use SubprocVecEnv for several envs.")
        RacingEnv._instances_in_process += 1
        self._closed = False

        # Installed HERE (not only in train.py) so that it runs inside every
        # SubprocVecEnv worker process: a monkey-patch only lives in one process.
        weather.install(weather_config)

        self.maps = tuple(maps)
        self.steps_per_map = max(1, int(steps_per_map))
        # Track of the very first episode (train.py gives each worker a different
        # one, so every training track is covered from the start).
        self.first_map = first_map
        self.max_steps = int(max_steps)
        self.w = dict(REWARD_WEIGHTS, **(reward_weights or {}))

        # What the AI sees: 138 numbers, roughly in [-1, 1].
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(F.OBS_SIZE,), dtype=np.float32)
        # What the AI does: [speed, steering], each in [-1, 1].
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(F.ACTION_DIM,), dtype=np.float32)

        self.builder = F.ObservationBuilder()
        self._track_len: dict[str, float] = {}
        self.map_name: str | None = None
        self._steps_on_map = 0

    # ------------------------------------------------------------------
    def set_weather(self, config: weather.WeatherConfig) -> None:
        """Curriculum hook, callable on every worker: vec_env.env_method('set_weather', cfg)."""
        weather.configure(config)

    def weather_status(self) -> dict:
        """Which process am I, is the weather patch active here, what is the weather now."""
        return {"pid": os.getpid(), "patched": weather.is_installed(), **weather.current()}

    def _choose_map(self, forced: str | None, reseeded: bool) -> None:
        # Loading a track takes ~0.5 s, and SubprocVecEnv steps all workers in
        # lockstep: while ONE worker loads a track, all the others wait. So each
        # worker stays on its track for `steps_per_map` steps (switching only at the
        # start of an episode). Track variety comes from the workers instead: with
        # 8 workers, every PPO update mixes experience from up to 8 tracks.
        if forced is not None:
            name = forced
        elif self.map_name is None and self.first_map is not None:
            name = self.first_map
        elif reseeded or self.map_name is None:
            # A seed must fully decide the episode: draw from ALL tracks, whatever
            # track happens to be loaded right now.
            name = str(self.np_random.choice(self.maps))
        elif self._steps_on_map >= self.steps_per_map:
            # Scheduled switch: move to a DIFFERENT track.
            others = [m for m in self.maps if m != self.map_name] or list(self.maps)
            name = str(self.np_random.choice(others))
        else:
            name = self.map_name
        if name != self.map_name:
            E.set_map(name, num_cars=1)
            self.map_name = name
            self._steps_on_map = 0
            if name not in self._track_len:
                self._track_len[name] = _track_length_m(E._WPT_PATH)

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)           # seeds self.np_random (map choice)
        options = options or {}
        self._choose_map(options.get("map"), reseeded=seed is not None)

        # Seed the weather AFTER the map is loaded: set_map() runs a hidden reset()
        # that draws weather too, but only when the track actually changes. Seeding
        # before it would give the same seed a different weather depending on
        # whether the track was already loaded (caught by gymnasium's check_env).
        if seed is not None:
            weather.seed(seed)             # same seed -> same weather timeline
        E.reset(num_cars=1, seed=seed)     # patched reset: also draws the new weather
        obs, info = E.get_obs(0), E.get_step_info()

        self._front_m = float(np.min(obs["lidar"][FRONT_RAYS]))
        self.reverse_steps = 0          # steps with a reverse command
        self.reverse_free_steps = 0     # ... of which with a free road ahead
        self.wrong_way_steps = 0
        self.wrong_way_events = 0
        self._wrong_way_run = 0
        self.steps = 0
        self.laps = 0
        self.wall_hits = 0
        self.distance_m = 0.0
        self.total_reward = 0.0
        self.reward_terms = {"progress": 0.0, "wall": 0.0, "steer": 0.0, "lap": 0.0, "dnf": 0.0}
        self.prev_action = np.zeros(F.ACTION_DIM, dtype=np.float32)
        return self.builder.reset(obs, info), self._info(None, info)

    # ------------------------------------------------------------------
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(F.ACTION_DIM), -1.0, 1.0)
        target_speed, steering = F.action_to_controls(action)

        E.apply_action(0, target_speed, steering)
        E.simulation_step()
        obs, info = E.get_obs(0), E.get_step_info()
        self.steps += 1
        self._steps_on_map += 1

        # ---- what happened this step ----
        metres = float(info["progress_delta"][0]) * self._track_len[self.map_name]
        hit_wall = bool(info["collisions"]["wall"][0])
        lap_done = bool(info["lap_complete"][0])
        status = int(info["agent_status"][0])          # 0 DNF, 1 racing, 2 finished
        steer_change = abs(float(action[1] - self.prev_action[1]))

        # ---- reward ----
        terms = {
            "progress": self.w["progress_per_m"] * metres,
            "wall": self.w["wall_hit"] * hit_wall,
            "steer": self.w["steer_change"] * steer_change,
            "lap": self.w["lap"] * lap_done,
            "dnf": self.w["dnf"] * (status == 0),
        }
        reward = sum(terms.values())
        for k, v in terms.items():          # per-episode breakdown, for debugging/TensorBoard
            self.reward_terms[k] += v

        # ---- behaviour measurements (not part of the reward) ----
        if target_speed < 0.0:
            self.reverse_steps += 1
            self.reverse_free_steps += int(self._front_m > FRONT_FREE_M)   # what the car saw when deciding
        self._front_m = float(np.min(obs["lidar"][FRONT_RAYS]))
        if status == 1 and metres < 0.0 and float(obs["velocity"]) > WRONG_WAY_MIN_SPEED:
            self.wrong_way_steps += 1
            self._wrong_way_run += 1
            self.wrong_way_events += int(self._wrong_way_run == WRONG_WAY_MIN_STEPS)
        else:
            self._wrong_way_run = 0

        # ---- bookkeeping ----
        self.distance_m += metres
        self.wall_hits += int(hit_wall)
        self.laps = int(obs["lap_count"])
        self.prev_action = action
        self.total_reward += reward

        # ---- end of episode? ----
        # terminated: the race itself is over (DNF or finished): nothing comes after.
        # truncated:  we stop for time; the race could have continued (the algorithm
        #             then still values the future instead of treating it as zero).
        terminated = status != 1
        truncated = (not terminated) and self.steps >= self.max_steps

        if status == 0:
            end = "stagnation" if info["stagnation"][0] else "off_track"
        elif status == 2:
            end = "finished"
        elif truncated:
            end = "time_limit"
        else:
            end = None

        # After a DNF/finish the simulator moves the car far off the map, so this
        # last observation is meaningless; it is never used to choose an action.
        return self.builder.step(obs, info, action), float(reward), terminated, truncated, \
            self._info(end, info)

    # ------------------------------------------------------------------
    def _info(self, end: str | None, info: dict) -> dict:
        return {
            "map": self.map_name,
            "laps": self.laps,
            "wall_hits": self.wall_hits,
            "distance_m": self.distance_m,
            "friction": float(info["friction_current"]),
            "end_reason": end,                                    # None while racing
            "dnf_reason": end if end in ("off_track", "stagnation") else None,
            "steps": self.steps,
            "episode_reward": self.total_reward,
            "reward_terms": dict(self.reward_terms),
            "reverse_share": self.reverse_steps / max(self.steps, 1),
            "reverse_free_share": self.reverse_free_steps / max(self.steps, 1),
            "wrong_way_steps": self.wrong_way_steps,
            "wrong_way_events": self.wrong_way_events,
        }

    def close(self):
        if not self._closed:
            self._closed = True
            RacingEnv._instances_in_process -= 1
        super().close()
