"""Weather for training: grip (friction) and LiDAR noise that change DURING a race.

Why this file exists
--------------------
The project PDF says the tournament changes two weather values mid-race, at moments
we can't know in advance:
    friction    in [0.7, 1.0]    (1.0 = dry, 0.7 = heavy rain)
    lidar_noise in [0.001, 0.1]  (relative error on each LiDAR ray)
In the school's env_simulation.py, the two methods that should do this are TODO
placeholders, so the weather never changes. We must not edit that file, so this
module REPLACES those two methods at runtime ("monkey-patching"):

    import weather
    weather.install()            # once per process, before the first reset()

How the weather moves
---------------------
Each value has its own timer (friction and noise are independent, so the agent can't
guess the hidden noise level from the grip it is told). When a timer runs out, a new
target value is drawn; the value then either JUMPS to it (sudden downpour) or RAMPS
to it over a few seconds (rain getting heavier).

Curriculum: `severity` shrinks the ranges. 0 = always dry, 1 = full tournament ranges.
"""
from __future__ import annotations

from dataclasses import dataclass

import sim_path  # noqa: F401  (puts simulation/ on sys.path)
import env_simulation as es

FRICTION_DRY, FRICTION_WET = 1.0, 0.7
NOISE_DRY, NOISE_WET = 0.001, 0.1


@dataclass(frozen=True)
class WeatherConfig:
    severity: float = 1.0                              # 0 = always dry ... 1 = full range
    change_every_sec: tuple[float, float] = (5.0, 30.0)  # time between two weather changes
    ramp_probability: float = 0.5                      # chance a change is gradual, not sudden
    ramp_sec: tuple[float, float] = (1.0, 5.0)         # how long a gradual change takes
    random_start: bool = True                          # start each race in random weather

    def __post_init__(self) -> None:
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError(f"severity must be in [0, 1], got {self.severity}")

    def friction_range(self) -> tuple[float, float]:
        return FRICTION_DRY - self.severity * (FRICTION_DRY - FRICTION_WET), FRICTION_DRY

    def noise_range(self) -> tuple[float, float]:
        return NOISE_DRY, NOISE_DRY + self.severity * (NOISE_WET - NOISE_DRY)


_config = WeatherConfig()
_original: dict = {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def install(config: WeatherConfig | None = None) -> None:
    """Replace the school's weather placeholders with ours (safe to call twice)."""
    if config is not None:
        set_config(config)
    if _original:
        return
    _original["reset"] = es._Sim.reset
    _original["_update_friction"] = es._Sim._update_friction
    _original["_update_lidar_noise"] = es._Sim._update_lidar_noise
    es._Sim.reset = _reset
    es._Sim._update_friction = _update_friction
    es._Sim._update_lidar_noise = _update_lidar_noise


def uninstall() -> None:
    """Put the school's original methods back."""
    for name, fn in _original.items():
        setattr(es._Sim, name, fn)
    _original.clear()


def is_installed() -> bool:
    return bool(_original)


def set_config(config: WeatherConfig) -> None:
    """Change the weather settings (e.g. raise severity as training progresses).
    Takes effect at the next weather change or reset."""
    global _config
    _config = config


def get_config() -> WeatherConfig:
    return _config


def current_noise_level() -> float:
    """The hidden LiDAR noise level (for logging and tests only: the agent must NOT use it)."""
    return float(getattr(es._get_sim(), "_wx_noise", NOISE_DRY))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _steps(rng, seconds: tuple[float, float]) -> int:
    """Random duration in decision steps (20 steps = 1 s)."""
    lo = max(1, int(round(seconds[0] * es._DECISION_FREQ_HZ)))
    hi = max(lo, int(round(seconds[1] * es._DECISION_FREQ_HZ)))
    return int(rng.integers(lo, hi + 1))


def _new_move(rng, current: float, lo: float, hi: float) -> tuple[float, float]:
    """Draw the next target value. Returns (target, change per step)."""
    target = float(rng.uniform(lo, hi))
    if rng.random() < _config.ramp_probability:
        return target, (target - current) / _steps(rng, _config.ramp_sec)  # gradual
    return target, target - current                                          # sudden


def _advance(current: float, target: float, step: float) -> float:
    """Move `current` one step towards `target`, never past it."""
    nxt = current + step
    if (step >= 0 and nxt >= target) or (step < 0 and nxt <= target):
        return target
    return nxt


def _apply_friction(sim, value: float) -> None:
    """Same call the school code uses at reset: `mu` is REPLACED, so the grip the
    car drives on is exactly info["friction_current"]."""
    sim._friction = float(value)
    p = dict(es._PARAMS)
    p["mu"] = sim._friction
    sim._sim.update_params(p, agent_idx=-1)


# ---------------------------------------------------------------------------
# Replacement methods (self = the simulator object, es._Sim)
# ---------------------------------------------------------------------------
def _reset(self, num_cars: int, seed: int | None = None) -> None:
    _original["reset"](self, num_cars, seed)   # school reset: friction 1.0, timers
    rng = self._rng
    f_lo, f_hi = _config.friction_range()
    n_lo, n_hi = _config.noise_range()
    if _config.random_start:
        _apply_friction(self, rng.uniform(f_lo, f_hi))
        self._wx_noise = float(rng.uniform(n_lo, n_hi))
    else:
        self._wx_noise = NOISE_DRY
    self._wx_f_target, self._wx_f_step = self._friction, 0.0
    self._wx_n_target, self._wx_n_step = self._wx_noise, 0.0
    # The school code and its test T08 use _friction_countdown as the friction
    # timer, so we keep using it (with our own random durations).
    self._friction_countdown = _steps(rng, _config.change_every_sec)
    self._wx_n_countdown = _steps(rng, _config.change_every_sec)
    # The school reset keeps the previous race's last LiDAR noise, so the first
    # observation of a race would depend on the race before. Draw fresh noise.
    self._last_scan_noise = rng.uniform(-self._wx_noise, self._wx_noise, size=es._LIDAR_RAYS)


def _update_friction(self) -> None:
    self._friction_countdown -= 1
    if self._friction_countdown <= 0:
        lo, hi = _config.friction_range()
        self._wx_f_target, self._wx_f_step = _new_move(self._rng, self._friction, lo, hi)
        self._friction_countdown = _steps(self._rng, _config.change_every_sec)
    new = _advance(self._friction, getattr(self, "_wx_f_target", self._friction),
                   getattr(self, "_wx_f_step", 0.0))
    if new != self._friction:
        _apply_friction(self, new)


def _update_lidar_noise(self) -> None:
    if not hasattr(self, "_wx_noise"):          # sim built before install()
        self._wx_noise, self._wx_n_target, self._wx_n_step = NOISE_DRY, NOISE_DRY, 0.0
        self._wx_n_countdown = _steps(self._rng, _config.change_every_sec)
    self._wx_n_countdown -= 1
    if self._wx_n_countdown <= 0:
        lo, hi = _config.noise_range()
        self._wx_n_target, self._wx_n_step = _new_move(self._rng, self._wx_noise, lo, hi)
        self._wx_n_countdown = _steps(self._rng, _config.change_every_sec)
    self._wx_noise = _advance(self._wx_noise, self._wx_n_target, self._wx_n_step)
    # Same formula as the school placeholder, but with a level that changes:
    # each ray gets its own error in [-level, +level], redrawn every step.
    self._last_scan_noise = self._rng.uniform(-self._wx_noise, self._wx_noise, size=es._LIDAR_RAYS)
