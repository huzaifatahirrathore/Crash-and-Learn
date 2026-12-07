"""weather.py — random, changing weather for TRAINING, without editing the school's file.

The school's simulation/env_simulation.py leaves two methods as TODO stubs:
    _Sim._update_friction()     -> friction never changes (always 1.0, dry)
    _Sim._update_lidar_noise()  -> LiDAR noise never changes (always ±0.1%)

The tournament changes both DURING the race, at unknown moments:
    friction    in [0.7, 1.0]    (1.0 = dry, 0.7 = heavy rain)
    lidar_noise in [0.001, 0.1]  (relative noise on each ray)

Instead of editing the school's file, we "monkey-patch" it: at runtime we replace
those methods on the _Sim class with our own versions. The file on disk stays
untouched; only the copy loaded in memory by our training process changes.

Usage:
    import sim_path, weather
    weather.install()                                  # random weather, full ranges
    weather.configure(weather.WeatherConfig.dry())     # curriculum: start dry
    weather.configure(weather.WeatherConfig(friction_range=(0.85, 1.0)))  # narrower
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

import sim_path  # noqa: F401  (adds simulation/ to sys.path)
import env_simulation as _es

# ---------------------------------------------------------------------------
# Limits from the project subject (the tournament stays inside these)
# ---------------------------------------------------------------------------
FRICTION_MIN, FRICTION_MAX = 0.7, 1.0
NOISE_MIN, NOISE_MAX = 0.001, 0.1
DRY_FRICTION, DRY_NOISE = 1.0, 0.001


@dataclass
class WeatherConfig:
    """All the weather knobs in one place."""

    enabled: bool = True                                 # False = always dry, like the school default
    friction_range: tuple[float, float] = (FRICTION_MIN, FRICTION_MAX)
    noise_range: tuple[float, float] = (NOISE_MIN, NOISE_MAX)
    change_every_sec: tuple[float, float] = (5.0, 30.0)  # random wait between two changes
    start_dry: bool = False                              # True = each episode starts dry, rain comes later

    @staticmethod
    def dry() -> "WeatherConfig":
        """Curriculum stage 0: no weather at all."""
        return WeatherConfig(enabled=False)

    def validated(self) -> "WeatherConfig":
        """Refuse ranges outside the subject's limits (training on impossible weather is wasted)."""
        f_lo, f_hi = self.friction_range
        n_lo, n_hi = self.noise_range
        t_lo, t_hi = self.change_every_sec
        assert FRICTION_MIN <= f_lo <= f_hi <= FRICTION_MAX, f"friction_range {self.friction_range}"
        assert NOISE_MIN <= n_lo <= n_hi <= NOISE_MAX, f"noise_range {self.noise_range}"
        assert 0.0 < t_lo <= t_hi, f"change_every_sec {self.change_every_sec}"
        return self


# Module-level state. env_simulation has ONE global simulator per process,
# so one weather state per process is enough (each training worker = one process).
_config = WeatherConfig()
_rng = np.random.default_rng()
_rng_pid = os.getpid()
_installed = False
_original_reset = None


def configure(config: WeatherConfig) -> None:
    """Change the weather settings. Takes effect at the next reset()."""
    global _config
    _config = config.validated()


def seed(value: int | None) -> None:
    """Seed the weather timeline (when and what changes), for reproducible runs."""
    global _rng, _rng_pid
    _rng = np.random.default_rng(value)
    _rng_pid = os.getpid()


def _r() -> np.random.Generator:
    """The weather RNG of THIS process.

    If a training worker was created by fork(), it inherits an exact copy of the
    parent's RNG, so every worker would get the SAME weather timeline. Detecting
    the new process id and re-seeding from fresh OS entropy prevents that.
    """
    global _rng, _rng_pid
    if os.getpid() != _rng_pid:
        _rng = np.random.default_rng()
        _rng_pid = os.getpid()
    return _rng


def current(sim=None) -> dict:
    """Current weather, for logging/tests. NOTE: the agent never sees 'noise'."""
    sim = sim or _es._get_sim()
    return {"friction": float(sim._friction), "noise": float(getattr(sim, "_wx_noise", DRY_NOISE))}


def is_installed() -> bool:
    """True if THIS process runs our weather (the stubs have been replaced)."""
    return _es._Sim._update_friction is _patched_update_friction


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------
def _sample_friction() -> float:
    lo, hi = _config.friction_range
    return float(_r().uniform(lo, hi))


def _sample_noise() -> float:
    # Log-uniform: the range covers two orders of magnitude (0.001 -> 0.1).
    # A plain uniform draw would be above 0.01 about 90% of the time, so
    # near-dry sensors would almost never appear. Log-uniform gives as many
    # draws in [0.001, 0.01] as in [0.01, 0.1].
    lo, hi = _config.noise_range
    return float(math.exp(_r().uniform(math.log(lo), math.log(hi))))


def _sample_hold_steps() -> int:
    """How many decision steps (20 per second) before the next change."""
    lo, hi = _config.change_every_sec
    hz = _es._DECISION_FREQ_HZ
    return max(1, int(round(_r().uniform(lo, hi) * hz)))


def _apply_friction(sim, friction: float) -> None:
    """Set friction in BOTH places: the physics engine and the value reported in info.

    The engine reads params['mu'] at every physics sub-step, so the change is felt
    immediately. self._friction is what get_step_info() returns as
    info["friction_current"], so the two always match.
    """
    sim._friction = float(friction)
    params = dict(_es._PARAMS)
    # REPLACE, not scale: friction IS the engine mu. The school's reset() already
    # does p["mu"] = self._friction (= 1.0, overriding _PARAMS["mu"] = 1.0489), and
    # _FRICTION_LO/_HI are documented as "engine mu". Same convention here, so a
    # given info["friction_current"] means the same grip in training and tournament.
    params["mu"] = sim._friction
    sim._sim.update_params(params, agent_idx=-1)  # -1 = all cars


# ---------------------------------------------------------------------------
# Replacement methods (installed on the _Sim class)
# ---------------------------------------------------------------------------
def _patched_reset(self, num_cars: int, seed: int | None = None) -> None:
    """Run the school's reset(), then draw this episode's starting weather.

    Everything weather-related is overwritten here, so nothing leaks from the
    previous episode: friction (engine + info), noise level, both timers, and
    the noise of the very first observation.
    """
    _original_reset(self, num_cars, seed)
    if not _config.enabled or _config.start_dry:
        friction, noise = DRY_FRICTION, DRY_NOISE
    else:
        friction, noise = _sample_friction(), _sample_noise()
    _apply_friction(self, friction)
    self._wx_noise = noise
    self._friction_countdown = _sample_hold_steps()   # new random timings
    self._wx_noise_countdown = _sample_hold_steps()
    # The school's reset() keeps the last step's noise array, so the first
    # get_obs() of a new episode would show the PREVIOUS episode's flicker.
    # Draw a fresh one at the new level instead.
    self._last_scan_noise = self._rng.uniform(-noise, noise, size=_es._LIDAR_RAYS)


def _patched_update_friction(self) -> None:
    """Called once per decision step by simulation_step()."""
    if not _config.enabled:
        return
    self._friction_countdown -= 1
    if self._friction_countdown <= 0:
        _apply_friction(self, _sample_friction())
        self._friction_countdown = _sample_hold_steps()


def _patched_update_lidar_noise(self) -> None:
    """Called once per decision step. Its own timer: rain and sensor noise change independently."""
    if _config.enabled:
        self._wx_noise_countdown -= 1
        if self._wx_noise_countdown <= 0:
            self._wx_noise = _sample_noise()
            self._wx_noise_countdown = _sample_hold_steps()
    level = getattr(self, "_wx_noise", DRY_NOISE)
    # Same formula as the school's code, only the level changes. self._rng is the
    # simulator's own RNG, so reset(seed=...) still makes the flicker reproducible.
    self._last_scan_noise = self._rng.uniform(-level, level, size=_es._LIDAR_RAYS)


def install(config: WeatherConfig | None = None) -> None:
    """Replace the two stub methods (and wrap reset). Safe to call more than once.

    A monkey-patch lives in the memory of ONE Python process. Training workers
    (SubprocVecEnv) are separate processes, so each one must call install()
    itself: env.py does it in its __init__, which runs inside every worker.
    """
    global _installed, _original_reset
    if config is not None:
        configure(config)
    if _installed:
        return
    _original_reset = _es._Sim.reset
    _es._Sim.reset = _patched_reset
    _es._Sim._update_friction = _patched_update_friction
    _es._Sim._update_lidar_noise = _patched_update_lidar_noise
    _installed = True
