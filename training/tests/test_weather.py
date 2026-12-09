"""Checks for training/weather.py.

Run:  python -m pytest training/tests/test_weather.py -v
"""
import numpy as np
import pytest

import env_simulation as es
import weather
from weather import WeatherConfig

SECONDS = 20  # decision steps per second


def _engine_mu() -> float:
    return float(es._get_sim()._sim.agents[0].params["mu"])


def _run(steps: int, seed: int = 0):
    """Reset, stand still for `steps` steps, record the weather at every step.
    (Weather keeps updating even after the parked car gets a stagnation DNF.)"""
    es.reset(num_cars=1, seed=seed)
    friction, noise, mu = [], [], []
    for _ in range(steps):
        es.apply_action(0, 0.0, 0.0)
        es.simulation_step()
        friction.append(es.get_step_info()["friction_current"])
        noise.append(weather.current_noise_level())
        mu.append(_engine_mu())
    return np.array(friction), np.array(noise), np.array(mu)


@pytest.fixture(autouse=True)
def installed():
    weather.install(WeatherConfig())
    yield
    weather.uninstall()
    weather.set_config(WeatherConfig())


def test_1_install_replaces_and_uninstall_restores_school_methods():
    assert es._Sim._update_friction is weather._update_friction
    weather.uninstall()
    assert es._Sim._update_friction is not weather._update_friction
    assert es._Sim.reset is not weather._reset


def test_2_race_can_start_dry_like_the_school_code():
    weather.set_config(WeatherConfig(random_start=False))
    es.reset(num_cars=1, seed=1)
    assert es.get_step_info()["friction_current"] == 1.0
    assert _engine_mu() == 1.0
    assert weather.current_noise_level() == weather.NOISE_DRY


def test_3_friction_changes_during_one_race_and_stays_in_range():
    friction, _, _ = _run(120 * SECONDS)          # 2 minutes of racing
    assert len(np.unique(np.round(friction, 6))) > 3, "friction never changed mid-race"
    assert friction.min() >= 0.7 and friction.max() <= 1.0


def test_4_car_really_drives_on_the_reported_grip():
    friction, _, mu = _run(60 * SECONDS)
    np.testing.assert_allclose(friction, mu)


def test_5_lidar_noise_changes_during_one_race_and_stays_in_range():
    _, noise, _ = _run(120 * SECONDS)
    assert len(np.unique(np.round(noise, 6))) > 3, "noise never changed mid-race"
    assert noise.min() >= 0.001 and noise.max() <= 0.1
    level = weather.current_noise_level()
    assert np.all(np.abs(es._get_sim()._last_scan_noise) <= level + 1e-12)


def test_6_friction_and_noise_change_at_different_moments():
    friction, noise, _ = _run(120 * SECONDS)
    f_moves = set(np.flatnonzero(np.diff(friction)))
    n_moves = set(np.flatnonzero(np.diff(noise)))
    assert f_moves and n_moves and f_moves != n_moves


def test_7_severity_zero_keeps_the_track_dry():
    weather.set_config(WeatherConfig(severity=0.0))
    friction, noise, _ = _run(60 * SECONDS)
    assert np.all(friction == 1.0) and np.all(noise == weather.NOISE_DRY)


def test_8_same_seed_gives_the_same_weather():
    a = _run(40 * SECONDS, seed=42)
    b = _run(40 * SECONDS, seed=42)
    c = _run(40 * SECONDS, seed=43)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_9_gradual_changes_have_small_steps():
    weather.set_config(WeatherConfig(ramp_probability=1.0, ramp_sec=(4.0, 5.0)))
    friction, _, _ = _run(120 * SECONDS)
    # 0.3 range spread over >= 80 steps -> at most ~0.004 per step
    assert np.abs(np.diff(friction)).max() < 0.005


def test_10_school_test_T08_passes_with_our_weather():
    import test_contract  # the school's own test file, unmodified
    weather.set_config(WeatherConfig(random_start=False))
    test_contract.t08_friction_initial_then_drop()


def test_12_first_observation_of_a_race_does_not_depend_on_the_previous_race():
    es.reset(num_cars=1, seed=7)
    first = np.asarray(es.get_obs(0)["lidar"]).copy()
    _run(50, seed=99)                       # another race leaves its last noise behind
    es.reset(num_cars=1, seed=7)
    np.testing.assert_array_equal(np.asarray(es.get_obs(0)["lidar"]), first)


def test_11_noise_really_reaches_the_lidar_observation():
    weather.set_config(WeatherConfig(random_start=False))
    es.reset(num_cars=1, seed=5)
    es.apply_action(0, 0.0, 0.0)
    es.simulation_step()
    sim = es._get_sim()
    sim._wx_noise = 0.1          # force heavy rain for one step
    sim._wx_n_target, sim._wx_n_step = 0.1, 0.0
    sim._wx_n_countdown = 10_000
    sim._update_lidar_noise()
    noisy = np.asarray(es.get_obs(0)["lidar"])
    sim._last_scan_noise = np.zeros(es._LIDAR_RAYS)
    clean = np.asarray(es.get_obs(0)["lidar"])
    rel = np.abs(noisy - clean) / np.maximum(clean, 1e-6)
    assert rel.max() > 0.01 and rel.max() <= 0.1 + 1e-6
