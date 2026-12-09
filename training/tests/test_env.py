"""Checks for training/env.py (seams: CrashLearnEnv.reset/.step, to_controls, map lists).

Run:  python -m pytest training/tests/test_env.py -v
"""
import numpy as np
import pytest

import env_simulation as es
from env import HARD_MAPS, TEST_MAPS, TRAIN_MAPS, CrashLearnEnv, EnvConfig, map_probabilities, to_controls

# A plain setup for tests that need a predictable track: Monza, grid start, no mirror.
PLAIN = dict(train_maps=("Monza",), random_start_prob=0.0, mirror_prob=0.0)


def run(env, action, steps, seed=0):
    """Reset, then repeat one action. Returns (observations, rewards, last step's flags/info)."""
    obs, _ = env.reset(seed=seed)
    observations, rewards = [obs], []
    term = trunc = False
    info = {}
    for _ in range(steps):
        obs, r, term, trunc, info = env.step(np.array(action, dtype=np.float32))
        observations.append(obs)
        rewards.append(r)
        if term or trunc:
            break
    return np.array(observations), np.array(rewards), term, trunc, info


def test_gymnasium_environment_checker_passes():
    from gymnasium.utils.env_checker import check_env
    check_env(CrashLearnEnv(EnvConfig(**PLAIN)), skip_render_check=True)


def test_observations_are_165_float32_within_bounds_while_driving_randomly():
    env = CrashLearnEnv(EnvConfig())
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        assert obs.shape == (165,) and obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            obs, _ = env.reset()


def test_driving_forward_slowly_earns_positive_reward():
    env = CrashLearnEnv(EnvConfig(**PLAIN))
    _, rewards, term, _, _ = run(env, (-0.6, 0.0), 40)     # ~2.8 m/s for 2 s
    assert not term
    assert rewards.sum() > 1.0                             # roughly metres travelled


def test_circling_into_the_wall_ends_in_a_dnf_with_a_20_point_penalty():
    # full left lock at the slowest speed: the car turns into the wall and gets stuck
    env = CrashLearnEnv(EnvConfig(**PLAIN))
    _, rewards, term, trunc, info = run(env, (-1.0, 1.0), 1000)
    assert term and not trunc
    stats = info["episode_stats"]
    assert stats["end_reason"] in ("stagnation", "offtrack")
    assert rewards[-1] <= -20.0 + 1.0                      # DNF penalty (plus at most a little progress)
    assert stats["map"] == "Monza" and stats["laps"] == 0


def test_time_limit_truncates_without_terminating():
    env = CrashLearnEnv(EnvConfig(**PLAIN, max_steps=20))
    _, rewards, term, trunc, info = run(env, (-0.6, 0.0), 100)
    assert len(rewards) == 20 and trunc and not term
    assert info["episode_stats"]["end_reason"] == "time_limit"


def test_each_wall_hit_costs_k_wall_and_is_counted():
    def steps(k):
        env = CrashLearnEnv(EnvConfig(**PLAIN, k_wall=k))
        env.reset(seed=3)
        out = []
        for _ in range(1000):          # circle into the wall until the DNF
            _, r, term, trunc, info = env.step(np.array((-1.0, 1.0), dtype=np.float32))
            out.append((r, info["wall_hit"]))
            if term or trunc:
                return out, info["episode_stats"]
        raise AssertionError("episode did not end")
    free, _ = steps(0.0)
    costly, stats = steps(100.0)
    hits = [h for _, h in costly]
    assert sum(hits) >= 1, "the car never hit the wall"
    for (r0, _), (r1, h) in zip(free, costly):
        assert r0 - r1 == pytest.approx(100.0 if h else 0.0, abs=1e-6)
    assert stats["wall_hits"] == sum(hits)


def test_jerky_steering_costs_k_steer_per_unit_of_change():
    zig = [(-0.6, 0.5), (-0.6, -0.5)] * 10                  # steering changes by 1.0 each step
    def total(k):
        env = CrashLearnEnv(EnvConfig(**PLAIN, k_steer=k))
        env.reset(seed=4)
        return sum(env.step(np.array(a, dtype=np.float32))[1] for a in zig)
    # first change is 0 -> 0.5 (0.5), then 19 changes of 1.0: 19.5 units in total
    assert total(0.0) - total(1.0) == pytest.approx(19.5, abs=1e-4)


NEWEST = slice(110, 165)   # the newest frame inside the 165 numbers


def test_hard_tracks_are_picked_twice_as_often():
    p = map_probabilities(EnvConfig())
    assert sum(p.values()) == pytest.approx(1.0)
    # 7 hard maps x 2 + 12 others x 1 = 26 shares
    for m in TRAIN_MAPS:
        assert p[m] == pytest.approx((2 if m in HARD_MAPS else 1) / 26)


def test_mirrored_track_shows_the_lidar_reversed():
    plain, _ = CrashLearnEnv(EnvConfig(**PLAIN)).reset(seed=5)
    mirrored, info = CrashLearnEnv(EnvConfig(**{**PLAIN, "mirror_prob": 1.0})).reset(seed=5)
    assert info["mirrored"]
    # pair k of the mirrored scan is pair 49-k of the real scan
    np.testing.assert_array_equal(mirrored[NEWEST][:50], plain[NEWEST][:50][::-1])


def test_mirrored_steering_turns_the_real_car_the_other_way_and_forward_still_pays():
    env = CrashLearnEnv(EnvConfig(**{**PLAIN, "mirror_prob": 1.0}))
    obs, _, _, _, _ = run(env, (-0.6, 0.3), 5)
    assert obs[-1][NEWEST][51] > 0                     # the brain sees itself steering left
    assert es.get_obs(0)["steering"] < 0               # the real car steers right
    _, rewards, term, _, _ = run(env, (-0.6, 0.0), 40)  # straight on a mirrored track
    assert not term and rewards.sum() > 1.0


def test_random_starts_are_on_track_and_face_forward():
    # Only progress counts here (wall and steering terms off): a straight-driving car
    # that starts in a corner may touch the wall, but it must first move FORWARD.
    env = CrashLearnEnv(EnvConfig(**{**PLAIN, "train_maps": ("Monza", "Montreal", "example"),
                                     "random_start_prob": 1.0, "k_wall": 0.0, "k_steer": 0.0}))
    first_scans = []
    for seed in range(6):
        obs, info = env.reset(seed=seed)
        assert info["start"] == "random"
        first_scans.append(obs[NEWEST][:50].copy())
        total, ended = 0.0, False
        for _ in range(30):                            # 1.5 s at ~2.8 m/s, straight
            _, r, term, trunc, _ = env.step(np.array((-0.6, 0.0), dtype=np.float32))
            total += r
            ended = term or trunc
            if ended:
                break
        assert not ended, f"seed {seed}: DNF right after a random start"
        assert total > 0.5, f"seed {seed}: no forward progress ({total:.2f})"
    assert len({s.tobytes() for s in first_scans}) == 6   # six different places


def test_set_weather_changes_the_rain_for_the_next_races():
    from weather import WeatherConfig
    env = CrashLearnEnv(EnvConfig(**PLAIN))
    env.set_weather(WeatherConfig(severity=0.0))      # step 6 can start training dry
    env.reset(seed=1)
    grips = [env.step(np.array((-0.6, 0.0), dtype=np.float32)) and es.get_step_info()["friction_current"]
             for _ in range(100)]
    assert all(g == 1.0 for g in grips)
    env.set_weather(WeatherConfig(severity=1.0, change_every_sec=(0.5, 1.0)))
    env.reset(seed=1)
    grips = [env.step(np.array((-0.6, 0.0), dtype=np.float32)) and es.get_step_info()["friction_current"]
             for _ in range(100)]
    assert min(grips) < 1.0


def test_grid_start_is_used_when_random_start_is_off():
    _, info = CrashLearnEnv(EnvConfig(**PLAIN)).reset(seed=0)
    assert info["start"] == "grid" and not info["mirrored"]


def test_same_seed_replays_the_same_episode():
    def episode(seed):
        env = CrashLearnEnv(EnvConfig())
        env.action_space.seed(seed)
        obs, info = env.reset(seed=seed)
        out_o, out_r = [obs], []
        for _ in range(100):
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            out_o.append(obs); out_r.append(r)
            if term or trunc:
                break
        return info["map"], np.array(out_o), np.array(out_r)
    m1, o1, r1 = episode(11)
    m2, o2, r2 = episode(11)
    assert m1 == m2
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(r1, r2)


@pytest.mark.parametrize("action, speed, steer", [
    ((-1.0, -1.0), 1.0, -0.4189),    # slowest, full right
    ((1.0, 1.0), 10.0, 0.4189),      # fastest, full left
    ((0.0, 0.0), 5.5, 0.0),          # middle
    ((-5.0, 7.0), 1.0, 0.4189),      # out-of-range actions are clipped first
])
def test_action_maps_to_1_to_10_mps_and_full_steering_without_reverse(action, speed, steer):
    s, st = to_controls(np.array(action, dtype=np.float32))
    assert s == pytest.approx(speed) and st == pytest.approx(steer)
    assert isinstance(s, float) and isinstance(st, float)


def test_test_tracks_are_never_used_for_training():
    assert set(TEST_MAPS) == {"Spa", "YasMarina", "BrandsHatch", "Sochi", "Budapest"}
    assert not set(TEST_MAPS) & set(TRAIN_MAPS)
    assert set(TEST_MAPS) | set(TRAIN_MAPS) == set(es.get_available_maps())
    assert len(TRAIN_MAPS) == 19 and "example" in TRAIN_MAPS


def test_hard_tracks_are_training_tracks():
    assert set(HARD_MAPS) == {"Montreal", "Hockenheim", "MoscowRaceway", "MexicoCity",
                              "Oschersleben", "Austin", "example"}
    assert set(HARD_MAPS) <= set(TRAIN_MAPS)
