"""test_env.py — check the driving school (env.py) before training on it.

Run:  docker compose run --rm train python training/test_env.py

1. Official checkers: Gymnasium's and Stable-Baselines3's own env checkers.
2. Three episodes with RANDOM actions on 3 different tracks: observation sanity,
   reward breakdown, why each episode ended, and the weather seen during it.
3. SubprocVecEnv: several workers in parallel (how train.py will run), each with
   the weather patch installed and its own track/weather.
"""

import warnings

import numpy as np

import sim_path  # noqa: F401
import env as R
import weather

EPISODE_MAPS = ("Monza", "Montreal", "BrandsHatch")   # fast / narrowest / widest
# Random driving crashes within ~10 s, shorter than the normal 5-30 s between weather
# changes. For THIS test only, the weather changes every 1-4 s so that changes during
# an episode are visible. Training uses the normal settings.
TEST_WEATHER = weather.WeatherConfig(change_every_sec=(1.0, 4.0))


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 1. Official checkers
# ---------------------------------------------------------------------------
def run_checkers(env):
    section("1) Official environment checkers")
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gym_check(env, skip_render_check=True)
        sb3_check(env, warn=True)
    msgs = sorted({str(w.message).split("\n")[0] for w in caught
                   if "gym" in str(w.filename) or "stable_baselines3" in str(w.filename)})
    print("   gymnasium check_env       : PASS (no exception)")
    print("   stable-baselines3 check_env: PASS (no exception)")
    print(f"   warnings from the checkers : {len(msgs)}")
    for m in msgs:
        print(f"     - {m[:110]}")


# ---------------------------------------------------------------------------
# 2. Random episodes
# ---------------------------------------------------------------------------
def run_random_episodes(env):
    section("2) Three episodes with random actions")
    env.set_weather(TEST_WEATHER)
    rng = np.random.default_rng(0)
    for i, map_name in enumerate(EPISODE_MAPS):
        env.action_space.seed(100 + i)
        obs, info = env.reset(seed=10 + i, options={"map": map_name})
        lo, hi, finite = obs.copy(), obs.copy(), bool(np.all(np.isfinite(obs)))
        weather_log = [(0.0, info["friction"], weather.current()["noise"])]
        last_obs = obs
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if not (done and info["end_reason"] in ("off_track", "stagnation", "finished")):
                # The very last obs after a DNF/finish is taken with the car parked
                # off-map (meaningless, never used to act), so it is excluded.
                lo, hi = np.minimum(lo, obs), np.maximum(hi, obs)
                finite &= bool(np.all(np.isfinite(obs)))
                last_obs = obs
            w = (info["friction"], weather.current()["noise"])
            if w != weather_log[-1][1:]:
                weather_log.append((info["steps"] / 20.0, *w))
            if done:
                break

        t = info["reward_terms"]
        print(f"\nEpisode {i + 1}: {map_name}")
        print(f"   obs shape         : {last_obs.shape} {last_obs.dtype}")
        print(f"   obs min / max     : {lo.min():+.3f} / {hi.max():+.3f}   finite: {finite}   "
              f"inside [-1, 1]: {bool(lo.min() >= -1 and hi.max() <= 1)}")
        print(f"   steps             : {info['steps']}  ({info['steps'] / 20:.1f} s of race time)")
        print(f"   ended because     : {info['end_reason']}  "
              f"(terminated={terminated}, truncated={truncated})")
        print(f"   distance / laps   : {info['distance_m']:.1f} m / {info['laps']}   wall hits: {info['wall_hits']}")
        print(f"   total reward      : {info['episode_reward']:+.2f}  = progress {t['progress']:+.2f}"
              f"  wall {t['wall']:+.2f}  steer {t['steer']:+.2f}  lap {t['lap']:+.2f}  dnf {t['dnf']:+.2f}")
        print(f"   weather changes   : {len(weather_log) - 1} during the episode")
        for ts, f, n in weather_log:
            print(f"       t={ts:5.1f} s   friction={f:.3f}   lidar noise={n:.4f}")

        assert finite and lo.min() >= -1 and hi.max() <= 1
        assert abs(info["episode_reward"] - sum(t.values())) < 1e-6
        assert info["end_reason"] is not None
    env.set_weather(weather.WeatherConfig())


# ---------------------------------------------------------------------------
# 3. Parallel workers
# ---------------------------------------------------------------------------
def run_subproc_check(n_workers=4):
    section(f"3) SubprocVecEnv: {n_workers} workers in parallel (as in training)")
    import os
    import time
    from stable_baselines3.common.vec_env import SubprocVecEnv

    vec = SubprocVecEnv([R.RacingEnv for _ in range(n_workers)])
    vec.seed(0)
    vec.reset()
    t0, n = time.perf_counter(), 400
    for _ in range(n):
        vec.step(np.array([vec.action_space.sample() for _ in range(n_workers)]))
    rate = n * n_workers / (time.perf_counter() - t0)
    status = vec.env_method("weather_status")
    maps = vec.get_attr("map_name")
    vec.close()

    print(f"   main process pid: {os.getpid()}")
    for k, (s, m) in enumerate(zip(status, maps)):
        print(f"   worker {k}: pid={s['pid']:<5d} patched={s['patched']}  track={m:<13s}"
              f" friction={s['friction']:.3f}  noise={s['noise']:.4f}")
    print(f"   throughput: {rate:,.0f} env steps/s with {n_workers} workers (incl. random crashes + resets)")
    assert all(s["patched"] for s in status), "a worker runs without weather"
    assert len({s["pid"] for s in status}) == n_workers and os.getpid() not in {s["pid"] for s in status}
    assert len({(s["friction"], s["noise"]) for s in status}) == n_workers, "workers share weather"


if __name__ == "__main__":
    env = R.RacingEnv()
    run_checkers(env)
    run_random_episodes(env)
    env.close()
    run_subproc_check()
    print("\nAll environment tests passed.")
