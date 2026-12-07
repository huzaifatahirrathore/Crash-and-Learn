"""check_weather.py — prove that weather.py works.

Run:  docker compose run --rm train python training/check_weather.py

Checks:
  1. Weather OFF  -> friction stays 1.0 and noise stays 0.001 (school default).
  2. Weather ON   -> friction and noise change DURING one episode, independently,
                     always inside the subject's ranges.
  3. info["friction_current"] always equals the friction the physics engine uses.
  4. The LiDAR flicker really has the size of the current noise level.
  5. The school's own test T08 passes with our patch installed.
"""

import sim_path  # noqa: F401
import weather
import env_simulation as E

STEPS = 20 * 120  # 2 minutes of race time (20 decisions per second)


def run_episode(cfg: weather.WeatherConfig, map_name: str, seed: int):
    weather.configure(cfg)
    weather.seed(seed)
    E.set_map(map_name)
    E.reset(num_cars=1, seed=seed)
    sim = E._get_sim()
    changes = []
    last = None
    for t in range(STEPS):
        E.apply_action(0, 0.0, 0.0)  # car stands still: we only test the weather
        E.simulation_step()
        info = E.get_step_info()
        w = weather.current()
        engine_mu = sim._sim.agents[0].params["mu"]
        # Check 3: reported friction == friction used by the physics
        assert abs(info["friction_current"] - engine_mu) < 1e-12, (info["friction_current"], engine_mu)
        # Check 4: every ray's relative noise stays within ±level
        flicker = float(abs(sim._last_scan_noise).max())
        assert flicker <= w["noise"] + 1e-12
        # Ranges from the subject
        assert 0.7 <= w["friction"] <= 1.0 and 0.001 <= w["noise"] <= 0.1, w
        key = (round(w["friction"], 3), round(w["noise"], 4))
        if key != last:
            changes.append((t / 20.0, *key))
            last = key
    return changes


def show(title, changes):
    print(f"\n{title}")
    print(f"  {'time (s)':>8} | {'friction':>8} | {'noise':>7}")
    for t, f, n in changes:
        print(f"  {t:8.1f} | {f:8.3f} | {n:7.4f}")


def main():
    weather.install()

    # 1. Weather OFF
    ch = run_episode(weather.WeatherConfig.dry(), "Monza", seed=0)
    show("1) Weather OFF (curriculum stage 0)", ch)
    assert len(ch) == 1 and ch[0][1:] == (1.0, 0.001), ch
    print("  -> OK: stays dry the whole time")

    # 2. Weather ON, full ranges
    ch = run_episode(weather.WeatherConfig(), "Spa", seed=1)
    show("2) Weather ON, full ranges, changes every 5-30 s", ch)
    assert len(ch) >= 4, "weather should change several times in 2 minutes"
    print(f"  -> OK: {len(ch) - 1} changes in 2 minutes, all inside the subject's ranges")

    # 2b. Start dry + narrow range (curriculum stage 1)
    ch = run_episode(weather.WeatherConfig(start_dry=True, friction_range=(0.9, 1.0),
                                           noise_range=(0.001, 0.02)), "Monza", seed=2)
    show("2b) Start dry, light rain only (friction 0.9-1.0, noise <= 0.02)", ch)
    assert ch[0][1:] == (1.0, 0.001)
    assert all(f >= 0.9 and n <= 0.02 for _, f, n in ch)
    print("  -> OK: starts dry, stays inside the narrow ranges")

    print("\n3) info['friction_current'] == engine mu at every step: OK")
    print("4) LiDAR flicker always within ±noise level: OK")

    # 5. School test T08 with our patch
    import test_contract
    try:
        weather.configure(weather.WeatherConfig(start_dry=True))  # T08 expects 1.0 right after reset
        test_contract.t08_friction_initial_then_drop()
        print("5) School test T08 (friction starts at 1.0, then drops): PASS")
    finally:
        weather.configure(weather.WeatherConfig())

    check_reset_is_clean()
    check_subprocesses()

    print("\nAll weather checks passed.")


# ---------------------------------------------------------------------------
# 6. reset() restarts the weather cleanly
# ---------------------------------------------------------------------------
def check_reset_is_clean():
    print("\n6) Weather restarts cleanly at every reset()")
    weather.configure(weather.WeatherConfig())
    weather.seed(7)
    E.set_map("Monza")
    E.reset(num_cars=1)
    sim = E._get_sim()
    hz = E._DECISION_FREQ_HZ
    print(f"  {'episode':>7} | {'start friction':>14} | {'start noise':>11} | "
          f"{'1st friction change':>19} | {'1st noise change':>16}")
    starts = []
    for ep in range(5):
        # Play part of an episode so the timers and values are "dirty"...
        for _ in range(300):
            E.apply_action(0, 0.0, 0.0)
            E.simulation_step()
        # ...then start a new one.
        E.reset(num_cars=1)
        w = weather.current()
        f_cd, n_cd = sim._friction_countdown, sim._wx_noise_countdown
        assert E.get_step_info()["friction_current"] == sim._sim.agents[0].params["mu"] == w["friction"]
        assert 5 * hz <= f_cd <= 30 * hz and 5 * hz <= n_cd <= 30 * hz, (f_cd, n_cd)  # FULL new timers
        assert float(abs(sim._last_scan_noise).max()) <= w["noise"]  # first obs uses the NEW noise
        starts.append((w["friction"], w["noise"], f_cd, n_cd))
        print(f"  {ep + 1:7d} | {w['friction']:14.3f} | {w['noise']:11.4f} | "
              f"{f_cd / hz:17.1f} s | {n_cd / hz:14.1f} s")
    assert len({s[:2] for s in starts}) == len(starts), "each episode should start with new weather"
    print("  -> OK: new values + new full-length timers every episode, nothing left over")


# ---------------------------------------------------------------------------
# 7. Each subprocess gets the patch (and its OWN weather timeline)
# ---------------------------------------------------------------------------
def _worker(call_install: bool):
    """Runs inside a child process, like one SubprocVecEnv worker will."""
    import os
    import sim_path  # noqa: F401
    import weather as w
    import env_simulation as es
    if call_install:
        w.install()  # what env.py's __init__ will do
    es.set_map("Monza")
    es.reset(num_cars=1)
    patched = es._Sim._update_friction is w._patched_update_friction
    frictions = []
    for t in range(20 * 60):
        es.apply_action(0, 0.0, 0.0)
        es.simulation_step()
        if t % 200 == 0:
            frictions.append(round(es.get_step_info()["friction_current"], 3))
    return os.getpid(), patched, frictions


def check_subprocesses():
    import multiprocessing as mp
    print("\n7) Subprocesses (SubprocVecEnv runs one simulation per process)")
    print("   friction sampled every 10 s over 1 minute, per worker:")
    for method in ("forkserver", "spawn", "fork"):  # forkserver = SB3's default on Linux
        ctx = mp.get_context(method)
        with ctx.Pool(3) as pool:
            results = pool.map(_worker, [True, True, True])
        for pid, patched, fr in results:
            print(f"   {method:10s} pid={pid:<5d} patched={patched}  friction={fr}")
        assert all(p for _, p, _ in results), f"{method}: patch missing in a worker"
        timelines = [tuple(fr) for _, _, fr in results]
        assert len(set(timelines)) == 3, f"{method}: workers share the same weather timeline"
    # Negative control: a fresh process that does NOT call install() has no weather.
    with mp.get_context("spawn").Pool(1) as pool:
        pid, patched, fr = pool.map(_worker, [False])[0]
    print(f"   spawn, NO install() pid={pid:<5d} patched={patched} friction={fr}")
    assert not patched and set(fr) == {1.0}
    print("  -> OK: every worker that calls install() is patched, each with its own timeline;\n"
          "     a worker that skips it stays dry -> install() MUST run inside each worker (env.__init__)")


if __name__ == "__main__":
    main()
