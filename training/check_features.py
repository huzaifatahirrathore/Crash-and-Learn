"""check_features.py — prove that features.py does what we claim.

Run:  docker compose run --rm train python training/check_features.py
"""

import ast
import math
import os
import time

import numpy as np

import sim_path  # noqa: F401
import features as F

HERE = os.path.dirname(os.path.abspath(__file__))


def check_imports():
    tree = ast.parse(open(os.path.join(HERE, "features.py")).read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    allowed = {"os", "numpy", "onnxruntime"}  # same list as verify_submission.py
    assert mods <= allowed, f"forbidden imports: {mods - allowed}"
    print(f"1) imports = {sorted(mods)} -> allowed in agent.py: OK")


def check_sectors():
    starts = list(F._SECTOR_STARTS) + [F.LIDAR_RAYS_IN]
    sectors = [list(range(starts[k], starts[k + 1])) for k in range(F.LIDAR_RAYS_OUT)]
    sizes = sorted({len(s) for s in sectors})
    assert len(sectors) == 36 and sizes == [2, 3]
    # Mirror symmetry: sector k (right side) == sector 35-k (left side) with ray i <-> 99-i
    for k in range(36):
        assert sorted(99 - i for i in sectors[k]) == sectors[35 - k], k
    # Ray i points at -178.2° + 3.6°*i (negative = right, positive = left, 0 = straight ahead)
    ang = lambda i: math.degrees(-math.pi * 0.99 + i * 2 * math.pi / 100)
    print("2) 100 rays -> 36 sectors of 2-3 rays, left/right mirror-symmetric: OK")
    for k, name in [(0, "behind (right)"), (9, "right side"), (17, "ahead, right half"),
                    (18, "ahead, left half"), (26, "left side"), (35, "behind (left)")]:
        r = sectors[k]
        print(f"   sector {k:2d} = rays {r[0]:2d}-{r[-1]:2d}  ({ang(r[0]):+7.1f}° .. {ang(r[-1]):+7.1f}°)  {name}")


def check_min_pooling():
    scan = np.full(100, 12.0, dtype=np.float32)
    scan[48] = 0.6                      # one close obstacle, slightly right of straight ahead
    out = F.lidar_features(scan)
    assert out.shape == (36,) and out.dtype == np.float32
    assert math.isclose(out[17], 0.6 / 15, rel_tol=1e-6)   # min kept in sector 17
    assert np.allclose(np.delete(out, 17), 12.0 / 15)
    mean_would_be = (12 + 0.6 + 12) / 3
    print(f"3) min-pooling: obstacle at 0.6 m in a sector of [12, 0.6, 12] m -> reads 0.6 m "
          f"(averaging would say {mean_would_be:.1f} m and hide it): OK")


def check_centre_rays():
    # A straight 2.4 m wide: the side walls are 1.2 m away, so a ray at angle a hits them
    # at 1.2 / sin(a) (capped at 15 m). This is what the car sees on a real straight.
    ang = np.radians(-178.2 + 3.6 * np.arange(100))
    scan = np.minimum(1.2 / np.maximum(np.abs(np.sin(ang)), 1e-6), 15.0).astype(np.float32)
    scan[np.cos(ang) < 0] = 15.0                       # behind: open (not what we test)
    pooled = F.lidar_features(scan) * F.LIDAR_MAX_M
    centre = F.centre_features(scan) * F.LIDAR_MAX_M
    assert pooled[17] < 8 and pooled[18] < 8, "pooled front sectors should see the side walls"
    assert centre[1] == 15.0 and centre[2] == 15.0, "rays 49/50 should see the whole straight"
    f = F.build_frame({"lidar": scan, "velocity": 5.0, "steering": 0.0}, {}, [0, 0])
    c0 = F.LIDAR_RAYS_OUT + 4
    assert np.allclose(f[c0:c0 + 4], centre / 15) and F.FRAME_SIZE == 46 and F.OBS_SIZE == 138
    bad = scan.copy()
    bad[49], bad[50] = np.nan, np.inf
    assert np.all(np.isfinite(F.centre_features(bad))) and F.centre_features(bad).max() <= 1.0
    print(f"3b) straight 2.4 m wide: pooled front sectors say {pooled[17]:.1f} / {pooled[18]:.1f} m, "
          f"raw centre rays 48-51 say {' / '.join(f'{c:.1f}' for c in centre)} m -> the straight is visible; "
          f"in frame at [{c0}..{c0 + 3}], NaN/inf safe: OK")


def check_extremes():
    from agent_loader import create_dummy_obs, create_dummy_info
    obs, info = create_dummy_obs(), create_dummy_info()
    v = F.ObservationBuilder().reset(obs, info)
    assert v.shape == (F.OBS_SIZE,) and v.dtype == np.float32
    bad = dict(obs)
    bad["lidar"] = np.array([np.nan, np.inf, -5.0, 1e9] * 25, dtype=np.float32)
    bad["velocity"], bad["steering"] = 1e6, -9.0
    f = F.build_frame(bad, {"friction_current": 0.2}, [5.0, -5.0])
    assert np.all(np.isfinite(f)) and f.min() >= -1.0 and f.max() <= 1.0
    f2 = F.build_frame(obs, {}, [0, 0])  # info without friction -> treated as dry
    assert f2[F.LIDAR_RAYS_OUT + 2] == 1.0
    print(f"4) dummy obs -> shape {v.shape} {v.dtype}; NaN/inf/huge inputs stay finite in [-1, 1]: OK")


def check_frame_stack():
    st = F.FrameStack(size=3, frame_size=2)
    a, b, c, d = (np.full(2, x, np.float32) for x in (1, 2, 3, 4))
    assert st.reset(a).tolist() == [1, 1, 1, 1, 1, 1]          # filled with first frame, no zeros
    assert st.push(b).tolist() == [1, 1, 1, 1, 2, 2]
    assert st.push(c).tolist() == [1, 1, 2, 2, 3, 3]
    assert st.push(d).tolist() == [2, 2, 3, 3, 4, 4]           # oldest dropped, newest last
    print("5) FrameStack: reset fills all slots, push keeps the last 3, oldest first: OK")


def check_action_mapping():
    rows = [F.action_to_controls(a) for a in ([-1, -1], [0, 0], [1, 1], [9, -9], [-2 / 3, 0])]
    assert rows[0] == (-2.0, -F.STEER_MAX) and rows[2] == (10.0, F.STEER_MAX)
    assert rows[1] == (4.0, 0.0) and rows[3] == (10.0, -F.STEER_MAX)   # out-of-range clipped
    assert abs(rows[4][0]) < 1e-6                                      # -2/3 -> standing still
    assert all(type(x) is float for r in rows for x in r)              # pure Python floats
    print("6) action_to_controls: [-1,-1]->(-2 m/s reverse, full right)  [-2/3,0]->(0 m/s)  "
          "[0,0]->(4 m/s, straight)  [1,1]->(10 m/s, full left), clipped, pure floats: OK")


def check_progress_input():
    i = F.LIDAR_RAYS_OUT + 3                      # position of the progress number in a frame
    obs = {"agent_id": 2, "lidar": np.full(100, 5.0, np.float32), "velocity": 8.0, "steering": 0.0}
    deltas = {0: 0.002, 1: -0.002, 2: 0.001, 3: 0.0}
    f = F.build_frame(obs, {"progress_delta": deltas}, [0, 0])
    assert np.isclose(f[i], 0.001 * F.PROGRESS_SCALE), "must read OUR car (agent_id 2), not car 0"
    deltas[2] = -0.0015                           # driving the wrong way
    assert np.isclose(F.build_frame(obs, {"progress_delta": deltas}, [0, 0])[i], -0.0015 * F.PROGRESS_SCALE)
    deltas[2] = 0.5                               # absurd value -> clipped
    assert F.build_frame(obs, {"progress_delta": deltas}, [0, 0])[i] == 1.0
    assert F.build_frame(obs, {}, [0, 0])[i] == 0.0                       # missing -> 0
    assert F.build_frame(obs, {"progress_delta": {2: float("nan")}}, [0, 0])[i] == 0.0
    print(f"6b) progress input: reads car obs['agent_id'] (2 here, not 0), x{F.PROGRESS_SCALE:g}, "
          f"sign kept (wrong way < 0), clipped, missing/NaN -> 0: OK")


def check_real_sim():
    import weather
    import env_simulation as E
    weather.install()
    E.set_map("Monza")
    E.reset(num_cars=1, seed=0)
    sim = E._get_sim()
    builder = F.ObservationBuilder()
    v = builder.reset(E.get_obs(0), E.get_step_info())
    f0 = v[-F.FRAME_SIZE:] * F.LIDAR_MAX_M
    print("7) real simulator (Monza, start grid), distances in metres:")
    print(f"   ahead (sectors 17/18) = {f0[17]:.1f} / {f0[18]:.1f}   "
          f"right side (9) = {f0[9]:.1f}   left side (26) = {f0[26]:.1f}   behind (0/35) = {f0[0]:.1f} / {f0[35]:.1f}")
    assert min(f0[17], f0[18]) > max(f0[9], f0[26]), "on the grid, the track should be longest straight ahead"

    yaw0 = float(sim._sim.agents[0].state[4])
    lo, hi = np.full(F.OBS_SIZE, np.inf), np.full(F.OBS_SIZE, -np.inf)
    action = np.array([-0.6, 0.5], dtype=np.float32)        # slow, steering LEFT
    t0 = time.perf_counter()
    for _ in range(40):
        E.apply_action(0, *F.action_to_controls(action))
        E.simulation_step()
        v = builder.step(E.get_obs(0), E.get_step_info(), action)
        lo, hi = np.minimum(lo, v), np.maximum(hi, v)
    dt = (time.perf_counter() - t0) / 40
    yaw1 = float(sim._sim.agents[0].state[4])
    assert np.all(np.isfinite(v)) and lo.min() >= -1 and hi.max() <= 1
    assert yaw1 > yaw0, "positive steering should turn LEFT (yaw increases)"
    assert np.allclose(builder.prev_action, action)
    fr = F.FRAME_SIZE
    print(f"   obs shape {v.shape}, min {lo.min():+.3f}, max {hi.max():+.3f} -> finite, inside [-1, 1]: OK")
    print(f"   steering command +0.5 -> yaw {math.degrees(yaw0):.1f}° -> {math.degrees(yaw1):.1f}° "
          f"(turned left, so + = left): OK")
    print(f"   last frame: speed={v[-fr + 36]:.2f} steer={v[-fr + 37]:.2f} "
          f"friction={v[-fr + 38]:.2f} progress={v[-fr + 39]:+.2f} prev_action={v[-2:].round(2).tolist()}")

    # The first steps above included numba's one-time JIT compile: time warm steps instead.
    E.reset(num_cars=1)
    t0 = time.perf_counter()
    for _ in range(500):
        E.apply_action(0, 3.0, 0.0)
        E.simulation_step()
    dt = (time.perf_counter() - t0) / 500
    t0 = time.perf_counter()
    for _ in range(2000):
        builder.step(E.get_obs(0), E.get_step_info(), action)
    pre = (time.perf_counter() - t0) / 2000
    print(f"8) cost: preprocessing (incl. get_obs) {pre * 1e3:.3f} ms/step vs warm sim step "
          f"{dt * 1e3:.2f} ms/step -> features are not a bottleneck")


if __name__ == "__main__":
    check_imports()
    check_sectors()
    check_min_pooling()
    check_centre_rays()
    check_extremes()
    check_frame_stack()
    check_action_mapping()
    check_progress_input()
    check_real_sim()
    print("\nAll feature checks passed.")
