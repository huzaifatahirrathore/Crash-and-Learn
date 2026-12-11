"""analyse_failures.py — replay the failed races of an exam and explain each one.

For every DNF in an exam CSV (written by exam_agents.py), the race is replayed EXACTLY
(same driver folder, same seed -> same weather and LiDAR noise; the driver is
deterministic) while recording every step. The replay is checked against the CSV (same end
reason, same number of steps, same wall hits) before it is analysed.

Per failure it prints the last seconds, second by second:
  speed, speed command, steering command, friction, distance to the wall in front,
  angle between the car and the track direction (> 90 deg = facing backwards),
  local corner radius on the centerline, wall hits, reverse, wrong way.
and a one-line diagnosis: did it spin, hit the wall nose-first, use the reverse, drive the
wrong way, and where (corner radius, length of the straight before it).

Usage (train container, repo root):
    python training/analyse_failures.py --exam-csv training/runs/exam_v1_v2/exam_v2.csv \
        --driver training/runs/exam_v1_v2/v2 --fair-only
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_path  # noqa: F401,E402
import env as R  # noqa: E402
import evaluate  # noqa: E402
import track_stats as TS  # noqa: E402

LAPS = 3
MAX_STEPS = 6000           # same as exam_agents.py
TAIL_S = 14                # seconds shown before the end
SPIN_DEG = 120             # facing more than this away from the track direction = spun


def centerline(track: str):
    """Resampled centerline: points, unit tangents, corner radius, half width (every 0.25 m)."""
    data = np.loadtxt(TS._csv_path(track), delimiter=",", comments="#")
    xy, wr, wl = data[:, :2], data[:, 2], data[:, 3]
    loop = np.vstack([xy, xy[:1]])
    seg = np.hypot(*np.diff(loop, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_new = np.arange(0.0, s[-1], TS.STEP_M)
    pts = np.column_stack([np.interp(s_new, s, loop[:, 0]), np.interp(s_new, s, loop[:, 1])])
    half_w = np.interp(s_new, s[:-1], (wr + wl) / 2)
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    dtheta = np.angle(np.exp(1j * (np.roll(heading, -1) - heading)))
    win = max(1, int(round(TS.SMOOTH_M / TS.STEP_M)))
    pad = np.concatenate([dtheta[-win:], dtheta, dtheta[:win]])
    k = np.convolve(pad, np.ones(win) / win, mode="same")[win:-win] / TS.STEP_M
    radius = 1.0 / np.maximum(np.abs(k), 1e-9)
    return pts, heading, radius, half_w


def replay(job):
    folder, track, seed, weather_name = job
    import env_simulation as E
    import weather
    from agent_loader import validate_and_load_agent

    weather.install(evaluate.WEATHER_PRESETS[weather_name])
    weather.configure(evaluate.WEATHER_PRESETS[weather_name])
    _, agent = validate_and_load_agent(folder, team_name="replay", unique_id=0)
    E.set_map(track, num_cars=1)
    weather.seed(seed)
    E.reset(num_cars=1, seed=seed)
    sim = E._get_sim()
    length = R.track_length(track)

    rows, prev_obs, prev_info = [], None, None
    end, walls = "time_limit", 0
    for step_i in range(MAX_STEPS):
        cmd = (np.nan, np.nan)
        front = np.nan
        if prev_obs is not None:
            cmd = agent.predict(prev_obs, prev_info)
            front = float(np.min(prev_obs["lidar"][R.FRONT_RAYS]))
            E.apply_action(0, *cmd)
        E.simulation_step()
        info, obs = E.get_step_info(), E.get_obs(0)
        st = sim._sim.agents[0].state
        status = int(info["agent_status"][0])
        walls += int(bool(info["collisions"]["wall"][0]))
        rows.append((step_i + 1, float(obs["velocity"]), cmd[0], cmd[1], float(info["friction_current"]),
                     front, float(np.min(obs["lidar"])), float(st[0]), float(st[1]), float(st[4]),
                     float(info["progress_delta"][0]) * length, int(bool(info["collisions"]["wall"][0]))))
        if int(obs["lap_count"]) >= LAPS:
            end = "finished"
            break
        if status == 0:
            end = "stagnation" if info["stagnation"][0] else "off_track"
            break
        prev_obs, prev_info = obs, info
    cols = ("step", "v", "cmd_v", "cmd_steer", "friction", "front", "min_lidar", "x", "y", "yaw",
            "metres", "wall")
    trace = {c: np.array([r[i] for r in rows], dtype=float) for i, c in enumerate(cols)}
    return {"track": track, "seed": seed, "end": end, "steps": len(rows), "walls": walls, "trace": trace}


def describe(res, csv_row):
    t = res["trace"]
    pts, heading, radius, half_w = centerline(res["track"])
    # nearest centerline sample for every step (still on the map; after a DNF the car is moved away)
    xy = np.column_stack([t["x"], t["y"]])
    on_map = np.abs(xy[:, 0]) < 5000
    idx = np.array([int(np.argmin(np.sum((pts - p) ** 2, axis=1))) if ok else -1
                    for p, ok in zip(xy, on_map)])
    # The track direction is the direction progress increases: flip the tangent if needed
    sign = 1.0 if np.cos(t["yaw"][5] - heading[idx[5]]) > 0 else -1.0
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (t["yaw"] - heading[idx] - (sign < 0) * np.pi)))))
    ang[~on_map] = np.nan
    rad = np.where(on_map, radius[np.clip(idx, 0, None)], np.nan)
    wrong = (t["metres"] < 0) & (t["v"] > R.WRONG_WAY_MIN_SPEED)

    n = len(t["v"])
    last = np.where(on_map)[0][-1]
    tail = slice(max(0, last - TAIL_S * 20), last + 1)
    lines = [f"--- {res['track']} seed {res['seed']}: {res['end']} after {n * 0.05:.1f} s, "
             f"{res['walls']} wall hits (exam CSV: {csv_row['end_reason']}, {float(csv_row['time_s']):.1f} s, "
             f"{csv_row['wall_hits']} walls) ---"]
    lines.append("   t-s   speed  cmd_v  steer  frict  front  angle  R_here  walls  rev  wrong")
    for k in range(tail.start, tail.stop, 20):
        j = slice(k, min(k + 20, tail.stop))
        lines.append(f"  {(last - k) * 0.05:5.1f}  {t['v'][k]:5.1f}  {t['cmd_v'][k]:5.1f}  {t['cmd_steer'][k]:+5.2f}"
                     f"  {t['friction'][k]:5.2f}  {t['front'][k]:5.2f}  {ang[k]:5.0f}°  {min(rad[k], 99):6.1f}"
                     f"  {int(t['wall'][j].sum()):5d}  {int((t['cmd_v'][j] < 0).sum()):3d}  {int(wrong[j].sum()):5d}")

    # ---- automatic summary of the final incident ----
    # incident start: first step of the last 12 s where the car faces > 90 deg away,
    # hits a wall, or its speed drops below 1 m/s
    w0 = max(0, last - 240)
    bad = (ang[w0:last + 1] > 90) | (t["wall"][w0:last + 1] > 0) | (t["v"][w0:last + 1] < 1.0)
    k0 = w0 + int(np.argmax(bad)) if bad.any() else last
    before = slice(max(0, k0 - 40), k0)                       # the 2 s before the incident
    spun = bool(np.nanmax(ang[k0:last + 1]) > SPIN_DEG) if last >= k0 else False
    spin_speed = float(np.max(t["v"][before])) if k0 > 0 else 0.0
    # straight length before the incident: step back out of the corner (up to 2 s), then add
    # up the distance driven on the centerline with R > 10 m before it
    j = k0
    while j > max(0, k0 - 40) and rad[j] <= 10:
        j -= 1
    dist = 0.0
    while j > 0 and rad[j] > 10 and dist < 300:
        dist += max(t["metres"][j], 0.0)
        j -= 1
    r_ahead = float(np.nanmin(rad[k0:min(k0 + 40, last + 1)])) if last >= k0 else np.nan
    tail_all = slice(max(0, last - 200), last + 1)               # last 10 s
    summary = {
        "track": res["track"], "seed": res["seed"], "end": res["end"],
        "t_end_s": n * 0.05,
        "friction_incident": float(t["friction"][k0]),
        "friction_min_last10": float(np.nanmin(t["friction"][tail_all])),
        "speed_before": spin_speed,
        "corner_R_m": r_ahead,
        "straight_before_m": dist,
        "spun": spun,
        "max_angle_last10": float(np.nanmax(ang[tail_all])),
        "reverse_steps_last10": int((t["cmd_v"][tail_all] < 0).sum()),
        "wrong_way_steps_last10": int(wrong[tail_all].sum()),
        "walls_last10": int(t["wall"][tail_all].sum()),
        "front_at_end": float(t["front"][last]),
        "speed_last2s": float(np.mean(np.abs(t["v"][max(0, last - 40):last + 1]))),
        "track_pos_pct": float(100 * idx[k0] / len(pts)),
    }
    lines.append("   => " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                     for k, v in summary.items() if k not in ("track", "seed")))
    return "\n".join(lines), summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exam-csv", required=True)
    p.add_argument("--driver", required=True, help="the delivered folder that produced the CSV")
    p.add_argument("--fair-only", action="store_true", help="skip the model-selection tracks")
    p.add_argument("--summary-csv", default=None)
    args = p.parse_args()

    rows = [r for r in csv.DictReader(open(args.exam_csv)) if r["finished"] != "True"]
    if args.fair_only:
        rows = [r for r in rows if r["track"] not in R.EVAL_MAPS]
    jobs = [(args.driver, r["track"], int(r["seed"]), r.get("weather", "full")) for r in rows]
    with mp.get_context("forkserver").Pool(8, maxtasksperchild=1) as pool:
        results = pool.map(replay, jobs, chunksize=1)

    summaries = []
    for res, row in zip(results, rows):
        same = (res["end"] == row["end_reason"] and abs(res["steps"] * 0.05 - float(row["time_s"])) < 1e-6
                and res["walls"] == int(row["wall_hits"]))
        assert same, f"replay differs from the exam for {row['track']} {row['seed']}: {res['end']} " \
                     f"{res['steps']} {res['walls']} vs {row['end_reason']} {row['time_s']} {row['wall_hits']}"
        text, summary = describe(res, row)
        print(text + "\n")
        summaries.append(summary)
    print(f"All {len(results)} replays are identical to the exam races.")
    if args.summary_csv:
        with open(args.summary_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0]))
            w.writeheader()
            w.writerows(summaries)
        print(f"written {args.summary_csv}")


if __name__ == "__main__":
    main()
