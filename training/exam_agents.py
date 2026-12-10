"""exam_agents.py — the exam for DELIVERED drivers: a folder with agent.py + model.onnx.

Unlike evaluate.py (which loads an SB3 checkpoint through env.py), this drives the
submission exactly like the tournament does:
  * the agent is loaded by the school's agent_loader (dry-run call included);
  * the race loop is sim_recorder.py's: step 0 idle, then predict(obs, info) from the
    previous step, 3 laps;
  * our random weather (weather.py, full tournament ranges) is installed in the simulator.
So any version can be examined, whatever its preprocessing (v1: 123 inputs and no reverse,
v2: 126 inputs and reverse), because each brings its own agent.py.

Fairness: race k on track t uses seed = base + 100*k + index(t), the same for every driver,
so every driver faces exactly the same weather timeline and LiDAR noise on every race.

The measurements use the same definitions as env.py (end reasons, wall hits, reversing,
reversing with a free road ahead, wrong-way events), so they compare directly.

Usage (train container, repo root):
    python training/exam_agents.py --driver v1=<folder> --driver v2=<folder> \
        --maps unseen --races 3 --csv-dir <dir>
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_path  # noqa: F401,E402
import env as R  # noqa: E402  (track lists, track lengths, measurement constants)
import evaluate  # noqa: E402  (print_table / summary: same report format as the SB3 exam)

LAPS = 3
MAX_STEPS = 6000            # 300 s: enough for 3 laps of Spa (554 m) at 5.5 m/s


def run_race(job: tuple) -> dict:
    """One race of one driver on one track. Runs in its own worker process."""
    driver, folder, track, seed, weather_name, uid = job
    import env_simulation as E
    import weather
    from agent_loader import validate_and_load_agent

    weather.install(evaluate.WEATHER_PRESETS[weather_name])
    weather.configure(evaluate.WEATHER_PRESETS[weather_name])
    _, agent = validate_and_load_agent(folder, team_name=driver, unique_id=uid)

    E.set_map(track, num_cars=1)
    weather.seed(seed)                      # after set_map (its hidden reset draws weather)
    E.reset(num_cars=1, seed=seed)
    length = R.track_length(track)

    prev_obs = prev_info = None
    distance = 0.0
    walls = reverse = reverse_free = wrong_steps = wrong_events = run = 0
    steps, end, laps = 0, "time_limit", 0
    for step_i in range(MAX_STEPS):
        if prev_obs is not None:            # sim_recorder: step 0 has no decision
            speed, steer = agent.predict(prev_obs, prev_info)
            if speed < 0.0:
                reverse += 1
                reverse_free += int(float(np.min(prev_obs["lidar"][R.FRONT_RAYS])) > R.FRONT_FREE_M)
            E.apply_action(0, speed, steer)
        E.simulation_step()
        info, obs = E.get_step_info(), E.get_obs(0)
        steps = step_i + 1
        status = int(info["agent_status"][0])
        metres = float(info["progress_delta"][0]) * length
        distance += metres
        walls += int(bool(info["collisions"]["wall"][0]))
        if status == 1 and metres < 0.0 and float(obs["velocity"]) > R.WRONG_WAY_MIN_SPEED:
            wrong_steps += 1
            run += 1
            wrong_events += int(run == R.WRONG_WAY_MIN_STEPS)
        else:
            run = 0
        laps = int(obs["lap_count"])
        if laps >= LAPS:
            end = "finished"
            break
        if status == 0:
            end = "stagnation" if info["stagnation"][0] else "off_track"
            break
        prev_obs, prev_info = obs, info

    secs = steps * 0.05
    return {
        "driver": driver, "track": track, "seed": seed, "weather": weather_name,
        "finished": end == "finished", "end_reason": end, "laps": laps,
        "distance_m": distance,
        "race_share": min(max(distance, 0.0) / (LAPS * length), 1.0),
        "time_s": secs, "avg_speed_mps": distance / max(secs, 1e-6),
        "wall_hits": walls,
        "reverse_share": reverse / max(steps, 1),
        "reverse_free_share": reverse_free / max(steps, 1),
        "wrong_way_steps": wrong_steps, "wrong_way_events": wrong_events,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--driver", action="append", required=True, help="name=folder (repeat)")
    p.add_argument("--maps", nargs="+", default=["unseen"], help="names or unseen/train/all")
    p.add_argument("--races", type=int, default=3)
    p.add_argument("--weather", choices=list(evaluate.WEATHER_PRESETS), default="full")
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--csv-dir", default=None)
    args = p.parse_args()

    groups = {"unseen": R.UNSEEN_MAPS, "train": R.TRAIN_MAPS, "all": R.ALL_MAPS}
    maps = [m for name in args.maps for m in groups.get(name, [name])]
    drivers = [d.split("=", 1) for d in args.driver]

    jobs, uid = [], 0
    for name, folder in drivers:
        for k in range(args.races):
            for i, track in enumerate(maps):
                jobs.append((name, folder, track, args.seed + 100 * k + i, args.weather, uid))
                uid += 1
    print(f"{len(jobs)} races: {len(drivers)} drivers x {len(maps)} tracks x {args.races} races, "
          f"weather {args.weather}, {args.workers} workers", flush=True)

    # One process per race (the simulator is a per-process singleton); fresh process per
    # task so no state (weather patch, agent module) leaks from one race to the next.
    with mp.get_context("forkserver").Pool(args.workers, maxtasksperchild=1) as pool:
        results = pool.map(run_race, jobs, chunksize=1)

    for name, _ in drivers:
        mine = sorted((r for r in results if r["driver"] == name), key=lambda r: (r["track"], r["seed"]))
        print(f"\n==================== {name} ====================")
        evaluate.print_table(mine)
        if args.csv_dir:
            os.makedirs(args.csv_dir, exist_ok=True)
            path = os.path.join(args.csv_dir, f"exam_{name}.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(mine[0]))
                w.writeheader()
                w.writerows(mine)
            print(f"written {path}")


if __name__ == "__main__":
    main()
