"""evaluate.py — the exam: drive tracks the car has never trained on.

Used two ways:
  * during training, by train.py (EvalCallback) on env.EVAL_MAPS every N steps;
  * after training, from the command line, on any set of tracks:

    # all 20 unseen tracks, 2 races each (different weather), full random weather
    docker compose run --rm train python training/evaluate.py \
        --checkpoint training/runs/<run>/best_model.zip --maps unseen --races 2

    # 6 tracks drawn at random among the unseen ones
    docker compose run --rm train python training/evaluate.py --checkpoint ... --random 6

Every race uses deterministic driving (the policy's best guess, no exploration
noise) and a fixed seed, so two models evaluated with the same seed face exactly
the same weather on the same tracks: a fair comparison.
"""

from __future__ import annotations

import argparse
import csv
import functools

import numpy as np

import sim_path  # noqa: F401
import env as R
import weather

FULL_WEATHER = weather.WeatherConfig()
# The 3 weather presets used everywhere (training curriculum, model selection, exam).
WEATHER_PRESETS = {
    "dry": weather.WeatherConfig.dry(),                                   # always dry, clean LiDAR
    "light": weather.WeatherConfig(start_dry=True, friction_range=(0.85, 1.0),
                                   noise_range=(0.001, 0.02)),            # a little rain
    "full": FULL_WEATHER,                                                 # tournament ranges
}
REQUIRED_LAPS = 3


def make_eval_vec(maps, weather_cfg=FULL_WEATHER):
    """One worker per track, each locked on its track (no map reloads between evals)."""
    from stable_baselines3.common.vec_env import SubprocVecEnv
    fns = [functools.partial(R.RacingEnv, maps=[m], weather_config=weather_cfg) for m in maps]
    return SubprocVecEnv(fns)


def run_races(model, vec, maps, seed: int) -> list[dict]:
    """Drive ONE race on every track in parallel; return one result dict per track."""
    vec.seed(seed)                       # worker i -> seed + i: fixed, reproducible weather
    obs = vec.reset()
    results: list[dict | None] = [None] * len(maps)
    while any(r is None for r in results):
        actions, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = vec.step(actions)
        for i, (done, info) in enumerate(zip(dones, infos)):
            if done and results[i] is None:   # first finish only (workers auto-reset after)
                results[i] = _summarize(maps[i], info)
    return results


def _summarize(track: str, info: dict) -> dict:
    secs = info["steps"] * 0.05
    return {
        "track": track,
        "finished": info["end_reason"] == "finished",
        "end_reason": info["end_reason"],
        "laps": info["laps"],
        "distance_m": info["distance_m"],
        "race_share": min(info["distance_m"] / (REQUIRED_LAPS * R.track_length(track)), 1.0),
        "time_s": secs,
        "avg_speed_mps": info["distance_m"] / max(secs, 1e-6),
        "wall_hits": info["wall_hits"],
        "return": info["episode_reward"],
        "reverse_share": info["reverse_share"],
        "reverse_free_share": info["reverse_free_share"],
        "wrong_way_events": info["wrong_way_events"],
    }


def summary(results: list[dict]) -> dict:
    return {
        "finish_rate": float(np.mean([r["finished"] for r in results])),
        "race_share": float(np.mean([r["race_share"] for r in results])),
        "avg_speed_mps": float(np.mean([r["avg_speed_mps"] for r in results])),
        "wall_hits": float(np.mean([r["wall_hits"] for r in results])),
        "stagnation_rate": float(np.mean([r["end_reason"] == "stagnation" for r in results])),
        "reverse_share": float(np.mean([r["reverse_share"] for r in results])),
        "reverse_free_share": float(np.mean([r["reverse_free_share"] for r in results])),
        "wrong_way_events": float(np.mean([r["wrong_way_events"] for r in results])),
    }


def print_table(results: list[dict]) -> None:
    print(f"{'track':14s} {'end':11s} {'laps':>4s} {'race %':>7s} {'time s':>7s} {'m/s':>5s} {'walls':>5s}"
          f" {'rev %':>6s} {'wrong-way':>9s}")
    for r in results:
        print(f"{r['track']:14s} {r['end_reason']:11s} {r['laps']:4d} {100 * r['race_share']:6.0f}% "
              f"{r['time_s']:7.1f} {r['avg_speed_mps']:5.2f} {r['wall_hits']:5d}"
              f" {100 * r['reverse_share']:5.1f}% {r['wrong_way_events']:9d}")
    print()
    groups = [("all tracks", results)]
    if any(r["track"] in R.EVAL_MAPS for r in results):
        # The model-selection tracks (env.EVAL_MAPS) are also unseen tracks. A model picked
        # for doing well on them is flattered there, so the FAIR score excludes them.
        groups += [(f"without the {len(R.EVAL_MAPS)} selection tracks (FAIR)",
                    [r for r in results if r["track"] not in R.EVAL_MAPS]),
                   ("selection tracks only", [r for r in results if r["track"] in R.EVAL_MAPS])]
    for name, group in groups:
        if group:
            print(f"[{name}: {len(group)} races]")
            _print_summary(group)


def _print_summary(results: list[dict]) -> None:
    s = summary(results)
    print(f"finished {100 * s['finish_rate']:.0f}% of races | average share of the race completed "
          f"{100 * s['race_share']:.0f}% | avg speed {s['avg_speed_mps']:.2f} m/s | "
          f"wall hits/race {s['wall_hits']:.1f} | stagnation DNFs {100 * s['stagnation_rate']:.0f}% | "
          f"reversing {100 * s['reverse_share']:.1f}% of the time "
          f"({100 * s['reverse_free_share']:.1f}% with a free road) | "
          f"wrong-way events/race {s['wrong_way_events']:.2f}")


def main():
    from stable_baselines3 import PPO
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--maps", nargs="+", default=["unseen"],
                   help="track names, or 'unseen' (20 never-trained tracks), 'train', 'all'")
    p.add_argument("--random", type=int, default=0, help="instead: N tracks drawn at random among the unseen ones")
    p.add_argument("--races", type=int, default=1, help="races per track (each with different weather)")
    p.add_argument("--weather", choices=list(WEATHER_PRESETS), default="full")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    groups = {"unseen": R.UNSEEN_MAPS, "train": R.TRAIN_MAPS, "all": R.ALL_MAPS}
    if args.random:
        maps = list(np.random.default_rng(args.seed).choice(R.UNSEEN_MAPS, args.random, replace=False))
    else:
        maps = [m for name in args.maps for m in groups.get(name, [name])]
    cfg = WEATHER_PRESETS[args.weather]

    model = PPO.load(args.checkpoint, device="cpu")
    vec = make_eval_vec(maps, cfg)
    results = []
    for k in range(args.races):
        results += run_races(model, vec, maps, seed=args.seed + 100 * k)
    vec.close()

    results.sort(key=lambda r: r["track"])
    print_table(results)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
        print(f"written {args.csv}")


if __name__ == "__main__":
    main()
