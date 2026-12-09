"""watch.py — let a trained model drive one race, save it as .npz and .mp4.

Example (from the repo root):
    docker compose run --rm train python training/watch.py \
        --checkpoint training/runs/<run>/final_model.zip --map Monza

The .npz has exactly the format of the school's sim_recorder.py, so the school's
viz_replay.py turns it into the video (and can replay it interactively too).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np

import sim_path
import env as R
import env_simulation as E
import features as F
import weather
from train import WEATHER_PRESETS

from stable_baselines3 import PPO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help=".zip saved by train.py")
    p.add_argument("--map", default="example", help=f"one of {R.ALL_MAPS}")
    p.add_argument("--weather", choices=WEATHER_PRESETS, default="dry")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=6000, help="stop after this many steps (300 s)")
    p.add_argument("--out", default=None, help="output .npz (default: next to the checkpoint, in videos/)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--no-telemetry", action="store_true", help="hide the overlay in the video")
    args = p.parse_args()

    if args.out is None:
        ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint))
        run_dir = os.path.dirname(ckpt_dir) if os.path.basename(ckpt_dir) == "checkpoints" else ckpt_dir
        stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        args.out = os.path.join(run_dir, "videos", f"{stem}_{args.map}_{args.weather}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    model = PPO.load(args.checkpoint, device="cpu")
    env = R.RacingEnv(maps=[args.map], weather_config=WEATHER_PRESETS[args.weather],
                      max_steps=args.max_steps)
    obs, info = env.reset(seed=args.seed, options={"map": args.map})
    sim = E._get_sim()

    rec = {k: [] for k in ("lidar", "velocity", "steering", "progress", "lap_count", "poses",
                           "actions", "status", "ranks", "friction", "max_prog", "compute_time")}
    while True:
        # deterministic=True: use the policy's best guess (the mean of its Gaussian),
        # without the random exploration noise used during training.
        action, _ = model.predict(obs, deterministic=True)
        speed_cmd, steer_cmd = F.action_to_controls(action)
        obs, reward, terminated, truncated, info = env.step(action)

        o, si = E.get_obs(0), E.get_step_info()
        st = sim._sim.agents[0].state
        rec["lidar"].append(o["lidar"][None])
        rec["velocity"].append([o["velocity"]])
        rec["steering"].append([o["steering"]])
        rec["progress"].append([o["progress"]])
        rec["lap_count"].append([o["lap_count"]])
        rec["poses"].append([[st[0], st[1], st[4]]])
        rec["actions"].append([[speed_cmd, steer_cmd]])
        rec["status"].append([si["agent_status"][0]])
        rec["ranks"].append([o["rank"]])
        rec["friction"].append(si["friction_current"])
        rec["max_prog"].append([si["max_progress"][0]])
        rec["compute_time"].append([0.0])
        if terminated or truncated:
            break

    dtypes = {"lap_count": np.int32, "status": np.int32, "ranks": np.int32}
    arrays = {k: np.asarray(v, dtype=dtypes.get(k, np.float32)) for k, v in rec.items()}
    np.savez_compressed(args.out, **arrays, sim_dt=np.float32(0.05), num_cars=np.int32(1),
                        map_name=np.str_(args.map), team_names=np.array(["PPO"], dtype="U10"))

    lap_times = si["lap_times"][0]
    secs = info["steps"] * 0.05
    print(f"\nTrack      : {args.map} (weather: {args.weather})")
    print(f"Ended      : {info['end_reason']} after {info['steps']} steps ({secs:.1f} s)")
    print(f"Laps       : {info['laps']}   lap times: {[round(t, 2) for t in lap_times]}")
    print(f"Distance   : {info['distance_m']:.1f} m   avg speed {info['distance_m'] / max(secs, 1e-6):.2f} m/s"
          f"   wall hits: {info['wall_hits']}")
    print(f"Return     : {info['episode_reward']:+.1f}   "
          + "  ".join(f"{k} {v:+.1f}" for k, v in info["reward_terms"].items()))
    print(f"Saved      : {args.out}")

    if not args.no_video:
        mp4 = os.path.splitext(args.out)[0] + ".mp4"
        cmd = [sys.executable, os.path.join(sim_path.SIM_DIR, "viz_replay.py"),
               "--npz", args.out, "--record", mp4]
        if args.no_telemetry:
            cmd.append("--no-telemetry")
        subprocess.run(cmd, check=True, cwd=sim_path.SIM_DIR)
        print(f"Video      : {mp4}")
    env.close()


if __name__ == "__main__":
    main()
