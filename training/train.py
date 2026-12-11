"""train.py — teach the car to drive with PPO (stable-baselines3).

Examples (from the repo root):
    # Default: the 4 training tracks (env.TRAIN_MAPS), random weather, evaluated on
    # 4 never-seen tracks (env.EVAL_MAPS) every 100k steps
    docker compose run --rm train python training/train.py --timesteps 5000000 --run-name ppo4

    # Part A smoke test: 2 easy tracks, dry, ~15 min
    docker compose run --rm train python training/train.py --maps example BrandsHatch \
        --weather dry --timesteps 1200000 --eval-every 0 --run-name partA

    # driver1 v2: 10M steps, weather curriculum, model chosen on 12 races (4 tracks x 3 weathers)
    docker compose run --rm train python training/train.py --timesteps 10000000 \
        --weather curriculum --run-name v2

    # Continue a run from a checkpoint
    docker compose run --rm train python training/train.py --resume training/runs/<run>/checkpoints/ppo_1000000_steps.zip

Outputs, in training/runs/<run-name>_<date>/ (git-ignored):
    config.json         every setting of this run (for the report and to reproduce it)
    tb/                 TensorBoard curves
    checkpoints/        model snapshots every --checkpoint-every steps
    final_model.zip     model at the end
    best_model.zip      model with the best score on the never-seen evaluation tracks
                        (4 tracks x 3 weathers = 12 races per evaluation)
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from collections import Counter

import sim_path  # noqa: F401
import env as R
import evaluate
import features as F

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")

WEATHER_PRESETS = evaluate.WEATHER_PRESETS   # dry / light / full (one definition, in evaluate.py)

# Weather curriculum (--weather curriculum): (from this many steps, preset).
# First learn to drive at all on a dry track, then cope with a little rain, then spend
# most of the training (7M of 10M steps) in the real tournament conditions.
CURRICULUM = ((0, "dry"), (1_000_000, "light"), (3_000_000, "full"))

# Model selection: every evaluation drives each eval track once per weather below.
# 4 tracks x 3 = 12 races (v1 used 4 races, and its "best" model was a lucky pick).
# Each weather has its own fixed seed, so every evaluation faces the same 12 races.
EVAL_WEATHERS = (("dry", 1000), ("light", 1100), ("full", 1200))

# ---------------------------------------------------------------------------
# PPO settings (explained in docs; kept here in one place)
# ---------------------------------------------------------------------------
PPO_KWARGS = dict(
    learning_rate=3e-4,   # size of each learning step (standard Adam value for PPO)
    n_steps=1024,         # steps collected PER WORKER before each update (x8 workers = 8192)
    batch_size=512,       # samples per gradient step
    n_epochs=10,          # passes over each batch of experience
    gamma=0.99,           # discount: rewards ~100 steps (5 s) ahead still count
    gae_lambda=0.95,      # bias/variance trade-off of the advantage estimate
    clip_range=0.2,       # PPO's "don't change the policy too much at once" limit
    ent_coef=0.0,         # no extra exploration bonus (exploration comes from the Gaussian noise)
    vf_coef=0.5,
    max_grad_norm=0.5,
)
POLICY_KWARGS = dict(
    net_arch=dict(pi=[256, 256], vf=[256, 256]),  # 2 hidden layers of 256 for actor and critic
    log_std_init=-0.5,                            # initial action noise std = 0.6 (default 1.0 is very wild)
)


# ---------------------------------------------------------------------------
# TensorBoard: our own episode statistics
# ---------------------------------------------------------------------------
class EpisodeStatsCallback(BaseCallback):
    """At the end of every episode, send its stats to TensorBoard.

    Values are averaged over all episodes that ended during one PPO update
    (record_mean), then written once per update.
    """

    END_REASONS = ("off_track", "stagnation", "finished", "time_limit")

    def __init__(self):
        super().__init__()
        self.maps_seen = Counter()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            log = self.logger.record_mean
            log("episode/return", info["episode_reward"])
            log("episode/laps", info["laps"])
            log("episode/distance_m", info["distance_m"])
            log("episode/length_steps", info["steps"])
            log("episode/wall_hits", info["wall_hits"])
            log("episode/avg_speed_mps", info["distance_m"] / max(info["steps"] * 0.05, 1e-6))
            for reason in self.END_REASONS:                # fraction of episodes ending this way
                log(f"end_reason/{reason}", float(info["end_reason"] == reason))
            for term, value in info["reward_terms"].items():
                log(f"reward_terms/{term}", value)
            # v2: is the reverse used only when stuck? does it drive the wrong way?
            log("behaviour/reverse_share", info["reverse_share"])            # share of steps reversing
            log("behaviour/reverse_free_share", info["reverse_free_share"])  # ... with a free road ahead
            log("behaviour/wrong_way_events", info["wrong_way_events"])      # per episode
            self.maps_seen[info["map"]] += 1
        return True


class TorchThreadsCallback(BaseCallback):
    """Use 1 CPU thread while driving, several while learning.

    While collecting experience, the network runs on a tiny batch (one row per
    worker) and the CPU cores are busy simulating: extra torch threads only add
    waiting. During the PPO update the workers are idle, and 4 threads was the
    fastest setting we measured (1.1 s per update, vs 1.6 s with 8 and 2.1 s with 1).
    """

    def __init__(self, learn_threads: int = 4):
        super().__init__()
        self.learn_threads = learn_threads

    def _on_rollout_start(self) -> None:
        torch.set_num_threads(1)

    def _on_rollout_end(self) -> None:
        torch.set_num_threads(self.learn_threads)

    def _on_step(self) -> bool:
        return True


class CurriculumCallback(BaseCallback):
    """Switch the weather preset of every worker at the CURRICULUM step counts.

    The new weather applies from each worker's next race (reset). On --resume, the
    stage matching the current step count is applied at the start.
    """

    def __init__(self, schedule=CURRICULUM):
        super().__init__()
        self.schedule, self.stage = schedule, None

    def _stage_for(self, steps: int) -> int:
        return max(i for i, (start, _) in enumerate(self.schedule) if steps >= start)

    def _apply(self) -> None:
        stage = self._stage_for(self.num_timesteps)
        if stage != self.stage:
            self.stage = stage
            name = self.schedule[stage][1]
            self.training_env.env_method("set_weather", WEATHER_PRESETS[name])
            print(f"[curriculum @ {self.num_timesteps:,}] weather -> {name}", flush=True)

    def _on_training_start(self) -> None:
        self._apply()

    def _on_step(self) -> bool:
        self._apply()
        self.logger.record("weather/curriculum_stage", self.stage)
        return True


class EvalOnUnseenCallback(BaseCallback):
    """Every `eval_every` steps: one race per (never-seen track, weather) = 12 races.

    Same tracks + same seeds every time -> same weather every time, so the curves
    eval/* measure the POLICY getting better (or worse), not luck.
    Keeps best_model.zip = the model that completed the largest share of the 12 races
    (ties broken by average speed).
    """

    def __init__(self, maps, eval_every: int, run_dir: str, weathers=EVAL_WEATHERS):
        super().__init__()
        self.maps, self.weathers = list(maps), weathers
        self.eval_every, self.run_dir = eval_every, run_dir
        self.last_eval, self.best = 0, (-1.0, -1.0)
        self.vec = None

    def _on_training_start(self) -> None:
        self.vec = evaluate.make_eval_vec(self.maps, WEATHER_PRESETS["full"])
        self.last_eval = self.num_timesteps

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.last_eval = self.num_timesteps
            self._evaluate()
        return True

    def _evaluate(self) -> None:
        t0 = time.time()
        results = []
        for name, seed in self.weathers:
            self.vec.env_method("set_weather", WEATHER_PRESETS[name])   # applies at the next reset
            batch = evaluate.run_races(self.model, self.vec, self.maps, seed)
            self.logger.record(f"eval_weather/{name}_race_share", evaluate.summary(batch)["race_share"])
            results += batch
        for track in self.maps:
            mine = [r for r in results if r["track"] == track]
            self.logger.record(f"eval_track/{track}_race_share", evaluate.summary(mine)["race_share"])
        s = evaluate.summary(results)
        for k, v in s.items():
            self.logger.record(f"eval/{k}", v)
        score = (s["race_share"], s["avg_speed_mps"])
        tag = ""
        if score > self.best:
            self.best = score
            self.model.save(os.path.join(self.run_dir, "best_model.zip"))
            tag = "  -> new best_model.zip"
        print(f"[eval @ {self.num_timesteps:,}] {len(results)} races on unseen tracks: "
              f"finished {100 * s['finish_rate']:.0f}%, race completed {100 * s['race_share']:.0f}%, "
              f"{s['avg_speed_mps']:.2f} m/s, walls/race {s['wall_hits']:.1f}, "
              f"reverse {100 * s['reverse_share']:.1f}%, wrong-way events {s['wrong_way_events']:.2f}"
              f"  ({time.time() - t0:.0f}s){tag}", flush=True)

    def _on_training_end(self) -> None:
        if self.vec is not None:
            self.vec.close()


def _vecnormalize_path(checkpoint: str) -> str | None:
    """Reward-normalization stats saved next to a checkpoint, if any."""
    d, name = os.path.split(checkpoint)
    if name == "final_model.zip":
        cand = os.path.join(d, "final_vecnormalize.pkl")
    else:  # ppo_<N>_steps.zip -> ppo_vecnormalize_<N>_steps.pkl
        cand = os.path.join(d, name.replace("ppo_", "ppo_vecnormalize_", 1).replace(".zip", ".pkl"))
    return cand if os.path.exists(cand) else None


def make_vec_env(maps, weather_cfg, n_envs, seed, steps_per_map):
    # functools.partial (not a lambda) so the recipe can be sent to worker processes.
    # Worker i starts on track i mod len(maps): with 8 workers and 4 tracks, 2 workers
    # per track from the first step (a random start can leave a track out entirely).
    fns = [functools.partial(R.RacingEnv, maps=maps, weather_config=weather_cfg,
                             steps_per_map=steps_per_map, first_map=maps[i % len(maps)])
           for i in range(n_envs)]
    vec = SubprocVecEnv(fns)                                  # one process (= one simulator) per env
    vec.seed(seed)                                            # worker i gets seed + i
    vec = VecMonitor(vec)                                     # standard SB3 episode stats (rollout/ep_rew_mean)
    # Normalize the REWARD only, inside training. Observations are already scaled by
    # features.py; normalizing them here would add statistics that agent.py would have
    # to reproduce exactly at tournament time.
    vec = VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=PPO_KWARGS["gamma"])
    return vec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", nargs="+", default=list(R.TRAIN_MAPS), help="training tracks")
    p.add_argument("--weather", choices=list(WEATHER_PRESETS) + ["curriculum"], default="full",
                   help="random weather during training (default: full tournament ranges; "
                        "'curriculum' = dry -> light -> full, see CURRICULUM)")
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-envs", type=int, default=os.cpu_count(), help="parallel workers (default: 1 per CPU core)")
    p.add_argument("--checkpoint-every", type=int, default=250_000, help="env steps between checkpoints")
    p.add_argument("--steps-per-map", type=int, default=50_000,
                   help="env steps a worker drives on one track before switching (track loading is slow)")
    p.add_argument("--eval-maps", nargs="+", default=list(R.EVAL_MAPS), help="never-seen tracks for evaluation")
    p.add_argument("--eval-every", type=int, default=250_000,
                   help="env steps between evaluations of 12 races (0 = off; v1 used 100k x 4 races)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="ppo")
    p.add_argument("--resume", default=None, help="checkpoint .zip to continue from")
    args = p.parse_args()

    bad = [m for m in args.maps if m not in R.ALL_MAPS]
    assert not bad, f"unknown maps {bad}; available: {R.ALL_MAPS}"
    leak = sorted(set(args.maps) & set(args.eval_maps))
    assert not leak, f"evaluation tracks must never be trained on: {leak}"

    run_dir = os.path.join(RUNS_DIR, f"{args.run_name}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    curriculum = args.weather == "curriculum"
    weather_cfg = WEATHER_PRESETS[CURRICULUM[0][1] if curriculum else args.weather]

    config = {"args": vars(args), "ppo": PPO_KWARGS, "policy": POLICY_KWARGS,
              "reward_weights": R.REWARD_WEIGHTS, "weather": vars(weather_cfg),
              "curriculum": CURRICULUM if curriculum else None,
              "eval_weathers": EVAL_WEATHERS,
              "features": {"obs_size": F.OBS_SIZE, "speed_min_cmd": F.SPEED_MIN_CMD,
                           "progress_scale": F.PROGRESS_SCALE,
                           "centre_rays": F.CENTRE_RAYS},
              "max_episode_steps": R.MAX_EPISODE_STEPS}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)

    vec = make_vec_env(args.maps, weather_cfg, args.n_envs, args.seed, args.steps_per_map)

    if args.resume:
        stats_path = _vecnormalize_path(args.resume)
        if stats_path:  # keep the same reward scale as before the pause
            vec = VecNormalize.load(stats_path, vec.venv)
        model = PPO.load(args.resume, env=vec, device="cpu", tensorboard_log=os.path.join(run_dir, "tb"))
        print(f"Resumed from {args.resume}")
    else:
        model = PPO("MlpPolicy", vec, policy_kwargs=POLICY_KWARGS, seed=args.seed, device="cpu",
                    tensorboard_log=os.path.join(run_dir, "tb"), verbose=1, **PPO_KWARGS)

    stats = EpisodeStatsCallback()
    threads = TorchThreadsCallback()
    callbacks = [stats, threads]
    if curriculum:
        callbacks.append(CurriculumCallback())
    if args.eval_every > 0:
        callbacks.append(EvalOnUnseenCallback(args.eval_maps, args.eval_every, run_dir))
    checkpoints = CheckpointCallback(
        save_freq=max(args.checkpoint_every // args.n_envs, 1),   # counted in vec steps
        save_path=os.path.join(run_dir, "checkpoints"), name_prefix="ppo",
        save_vecnormalize=True)

    print(f"Run dir : {run_dir}")
    print(f"Tracks  : {args.maps}")
    print(f"Eval on : {args.eval_maps if args.eval_every > 0 else 'off'} (never trained on)")
    print(f"Weather : {args.weather}   Workers: {args.n_envs}   Steps: {args.timesteps:,}")
    t0 = time.time()
    try:
        model.learn(total_timesteps=args.timesteps, callback=CallbackList(callbacks + [checkpoints]),
                    tb_log_name="ppo", reset_num_timesteps=args.resume is None, progress_bar=False)
    finally:
        model.save(os.path.join(run_dir, "final_model.zip"))
        vec.save(os.path.join(run_dir, "final_vecnormalize.pkl"))
        vec.close()
        mins = (time.time() - t0) / 60
        print(f"\nSaved {run_dir}/final_model.zip after {mins:.1f} min "
              f"({model.num_timesteps:,} steps, {model.num_timesteps / max(mins * 60, 1):,.0f} steps/s)")
        print(f"Episodes per track: {dict(stats.maps_seen)}")


if __name__ == "__main__":
    main()
