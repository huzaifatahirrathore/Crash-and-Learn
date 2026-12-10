# Crash & Learn — project notes

Epitech RL project: train a car (F1TENTH-based simulator) to race, export it to ONNX, deliver
`submission/driver1..4/` (Part 1) and `submission/champion/` (Part 3). The defense matters more than the
race result: every choice must be explainable.

## Working with the user
- The user is a beginner. Do **one step at a time**, explain each file and choice in simple words, show
  results, and wait for an OK before the next step.
- Reports go in `docs/`. Write them for the graders.
- Never run git commit, git tag or git push. Only suggest commit messages; the user commits.

## Layout
```
simulation/   school files — NEVER modify (tournament runs its own copy)
training/     our code (runs in the "train" container, repo mounted at /repo)
submission/   delivery: driver1..4/{agent.py, model.onnx[, model.onnx.data]}, later champion/
docs/         reports (part1_*.md; training/why PPO: part1_training.md) + track_stats.csv
```

## Hard rules
- `agent.py` may import only `os`, `numpy`, `onnxruntime` (`verify_submission.py` rejects anything else,
  even a local module). The preprocessing in `training/features.py` is pure numpy and must be copied
  **verbatim** into `agent.py`.
- ONNX: opset ≤ 17, float32 in/out, one input, one output, no GRU/LSTM. Export inside the Docker image.
- Never change the pinned torch / onnx / onnxruntime / numpy versions (`training/Dockerfile` installs
  gymnasium + SB3 under a constraints file and checks the versions afterwards).
- `env_simulation` is a global singleton: **one RacingEnv per process**. Parallelism = `SubprocVecEnv`.
- Weather is added by monkey-patching (`training/weather.py`), installed in `RacingEnv.__init__` so it
  runs in every worker. Friction ∈ [0.7, 1.0] (replaces engine `mu`), LiDAR noise ∈ [0.001, 0.1].

## Tracks (instructor's guidance: train on 4, test on unseen)
- Train: **Montreal** (narrowest, 1.44 m), **Monza** (long and fast), **YasMarina** (most tight corners),
  **MoscowRaceway** (short, twistiest real circuit). 2 clockwise + 2 anticlockwise.
- Evaluated during training (never trained on): BrandsHatch, IMS, Spa, Oschersleben.
- Final exam: the 20 tracks not used for training (`evaluate.py --maps unseen` or `--random N`).
- Rationale and measurements: `docs/part1_track_selection.md`, `training/track_stats.py`.
  Defined in `training/env.py` (`TRAIN_MAPS`, `EVAL_MAPS`, `UNSEEN_MAPS`).

## Commands (from the repo root)
```bash
docker compose build train                                   # training image (needs crashlearn-sim:base)
docker compose run --rm train python training/test_env.py    # env checks (gymnasium + SB3 checkers)
docker compose run --rm train python training/check_weather.py
docker compose run --rm train python training/check_features.py
docker compose run --rm train python training/train.py --timesteps 5000000 --run-name ppo4
docker compose run --rm train python training/evaluate.py --checkpoint training/runs/<run>/best_model.zip --maps unseen
docker compose run --rm train python training/watch.py --checkpoint <zip> --map Spa   # .npz + .mp4
docker compose run --rm train python training/export_onnx.py --checkpoint <zip> --out submission/driver1
docker compose run --rm train python training/check_agent.py --submission submission/driver1   # agent.py == features.py
docker compose up -d tensorboard                             # http://localhost:6006
docker compose run --rm train python simulation/verify_submission.py --submission submission/ --grandprix
```

## Pitfalls already solved (do not reintroduce)
- `set_map()` runs a hidden `reset()` that draws weather: seed the weather **after** loading the track,
  and with a seed, draw the track from **all** training tracks (gymnasium's determinism check catches it).
- `simulation/` on `sys.path` makes `simulation/gym/` look like a `gym` package; `sim_path.py` marks
  `gym` as absent, otherwise SB3 crashes when saving.
- Track loading (~0.5 s) stalls all lockstep workers: workers stay 50k steps per track
  (`steps_per_map`), and worker *i* starts on `TRAIN_MAPS[i % 4]` so every track is always covered.
- Torch: 1 thread during rollouts, 4 during PPO updates (`TorchThreadsCallback`).
- Numba compile cache is kept in `training/.numba_cache/` (git-ignored).
- After a DNF or finish, the simulator teleports the car to (10000, 10000): end the episode on that step.
- `agent.py` is never reset by the tournament: it starts a new race when `info["step_count"]` is 0/1 or goes back
  (agent_loader's dry-run call is at step 0, sim_recorder's first real call at step 1).
- After editing `features.py`, re-copy it into every `agent.py` (between the BEGIN/END markers); `check_agent.py` fails otherwise.
- Off-track margin in the code is 1.0 m (`_OFFTRACK_MARGIN_M`), not the 0.5 m written in INSTRUCTIONS.
