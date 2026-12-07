# Part 1 — Training setup and weather (domain randomization)

This document covers the first two building blocks of our training pipeline:

1. the **training environment** (Docker image and repository layout), and
2. the **weather model** used during training (friction and LiDAR noise changing during each episode).

The observation, action, reward and termination design is covered separately in
`part1_env_design.md`.

---

## 1. Training setup

### 1.1 Goal and constraint

The school provides a Docker image (`crashlearn-sim:base`) containing the simulator and a pinned
ONNX toolchain: `torch 2.13.0+cpu`, `onnx 1.22.0`, `onnxruntime 1.29.0`, `numpy 2.4.6`.
The tournament loads every submission with exactly these versions. A model exported with a different
`onnx` version can fail to load (`Unsupported model IR version`), even when its opset is valid.

The image deliberately ships no training framework. We needed to add one **without changing any pinned
version**.

### 1.2 Training image (`training/Dockerfile`)

We extend the school image instead of building a new one:

| Step | What it does | Why |
|---|---|---|
| `FROM crashlearn-sim:base` | Starts from the school image | The simulator and ONNX toolchain are identical to the tournament's |
| Freeze pinned versions to a constraints file | Records `numpy`, `numba`, `scipy`, `torch`, `onnx`, `onnxscript`, `onnxruntime` | Snapshot of what must not change |
| `pip install -c <constraints> gymnasium==1.4.0 stable-baselines3==2.9.2` | Adds the training stack under those constraints | If a dependency ever required another torch/numpy/onnx version, the build **fails** instead of silently upgrading |
| Compare versions before and after (`diff`) | Second safety check | Build output: `OK: pinned versions untouched` |

Training libraries are pinned to exact versions so the image is reproducible over time.

- **gymnasium** provides the standard environment interface (`reset`, `step`, observation/action spaces).
- **stable-baselines3** provides tested implementations of RL algorithms (PPO, SAC, …).

Neither is used by `agent.py`, which may only import `os`, `numpy` and `onnxruntime`.

### 1.3 Repository layout and `docker-compose.yml`

```
Crash-and-learn/
├── simulation/      school files, kept identical to the original
├── training/        our code (Dockerfile, sim_path.py, weather.py, env.py, train.py, ...)
├── submission/      delivery: driver1/ .. driver4/ (later champion/)
└── docs/            reports
```

The school's compose file only mounts `simulation/`. We added a root `docker-compose.yml` with a
`train` service that:

- **mounts the whole repository at `/repo`**, so `training/` can import `simulation/` and the school tools
  can read `submission/`;
- **runs as the host user** (`UID:GID`), so generated files (models, logs) are not owned by root;
- sets a writable `HOME` and `NUMBA_CACHE_DIR`, needed when running as a non-root user.

The school tools work unchanged from this container, because they locate the simulator and the maps
relative to their own file:

```bash
docker compose run --rm train python simulation/verify_submission.py --submission submission/driver1/
docker compose run --rm train python simulation/sim_recorder.py --submission submission/driver1/ --map Monza --laps 3
```

We checked both commands with a test agent: verification passed and a race was recorded.

`training/sim_path.py` adds `simulation/` and `simulation/gym/` to Python's import path. It computes
them from its own location, so it works from any working directory.

---

## 2. Weather model

### 2.1 What the subject requires

| Parameter | Range | Meaning |
|---|---|---|
| `friction` | [0.7, 1.0] | 1.0 = dry track, 0.7 = heavy rain (the car slides in corners) |
| `lidar_noise` | [0.001, 0.1] | relative noise on each ray, resampled every step (at 0.1, a wall at 10 m reads 9–11 m) |

In the tournament, both parameters change **during the race**, together or independently, at moments
and for durations that are not announced. The agent can read the current friction
(`info["friction_current"]`) but **not** the noise level.

The simulator leaves both as stubs: friction is fixed at 1.0 and noise at 0.001 for the whole run.
A policy trained only in these conditions would never have experienced rain.

### 2.2 How the simulator handles weather (analysis)

We read `env_simulation.py` before changing anything:

- **Friction exists in two places.** `_Sim._friction` is what `get_step_info()` reports as
  `friction_current`. The physics engine uses its own parameter `mu`, read at every physics sub-step and
  changed through `Simulator.update_params(params, agent_idx=-1)`. Changing only `_friction` would change
  the reported value but not the car's grip.
- **The friction stub never applies anything.** `_update_friction()` builds a parameter dict but never
  sends it to the engine.
- **LiDAR noise is multiplicative.** `_update_lidar_noise()` draws one value per ray in
  `[-level, +level]` into `_last_scan_noise`. `get_obs()` then returns `raw * (1 + noise)`, clipped to
  [0.1, 15] m. The stub keeps `level` fixed at 0.001.
- **Both stubs run once per decision step** (20 Hz), called from `simulation_step()`.

### 2.3 Implementation without modifying the school's file (`training/weather.py`)

The `simulation/` folder must stay identical to the original. We therefore **monkey-patch** the
simulator class at runtime: when the training process starts, `weather.install()` replaces
`_Sim._update_friction` and `_Sim._update_lidar_noise` with our versions and wraps `_Sim.reset`. The
file on disk is unchanged. Only the copy loaded in memory by our training process behaves differently.

On tournament day this code is not used: the organisers run their own weather. Its only purpose is to
expose the policy, during training, to the conditions it will face.

**Weather process:**

- **Two independent timers**, one for friction and one for noise. Each waits a random 5–30 s, then draws
  a new value and restarts with a new random wait. Rain and sensor degradation can therefore change
  together or separately, as in the tournament. The random waits make change moments unpredictable, so
  the policy cannot learn a rhythm.
- **Friction is drawn uniformly** in its range.
- **Noise is drawn log-uniformly** in its range. The range covers two orders of magnitude (0.001 → 0.1).
  A uniform draw would land above 0.01 about 90% of the time, so near-clean sensors would almost never
  be seen. Log-uniform gives as many draws in [0.001, 0.01] as in [0.01, 0.1].
- **Every episode starts with random weather**, unless configured to start dry (see 2.5).

### 2.4 Design decisions

**Friction replaces `mu`; it does not scale it.** We set the engine's `mu` directly to the friction value
(`mu = friction`) rather than scaling it (`mu = 1.0489 × friction`). That is the simulator's own convention:
its `reset()` already overwrites the default `mu = 1.0489` with `mu = friction = 1.0`, and the friction
limits are documented as "engine mu". As a result, a given `info["friction_current"]` corresponds to the
same grip in training and in the tournament. Scaling would have made our dry track about 5% grippier
than the tournament's, teaching corner speeds that are slightly too high.

**Reported and physical friction are always updated together.** A single function updates
`_sim._friction` and the engine's `mu` at the same time. The agent will use `friction_current` as an
observation, so it must reflect the real grip.

**Clean reset.** At every `reset()`, the school's reset runs first. Then all weather state is
overwritten: starting friction (engine and reported value), noise level, both timers, and the noise
array. The school's reset keeps the previous step's noise array, so without this the first observation
of a new episode would have carried the previous episode's sensor noise.

**One weather state per process.** The simulator is a module-level singleton: one simulation per Python
process. Parallel training (SubprocVecEnv) runs one environment per worker process. Two consequences:

1. A monkey-patch only exists in the process that applied it. **Each worker must call
   `weather.install()`.** Our environment class does this in its `__init__`, which runs inside every
   worker.
2. A worker created by `fork()` inherits an exact copy of the parent's random generator, so all workers
   would follow the same weather timeline. The weather module detects a new process ID and re-seeds
   from fresh entropy, so each worker gets its own timeline.

### 2.5 Configuration and curriculum

All parameters are grouped in a `WeatherConfig`, checked against the subject's limits:

| Field | Default | Role |
|---|---|---|
| `enabled` | `True` | `False` = always dry (the school's default behaviour) |
| `friction_range` | (0.7, 1.0) | allowed friction values |
| `noise_range` | (0.001, 0.1) | allowed noise levels |
| `change_every_sec` | (5, 30) | random time between two changes |
| `start_dry` | `False` | each episode starts dry, weather arrives later |

This allows a **curriculum**: learn to drive on a dry track first, then add light rain, then the full
ranges. Learning to steer and to handle slippery corners at the same time is harder than learning them
in sequence.

```python
weather.configure(weather.WeatherConfig.dry())                         # stage 0: dry
weather.configure(weather.WeatherConfig(start_dry=True,
                                        friction_range=(0.9, 1.0),
                                        noise_range=(0.001, 0.02)))    # stage 1: light rain
weather.configure(weather.WeatherConfig())                             # stage 2: full ranges
```

---

## 3. Verification

`training/check_weather.py` runs the checks below:

```bash
docker compose run --rm train python training/check_weather.py
```

| # | Check | Result |
|---|---|---|
| 1 | Weather disabled: friction stays 1.0, noise stays 0.001 for 2 minutes | Pass |
| 2 | Weather enabled (Spa, 2 min): values change during the episode, independently, within the subject's ranges | Pass (13 changes) |
| 2b | Start dry + narrow ranges: starts at 1.0 / 0.001 and stays within (0.9–1.0, ≤ 0.02) | Pass |
| 3 | `info["friction_current"]` equals the engine's `mu` at every step | Pass (2,400 steps) |
| 4 | Per-ray noise always within ±current level | Pass |
| 5 | School test T08 ("friction starts at 1.0, then drops") with the patch installed | Pass |
| 6 | 5 consecutive resets: new starting values and new full-length timers each time, nothing carried over | Pass |
| 7 | 3 workers under `forkserver`, `spawn` and `fork`: all patched, each with a different timeline. Control: a worker that does not call `install()` stays dry | Pass |

Example timeline from check 2 (Spa, weather enabled):

| Time (s) | Friction | Noise | Event |
|---:|---:|---:|---|
| 0.0 | 0.794 | 0.0070 | episode starts in light rain |
| 15.2 | 0.794 | 0.0126 | noise changes alone |
| 25.6 | 0.799 | 0.0321 | friction changes alone |
| 50.4 | 0.740 | 0.0040 | heavy rain, clean sensors |
| 77.5 | 0.988 | 0.0093 | almost dry |
| 100.5 | 0.748 | 0.0121 | rain returns |

When run on its own, the school's `test_contract.py` still reports T08 as failing. This is expected: it
loads the unpatched simulator, which we keep identical to the original.
