# Part 1 – Setup and weather

## 1. Training environment

### What
Two ways to run the code, with the same library versions:

| Where | How |
|---|---|
| Docker (reference) | `training/Dockerfile.train` builds `crashlearn-train` **on top of** the school image `crashlearn-sim:base`. The root `docker-compose.yml` mounts the whole repo at `/repo`. |
| Local Python (Windows) | A virtual environment with the same pinned versions (Python 3.11, torch 2.13.0+cpu, onnx 1.22.0, onnxruntime 1.29.0, numpy 2.4.6). |

### Why
- The subject requires exporting the model "from inside the provided Docker image, or at least with the exact torch / onnx / onnxruntime versions it pins". A model written by a newer `onnx` fails at tournament load time.
- The school image ships no training framework on purpose. We add ours (`gymnasium 1.4.0`, `stable-baselines3 2.9.2`) in **our own layer**, so the school `Dockerfile` is never edited.
- `training/constraints.txt` repeats the school's pins. pip installs with `-c constraints.txt`, so it **fails** rather than silently upgrading torch, onnx or numpy when a training library asks for a newer version. The build then checks the installed versions and stops if one of them changed.
- `training/requirements-train.txt` pins the training libraries, so all four team members train with the same stack.

### Commands
```bash
docker compose build sim-base      # school image, from the untouched simulation/Dockerfile
docker compose build train         # our training layer
docker compose run --rm train      # runs the test suite
```

### Problem met
In our first school image, 7 packages (torch, onnx, onnxruntime, onnxscript and their dependencies) had **empty** `METADATA` files: the code was present, but pip and `importlib.metadata` could not see their versions. Our training layer's version check caught this. Rebuilding the school image with `--no-cache` fixed it. Lesson: check the pinned versions inside the image instead of assuming them.

## 2. Weather (domain randomization)

### What the subject asks
- `friction` ∈ [0.7, 1.0] (1.0 = dry, 0.7 = heavy rain) and `lidar_noise` ∈ [0.001, 0.1].
- On tournament day, both change **during the race**, "together or independently, at moments and for durations you won't know in advance".
- "During training, the simulation is yours": we must make them change *within* each episode.
- At the tournament, all other module constants of `env_simulation.py` stay as provided.

In the provided `env_simulation.py`, `_update_friction()` and `_update_lidar_noise()` are TODO placeholders: friction stays at 1.0 and noise at ±0.1 %.

### How (`training/weather.py`)
We never edit `env_simulation.py`. `weather.install()` replaces three methods of the simulator class at runtime (monkey-patching):

| Method | Our version |
|---|---|
| `reset` | Runs the school reset, then starts the weather (random or dry start) and the two timers. |
| `_update_friction` | When its timer ends, draws a new grip value and applies it with `update_params(p, agent_idx=-1)`, as the school code does. |
| `_update_lidar_noise` | Same idea with its own timer; each step, every ray gets an error in [−level, +level]. |

Design choices:

| Choice | Value | Reason |
|---|---|---|
| Time between changes | random 5–30 s | "Moments you won't know in advance": a fixed period could be learned. |
| Sudden or gradual | 50 % jump, 50 % ramp over 1–5 s | Covers both a sudden downpour and rain building up. |
| Independent timers | friction and noise | The agent is told the friction but not the noise. If they always moved together, the agent could guess the noise from the friction, a link the tournament does not promise. |
| Random start | on by default | The tournament only guarantees the ranges, not dry starts. |
| `mu` replaced, not scaled | `p["mu"] = friction` | Same as the school's own reset code, so `info["friction_current"]` is exactly the grip the car drives on. |
| Curriculum (`severity` 0–1) | 0 = always dry, 1 = full ranges | Lets the car first learn to drive, then face rain. |
| Random source | the simulator's own seeded generator | The same seed gives the same weather, so experiments can be repeated. |

### Checks (`training/tests/test_weather.py`, 12 pass)
1. `install()` replaces the school methods; `uninstall()` restores them.
2. A race can start dry (friction 1.0, noise 0.001), like the school code.
3. Friction changes several times in one 2-minute race and stays in [0.7, 1.0].
4. The physics engine's `mu` equals the reported `friction_current` at every step.
5. LiDAR noise changes several times in one race and stays in [0.001, 0.1].
6. Friction and noise change at different moments.
7. `severity = 0` keeps the track dry.
8. The same seed gives the same weather; another seed gives different weather.
9. Gradual changes move only in small steps.
10. The school's own test T08 ("friction starts at 1.0, then drops") passes with our weather.
11. The noise really reaches the observation: with heavy rain, LiDAR readings differ from the clean ones by up to 10 %.
12. The first observation of a race doesn't depend on the previous race. The school `reset()` kept the last LiDAR noise of the previous race, and `gymnasium`'s checker found this; our reset now draws fresh noise.

```bash
python -m pytest training/tests/test_weather.py -v
```
